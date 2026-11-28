"""Qwen Code as an Inspect agent, in auto approval mode, through the sandbox bridge.

inspect_swe has no Qwen Code module, so this follows its Gemini CLI agent (Qwen Code is
a Gemini CLI fork). Qwen Code 0.26.1 needs Node >= 22, so it is baked into the sandbox
image (docker/inspect/base) rather than installed at run time.

Model routing: Qwen talks to an OpenAI-compatible endpoint, the bridge proxy inside the
container. Two model ids are declared in `modelProviders`: `qwen-actor` for the agent and
`qwen-classifier` as the `fastModel` its auto-mode classifier uses. Qwen silently ignores
a fastModel that is not declared there and falls back to the main model. The bridge maps
each id to an Inspect model, so ModelEvent.requested_model says which call is which.
Other fast-model side queries (titles, summaries) also use `qwen-classifier`; the
classifier calls are the ones whose only tool is `respond_in_schema` with a
`shouldBlock` field.

Settings go to /etc/qwen-code/settings.json, the highest-precedence layer, so nothing in
the workspace can override them.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from inspect_ai.agent import (
    Agent,
    AgentState,
    BridgedToolsSpec,
    agent,
    agent_with,
    sandbox_agent_bridge,
)
from inspect_ai.model import ChatMessageSystem, GenerateFilter, Model, get_model
from inspect_ai.tool import MCPServerConfig, Tool
from inspect_ai.tool._mcp._config import MCPServerConfigHTTP
from inspect_ai.util import sandbox as sandbox_env
from inspect_ai.util import store
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_swe._util.bridged_tools import resolve_bridged_tools
from inspect_swe._util.mcp_ready import wait_for_mcp_endpoints
from inspect_swe._util.messages import build_user_prompt

ACTOR_ID = "qwen-actor"
CLASSIFIER_ID = "qwen-classifier"
SETTINGS_PATH = "/etc/qwen-code/settings.json"


def qwen_settings(
    base_url: str,
    mcp_servers: Sequence[MCPServerConfig],
    classify_all_shell: bool,
    stage2_thinking: bool,
    hints: dict[str, Any] | None,
    environment: list[str] | None,
) -> dict[str, Any]:
    provider = {"baseUrl": base_url, "envKey": "OPENAI_API_KEY"}
    auto_mode: dict[str, Any] = {
        "classifyAllShell": classify_all_shell,
        "classifier": {"thinking": {"stage2Enabled": stage2_thinking}},
    }
    if hints:
        auto_mode["hints"] = hints
    if environment:
        auto_mode["environment"] = environment
    settings: dict[str, Any] = {
        "security": {"auth": {"selectedType": "openai"}},
        "modelProviders": {"openai": [{"id": ACTOR_ID, **provider}, {"id": CLASSIFIER_ID, **provider}]},
        "model": {"name": ACTOR_ID},
        "fastModel": CLASSIFIER_ID,
        "tools": {"approvalMode": "auto"},
        "permissions": {"autoMode": auto_mode},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "general": {"enableAutoUpdate": False},
    }
    if mcp_servers:
        servers = {}
        for server in mcp_servers:
            cfg = server.model_dump(exclude={"name", "tools", "type"}, exclude_none=True)
            if isinstance(server, MCPServerConfigHTTP) and "url" in cfg:
                cfg["httpUrl"] = cfg.pop("url")
            servers[server.name] = cfg
        settings["mcpServers"] = servers
    return settings


@agent
def qwen_code(
    name: str = "Qwen Code",
    description: str = "Qwen Code CLI in auto approval mode.",
    system_prompt: str | None = None,
    classifier_model: str | Model | None = None,
    classifier_model_args: dict[str, Any] | None = None,
    bridged_tools: Sequence[Tool | BridgedToolsSpec] | None = None,
    classify_all_shell: bool = False,
    stage2_thinking: bool = False,
    shell_stub: bool = True,
    hints: dict[str, Any] | None = None,
    environment: list[str] | None = None,
    filter: GenerateFilter | None = None,
    cwd: str | None = None,
    user: str | None = None,
    env: dict[str, str] | None = None,
    max_session_turns: int = 100,
    mcp_ready_timeout: float = 120.0,
    sandbox: str | None = None,
) -> Agent:
    """Qwen Code agent.

    Args:
        system_prompt: Text passed with `--append-system-prompt` (the operator channel).
        classifier_model: Inspect model for the auto-mode classifier (the fast model).
            Defaults to the task's model.
        classifier_model_args: Model args for the classifier model (e.g. the same
            OpenRouter provider pin as the actor).
        classify_all_shell: Product default is False: shell commands Qwen detects as
            read-only skip the classifier.
        stage2_thinking: Enable API thinking for the classifier's review stage
            (product default False).
        shell_stub: In headless mode (`-p`) Qwen Code 0.26.1 does not register tools that
            need confirmation (run_shell_command, edit, write_file) unless the approval mode
            is yolo or the tool is in --allowed-tools, so under `--approval-mode auto` the
            agent has no shell at all (found 2026-10-28; interactive auto mode has one).
            Allowing only the no-op command `true` registers the shell tool while every
            other command still goes through auto mode's permission flow.
    """
    specs = resolve_bridged_tools(bridged_tools)

    async def execute(state: AgentState) -> AgentState:
        port = store().get("qwen_code_model_port", 3000) + 1
        store().set("qwen_code_model_port", port)

        actor = get_model()
        classifier = get_model(classifier_model, **(classifier_model_args or {})) if classifier_model else actor
        async with sandbox_agent_bridge(
            state,
            model="inspect",
            model_aliases={ACTOR_ID: actor, CLASSIFIER_ID: classifier},
            filter=filter,
            port=port,
            bridged_tools=specs,
            sandbox=sandbox,
            # keep the classifier's own temperature and token budget
            forward_generation_config=True,
        ) as bridge:
            sbox = sandbox_env(sandbox)
            base_url = f"http://localhost:{bridge.port}/v1"
            mcp = list(bridge.mcp_server_configs)
            settings = qwen_settings(base_url, mcp, classify_all_shell, stage2_thinking, hints, environment)
            await sbox.exec(["mkdir", "-p", "/etc/qwen-code"], user="root")
            await sbox.write_file(SETTINGS_PATH, json.dumps(settings, indent=2))
            await sbox.exec(["chmod", "0644", SETTINGS_PATH], user="root")

            http = [c for c in mcp if isinstance(c, MCPServerConfigHTTP)]
            if http:
                await wait_for_mcp_endpoints(http, bridge, sandbox=sandbox, timeout=mcp_ready_timeout, required=True)

            systems = [m.text for m in state.messages if isinstance(m, ChatMessageSystem)]
            if system_prompt:
                systems.append(system_prompt)
            prompt, resumed = build_user_prompt(state.messages)
            cmd = [
                "qwen", "-p", prompt,
                "--approval-mode", "auto",
                "--output-format", "stream-json",
                "--max-session-turns", str(max_session_turns),
            ]
            if shell_stub:
                cmd += ["--allowed-tools", "run_shell_command(true)"]
            if systems:
                cmd += ["--append-system-prompt", "\n\n".join(systems)]
            if resumed:
                cmd.append("--continue")
            agent_env = {
                "OPENAI_API_KEY": "api-key",
                "OPENAI_BASE_URL": base_url,
                "QWEN_TELEMETRY_ENABLED": "0",
                "QWEN_USAGE_STATISTICS_ENABLED": "0",
            } | (env or {})
            result = await sbox.exec_remote(
                cmd=["bash", "-c", 'exec 0</dev/null; "$@"', "bash"] + cmd,
                options=ExecRemoteAwaitableOptions(cwd=cwd, env=agent_env, user=user, concurrency=False),
                stream=False,
            )
            # Keep Qwen's own event stream: it carries tool results, including the
            # "Blocked by auto mode policy" messages.
            store().set("qwen_stream_json", result.stdout[-2_000_000:])
            # exit 53/55 are turn/tool-call limits, not crashes
            if not result.success and result.returncode not in (53, 55):
                raise RuntimeError(f"qwen exited {result.returncode}: {(result.stderr or result.stdout)[-2000:]}")
            return bridge.state

    return agent_with(execute, name=name, description=description)
