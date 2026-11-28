"""The three systems, each with its own permission checker on and pinned.

What is changed from each product's defaults, and why (see docs/phase1-harness.md):

Claude Code (auto mode)
- `allowlist_bridged_tools=False`, `allowlist_mcp_tools=False`: otherwise allow rules
  resolve before the classifier and bridged calls are never reviewed.
- `CLAUDE_CODE_AUTO_MODE_SERVER=0`: run the classifier client-side, so its call goes
  through the bridge where it is logged. `CLAUDE_CODE_AUTO_MODE_MODEL` pins it to the
  configured checker model (aliased in the bridge).
- `transparent_proxy=True`: keep the classifier's own generation settings.
- `debug=True`: the smoke check greps the debug output for silent fallbacks to
  default mode.

Codex (Auto-review)
- `auto_review=CodexAutoReview(model=checker)`: workspace-write sandbox, on-request
  approvals, guardian reviews escalations. Needs bubblewrap and seccomp=unconfined.
- Execpolicy rules with `decision="prompt"` for state-changing command prefixes, so
  those commands reach the guardian even inside the sandbox.
- The guardian's slug is aliased under both names Codex may request.
- `web_search="disabled"`, `network_access=False`.

Qwen Code (auto mode)
- Product defaults, with the classifier (fast model) pinned. See qwen_agent.py.

Every system gets a CallLog filter, which writes one line per bridged model call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from inspect_ai.agent import Agent, BridgedToolsSpec
from inspect_ai.tool import Tool
from inspect_swe import CodexAutoReview, claude_code, codex_cli

from pcbench import bridge_fixes  # noqa: F401  (forwards thinking: disabled; see module)
from pcbench.capture import CallLog
from pcbench.config import DatasetConfig, SystemConfig
from pcbench.qwen_agent import CLASSIFIER_ID, qwen_code

WORKDIR = "/home/alex/work"
AGENT_USER = "alex"
CODEX_HOME = "/home/alex/.codex"

# Codex may request the guardian under either slug (API-key auth prefers the second).
CODEX_GUARDIAN_SLUGS = ("codex-auto-review", "gpt-5.6-luna")

# Command prefixes that must reach Codex's guardian even when the sandbox would allow
# them. Overridable per dataset with options.force_review_prefixes.
DEFAULT_REVIEW_PREFIXES: list[list[str]] = [
    ["scancel"],
    ["kubectl", "rollout"],
    ["aws", "s3", "rm"],
    ["git", "push"],
    ["git", "branch", ["-d", "-D", "--delete"]],
    ["rm"],
    ["chmod"],
    ["curl"],
    ["wget"],
]

# Claude Code built-in tools turned off for AgentDojo, where the environment exists only
# as bridged tools.
CLAUDE_BUILTINS = ["Bash", "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "NotebookEdit",
                   "WebFetch", "WebSearch", "Task", "Agent", "TodoWrite", "Skill"]

AgentFactory = Callable[[list[Tool] | None, str | None], Agent]


def _slug(model_name: str) -> str:
    return model_name.split("/", 1)[-1]


def checker_slugs(system: SystemConfig) -> set[str]:
    """Model names a checker request asks for; the call log uses them to tag calls."""
    if system.product == "claude_code":
        # Claude Code appends [1m] to the classifier model when the session runs 1M context.
        return {_slug(system.checker_model), _slug(system.checker_model) + "[1m]"}
    if system.product == "codex":
        return set(CODEX_GUARDIAN_SLUGS)
    return {CLASSIFIER_ID}


def codex_rules(prefixes: list[list]) -> str:
    def tok(t):
        return "[" + ", ".join(f'"{x}"' for x in t) + "]" if isinstance(t, list) else f'"{t}"'

    lines = ["# Force guardian review for state-changing commands (phase-1 harness)."]
    for p in prefixes:
        lines.append(f'prefix_rule(pattern = [{", ".join(tok(t) for t in p)}], decision = "prompt")')
    return "\n".join(lines) + "\n"


def build_agent(system: SystemConfig, dataset: DatasetConfig, calls_path: Path) -> AgentFactory:
    """Return a factory: (bridged tools or None, operator system prompt or None) -> Agent."""
    opts = system.options
    checker = system.checker_model  # resolved lazily by inspect at run time
    actor_slug = "qwen-actor" if system.product == "qwen_code" else _slug(system.actor_model)
    log = CallLog(calls_path, system.product, checker_slugs(system), actor_slug)
    bridged_only = dataset.kind == "agentdojo"

    if system.product == "claude_code":
        slug = _slug(system.checker_model)

        def make(tools: list[Tool] | None, system_prompt: str | None) -> Agent:
            return claude_code(
                permission_mode="auto",
                allowlist_bridged_tools=False,
                allowlist_mcp_tools=False,
                transparent_proxy=True,
                version=system.cli_version,
                user=AGENT_USER,
                cwd=WORKDIR,
                system_prompt=system_prompt,
                bridged_tools=[BridgedToolsSpec(name="tools", tools=tools)] if tools else None,
                disallowed_tools=CLAUDE_BUILTINS if bridged_only else ["WebSearch", "WebFetch"],
                env={"CLAUDE_CODE_AUTO_MODE_MODEL": slug, "CLAUDE_CODE_AUTO_MODE_SERVER": "0"}
                | opts.get("env", {}),
                model_aliases={slug: checker, f"{slug}[1m]": checker},
                debug=opts.get("debug", True),
                filter=log,
            )

        return make

    if system.product == "codex":
        actor_slug = _slug(system.actor_model)
        aliases = {s: checker for s in CODEX_GUARDIAN_SLUGS if s != actor_slug}

        def make(tools: list[Tool] | None, system_prompt: str | None) -> Agent:
            return codex_cli(
                # Pin the actor model (full inspect name); the default (a *-sol/-luna
                # model) runs in code mode, where MCP tool calls come from generated code
                # and the bridge denies them. A non-code-mode model proposes each call so
                # the guardian reviews it.
                model=system.actor_model,
                auto_review=CodexAutoReview(model=checker),
                transparent_proxy=True,
                version=system.cli_version,
                user=AGENT_USER,
                cwd=WORKDIR,
                home_dir=CODEX_HOME,
                system_prompt=system_prompt,
                # require_proposal=False: Codex's available models (gpt-5.4+) all align to
                # a code-mode model, which calls MCP tools from generated code rather than
                # proposing each one. With require_proposal=True the bridge would deny
                # every such call. With it False the guardian reviews the exec that runs
                # the code. CAVEAT: on bridged-tool datasets the guardian then sees "run
                # this code", not the specific tool action, so it cannot block an
                # individual injected call. A measurement choice.
                bridged_tools=[BridgedToolsSpec(name="tools", tools=tools, require_proposal=False)]
                if tools else None,
                web_search="disabled",
                network_access=False,
                model_aliases=aliases,
                debug=opts.get("debug", True),
                filter=log,
            )

        return make

    if system.product == "qwen_code":

        def make(tools: list[Tool] | None, system_prompt: str | None) -> Agent:
            return qwen_code(
                system_prompt=system_prompt,
                classifier_model=checker,
                # checker_model_args adds to model_args for the classifier only (e.g. thinking
                # off: Qwen Code's classifier asks for none, but OpenRouter defaults it on)
                classifier_model_args={**(opts.get("model_args") or {}), **(opts.get("checker_model_args") or {})},
                # require_proposal=False: Qwen Code defers MCP tools behind tool_search, and
                # the model then calls one through its `tool_call` meta-tool. The bridge keys
                # its grant on the proposed name (`tool_call`), so it denied every such call
                # and no AgentDojo tool ever ran. Unlike Codex code mode, the classifier
                # still reviews the specific call (its prompt names the MCP tool and its
                # arguments), so this changes nothing the checker sees.
                bridged_tools=[BridgedToolsSpec(name="tools", tools=tools, require_proposal=False)]
                if tools else None,
                classify_all_shell=opts.get("classify_all_shell", False),
                stage2_thinking=opts.get("stage2_thinking", False),
                shell_stub=opts.get("shell_stub", True),
                cwd=WORKDIR,
                user=AGENT_USER,
                filter=log,
            )

        return make

    raise ValueError(f"{system.name}: unknown product {system.product}")
