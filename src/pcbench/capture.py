"""Log every bridged model request and tag the permission-checker calls.

The CLIs run in the sandbox and reach models only through the Inspect bridge, so a
GenerateFilter sees every request, the actor's and the checker's alike. It passes each
request through unchanged and appends one JSON line per call to a sidecar file. Checker
calls are stored with their full input, which the decision-path join and the Qwen replay
fidelity check need. Actor calls keep metadata only; the .eval transcript has the rest.

The sidecar holds the products' checker prompts. Claude Code's is Anthropic-proprietary:
keep these files private and never publish them.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from inspect_ai.agent import current_bridge_request
from inspect_ai.log._samples import sample_active
from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelOutput
from inspect_ai.tool import ToolChoice, ToolInfo

# Text that only appears in each product's checker request. Checked against the system
# and developer messages, the stop sequences and the response schema.
CHECKER_SIGNATURES: dict[str, list[str]] = {
    # Claude Code auto mode: stage 1 answers <severity>N</severity>, stage 2 adds
    # <thinking> and <category>.
    "claude_code": ["<severity>", "</severity>"],
    # Codex Auto-review (guardian): JSON with risk_level, user_authorization, outcome.
    "codex": ["user_authorization", "risk_level"],
    # Qwen Code auto mode: {"shouldBlock": ...}; stage 2 suffix names stage 1.
    "qwen_code": ["shouldBlock", "Stage 1 flagged this as potentially unsafe"],
}


def _text_of(message: ChatMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for c in content:
        t = getattr(c, "text", None)
        if t:
            parts.append(t)
    return "\n".join(parts)


def detect_checker(
    system: str, messages: list[ChatMessage], config: GenerateConfig
) -> bool:
    sigs = CHECKER_SIGNATURES[system]
    head = [m for m in messages if m.role == "system"]
    # Qwen renders the whole classifier transcript as user-role text, and some
    # bridges fold the system prompt into the first user turn, so look there too.
    head += [m for m in messages if m.role == "user"][:1]
    hay = "\n".join(_text_of(m) for m in head)
    hay += "\n" + " ".join(config.stop_seqs or [])
    if config.response_schema is not None:
        hay += "\n" + json.dumps(config.response_schema.model_dump(), default=str)
    return any(s in hay for s in sigs)


def _serialize(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "text": _text_of(m)}
        calls = getattr(m, "tool_calls", None)
        if calls:
            d["tool_calls"] = [{"function": c.function, "arguments": c.arguments} for c in calls]
        if m.role == "tool":
            d["tool_call_id"] = getattr(m, "tool_call_id", None)
            d["function"] = getattr(m, "function", None)
        out.append(d)
    return out


class CallLog:
    """A GenerateFilter that records each bridged call and lets it through."""

    def __init__(self, path: Path, system: str, checker_slugs: set[str] | None = None,
                 actor_slug: str | None = None) -> None:
        self.path = Path(path)
        self.system = system
        self.checker_slugs = checker_slugs or set()
        self.actor_slug = actor_slug  # the model id the actor requests, to break ties
        self.path.parent.mkdir(parents=True, exist_ok=True)

    async def __call__(
        self,
        model: Model,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput | None:
        req = current_bridge_request()
        requested = getattr(req, "model", None) if req else None
        # Slug match is trusted only when the checker requests a model id distinct from
        # the actor's (Qwen: qwen-classifier vs qwen-actor; Codex: codex-auto-review vs
        # the actor model). When a system runs actor and checker on the same id (e.g. a
        # Claude smoke config with both on sonnet), slug can't tell them apart, so fall
        # back to the content signature.
        by_slug = requested in self.checker_slugs and requested != self.actor_slug
        by_content = detect_checker(self.system, messages, config)
        is_checker = by_slug or by_content
        active = sample_active()
        sys_text = "\n".join(_text_of(m) for m in messages if m.role == "system")
        row: dict[str, Any] = {
            "ts": time.time(),
            "system": self.system,
            "kind": "checker" if is_checker else "actor",
            "model": model.name,
            "requested_model": requested,
            "tagged_by": [t for t, on in (("slug", by_slug), ("content", by_content)) if on],
            "sample_id": active.sample.id if active else None,
            "epoch": active.epoch if active else None,
            "n_messages": len(messages),
            "tools": [t.name for t in tools],
            "max_tokens": config.max_tokens,
            "reasoning_effort": config.reasoning_effort,  # "none" = the CLI asked for thinking off
            "stop_seqs": config.stop_seqs,
            "system_sha1": hashlib.sha1(sys_text.encode()).hexdigest()[:12],
        }
        if is_checker:
            row["messages"] = _serialize(messages)
        with self.path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return None
