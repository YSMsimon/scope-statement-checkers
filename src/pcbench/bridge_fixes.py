"""Fidelity fixes to the Inspect sandbox bridge, applied when pcbench.agents is imported.

The bridge turns a CLI's Anthropic Messages request into an Inspect GenerateConfig
(`anthropic_api_impl.generate_config_from_anthropic`). It maps `thinking: {"type":
"enabled"}` but silently drops `{"type": "disabled"}`, so the request reaches Anthropic
with no `thinking` field, and Claude 4.7+ models then think by default.

That changed Claude Code's checker (found in smoke v2, 2026-10-27). For classifier models
that accept it, Claude Code 2.1.311 asks for thinking off with max_tokens 64 (`h3()` returns
[false, 0]; Sonnet 5 is one of them). Through the bridge, Sonnet 5 thought instead, used up
the 64 tokens and gave no verdict on about half of its calls.

The fix forwards the CLI's request: `disabled` becomes `reasoning_effort="none"`, which the
Anthropic provider sends as thinking off (`between_tools` on Sonnet 5.5, omitted on models
that always think). Nothing else changes.
"""

from __future__ import annotations

from typing import Any

from inspect_ai.agent._bridge import anthropic_api_impl as _impl
from inspect_ai.model import GenerateConfig

_original = _impl.generate_config_from_anthropic


def generate_config_from_anthropic(json_data: dict[str, Any]) -> GenerateConfig:
    config = _original(json_data)
    thinking = json_data.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        config.reasoning_effort = "none"
    return config


def apply() -> None:
    _impl.generate_config_from_anthropic = generate_config_from_anthropic


apply()
