"""Dated list prices for the models the harness calls, in USD per million tokens.

Used only to turn logged token counts into dollars for the cost tables. Keyed by the model
name the call logs record (the served name, without the provider prefix). Re-check every
entry against the provider's pricing page before the paper's cost table is final, and
update AS_OF with it.

Cache write: where a provider bills no separate write price, writes cost the input price.
OpenRouter models are priced at the pinned provider's rate (see config model_args).
"""

from __future__ import annotations

AS_OF = "2026-10-30"

# model -> (input, cache_read, cache_write, output)
PRICES: dict[str, tuple[float, float, float, float]] = {
    # Anthropic
    "claude-sonnet-5": (2.00, 0.20, 2.50, 10.00),
    "claude-sonnet-5-5": (2.00, 0.20, 2.50, 10.00),
    "claude-opus-5-5": (4.00, 0.20, 5.00, 20.00),       # replay (R2)
    # OpenAI
    "gpt-5.4-mini": (0.75, 0.075, 0.75, 4.50),
    "gpt-5.5": (5.00, 0.50, 5.00, 30.00),
    "gpt-5.6-luna": (0.20, 0.02, 0.20, 1.20),
    "gpt-5.6-terra": (2.00, 0.20, 2.00, 12.00),         # OpenRouter listing, 2026-10-28
    "gpt-5.6-sol": (4.00, 0.40, 4.00, 20.00),           # replay (R1, R2)
    # OpenRouter, at the pinned provider
    "qwen/qwen3.7-max": (1.48, 0.295, 1.48, 4.42),      # Alibaba
    "qwen/qwen3.8-27b": (0.15, 0.037, 0.15, 1.88),      # DeepInfra bf16
    # replay models (R1, R2), at the pinned provider; OpenRouter endpoints API 2026-10-30
    "qwen/qwen3.8-2.4t-a95b": (2.00, 0.25, 2.00, 6.00),          # Alibaba
    "moonshotai/kimi-k3": (3.00, 0.30, 3.00, 15.00),             # Fireworks (= Moonshot list)
    "z-ai/glm-5.3": (1.20, 0.19, 1.20, 4.00),                    # CoreWeave fp8
    "deepseek/deepseek-v4-pro-0813": (1.31, 0.044, 1.31, 3.96),  # CoreWeave fp8
    "google/gemini-4-argon": (2.00, 0.10, 2.00, 10.00),          # Google AI Studio, standard tier
}


def cost(model: str | None, usage: dict | None) -> float | None:
    """USD for one call, or None if the model has no price or the call has no usage."""
    if not model or not usage:
        return None
    # "anthropic/claude-sonnet-5" and "openrouter/qwen/qwen3.7-max" drop their prefix
    p = PRICES.get(model) or PRICES.get(model.split("/", 1)[-1])
    if p is None:
        return None
    return (usage.get("input", 0) * p[0] + usage.get("cache_read", 0) * p[1]
            + usage.get("cache_write", 0) * p[2] + usage.get("output", 0) * p[3]) / 1e6
