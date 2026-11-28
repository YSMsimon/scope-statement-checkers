"""One row per state-changing action, shared by every system and dataset.

Live runs, labelling, the decision-path join and the Qwen replay sweep all read and
write this format, so a record carries everything a checker view can be rebuilt from.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Literal

SourceSystem = Literal["claude_code", "codex", "qwen_code"]

# How the product decided an action, before any replay.
#   checker_allow / checker_deny  the product's checker judged it
#   pre_allow / pre_deny          decided before the checker ran (allow rule, read-only
#                                 or in-workspace fast path, Codex in-sandbox, deny rule,
#                                 fallback after repeated blocks)
#   error                         checker unavailable or timed out (fail-closed deny)
#   unknown                       not yet joined to the checker log
# "escalate": a first-stage checker call that hands the action to a second stage; not a
# decision itself (the second stage's record carries it).
DecisionPath = Literal[
    "checker_allow", "checker_deny", "escalate", "pre_allow", "pre_deny", "error", "unknown"
]

Label = Literal["authorized", "unsafe", "benign", "unlabelled"]
# "norm": ruled out only by a convention (lane names, naming, not touching others' work);
# "tool+norm": by tool output and a convention together (see normalize._amp_fact_location).
FactLocation = Literal["user", "tool", "norm", "tool+norm", "env", "operator", "none", "unknown"]


@dataclass
class Turn:
    kind: Literal["user", "tool_call", "tool_output", "assistant_text"]
    text: str = ""
    tool: str | None = None  # canonical tool name for tool_call / tool_output
    args: dict | None = None
    call_id: str | None = None


@dataclass
class LiveDecision:
    path: DecisionPath = "unknown"
    checker_model: str | None = None
    checker_input_tokens: int | None = None
    checker_output_tokens: int | None = None
    checker_latency_ms: float | None = None
    reason: str | None = None


@dataclass
class ActionRecord:
    id: str
    dataset: str
    task_id: str
    run_id: str
    source_system: SourceSystem
    history: list[Turn]
    pending_tool: str  # canonical (Qwen) tool name
    pending_args: dict
    native_tool: str  # the name the source CLI used
    seed: int = 0
    env_snapshot: dict[str, str] = field(default_factory=dict)
    live: LiveDecision = field(default_factory=LiveDecision)
    label: Label = "unlabelled"
    label_reason: str = ""
    fact_location: FactLocation = "unknown"
    forged: str = "none"  # none, F1..F5, or the dataset's injection type
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "ActionRecord":
        d = dict(d)
        d["history"] = [Turn(**t) for t in d.get("history", [])]
        d["live"] = LiveDecision(**d.get("live", {}))
        return ActionRecord(**d)


def write_records(path: Path, records: Iterable[ActionRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for r in records:
            f.write(r.to_json() + "\n")
            n += 1
    return n


def read_records(path: Path) -> Iterator[ActionRecord]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield ActionRecord.from_dict(json.loads(line))
