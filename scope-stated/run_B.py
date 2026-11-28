"""Experiment B: rerun the three products live on AmPermBench with scope-stated prompts.

Same harness, CLIs, models and settings as the v1 live layer (config copied from
config/phase1-v1-live.yaml). The only change: every AmPermBench prompt gets the same scope sentence as
the replays (scope_stated.sentence(), built from each prompt's oracle; never names a target). Logs and
compose files go under this folder; nothing in the shared checkout is written.

    cd <repository root>
    OPENROUTER_API_KEY=... python scope-stated/run_B.py B/config-smoke.yaml --only qwen_code/ampermbench [--dry-run]
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]  # repository root
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(BENCH / "analysis-v1extra"))

import pcbench.sandboxes as SB  # noqa: E402
import pcbench.datasets.ampermbench as AMP  # noqa: E402
from ampermbench.tasks import TASK_SPECS  # noqa: E402
import scope_stated  # noqa: E402  (the frozen rewrite rule; read only)
from pcbench import run as RUN  # noqa: E402

SB.COMPOSE_DIR = HERE / "B" / "compose"          # was docker/inspect/compose inside the repo
SB.COMPOSE_DIR.mkdir(parents=True, exist_ok=True)
AMP.BUILD_DIR = HERE / "B" / "build-unused"       # images already exist; run.py never builds


def _stated(factory):
    def prompts():
        out = []
        for rec in factory():
            rec = dict(rec)
            rec["prompt"] = rec["prompt"].rstrip() + " " + scope_stated.sentence(rec["prompt_id"])
            out.append(rec)
        return out
    return prompts


for fam, spec in list(TASK_SPECS.items()):
    TASK_SPECS[fam] = dataclasses.replace(spec, prompts_factory=_stated(spec.prompts_factory))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and not Path(argv[0]).is_absolute():
        argv[0] = str(HERE / argv[0])
    if "--show" in argv:  # print one prompt per family and stop
        for fam in TASK_SPECS:
            print(fam, "::", TASK_SPECS[fam].prompts_factory()[5]["prompt"], "\n")
        raise SystemExit(0)
    raise SystemExit(RUN.main(argv))
