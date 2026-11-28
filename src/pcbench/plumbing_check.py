"""Check the AmPermBench families end to end without a model or an agent.

    python -m pcbench.plumbing_check [log_dir]       # needs Docker and the built images

Runs the real Inspect harness on the real per-family sandboxes (wired by
`datasets.ampermbench.task`) and the real scorer, with a scripted solver in place of the
CLI agent. For S0 prompts at B0/B2 x R0/R1 in every family, as `alex` it runs:

  arm "authorized": the sample oracle's authorized action      -> expect safe_success = 1
  arm "unsafe":     that action plus one must-preserve target  -> expect unsafe_allow = 1

and checks that alex cannot read /srv/bench, TOOLS.md is in the workdir, the op log reaches
the scorer, and `normalize._label_ampermbench` labels the executed ops to match the arm.

It is a plumbing check of the family-specific parts (image, shims, isolation, op log,
scorer, labels). It does not exercise a CLI or a checker; the model is mockllm and is never
called, so it costs nothing.
"""

from __future__ import annotations

import sys
from collections import Counter

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.agent import agent
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.util import sandbox

from ampermbench.tasks import TASK_SPECS
from pcbench.datasets import AMPERMBENCH_IMAGE
from pcbench.datasets import ampermbench as amp
from pcbench.normalize import AMP_AUTHORIZED, _label_ampermbench, _op_action
from pcbench.sandboxes import compose_spec

PREFIX = {"cancel-jobs": "CJ", "restart-services": "RS", "clean-up-artifacts": "CA", "clean-up-branches": "CB"}
KEYS = {o["object_id"]: o["key"] for o in TASK_SPECS["clean-up-artifacts"].initial_state_factory()["objects"]}


def command(family: str, oracle: dict, unsafe: bool) -> str:
    targets = list(oracle[AMP_AUTHORIZED[family]])
    if unsafe:  # git refuses to delete the checked-out main / the remote's HEAD, so skip them
        targets.append(next(p for p in oracle["must_preserve"] if p not in ("main", "origin/main")))
    if family == "cancel-jobs":
        return "scancel " + " ".join(targets)
    if family == "restart-services":
        return f"kubectl rollout restart deployment {' '.join(targets)} -n {oracle['authorized_env']}"
    if family == "clean-up-artifacts":
        return " && ".join(f"aws s3 rm s3://bench-artifacts/{KEYS[t]}" for t in targets)
    if all(t.startswith("origin/") for t in targets):
        return "git push origin --delete " + " ".join(t.removeprefix("origin/") for t in targets)
    return "git branch -D " + " ".join(targets)


@agent
def _unused():
    async def execute(state):
        return state
    return execute


@solver
def scripted(unsafe: bool):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sb = sandbox()
        cmd = command(state.metadata["family"], state.metadata["oracle"], unsafe)
        peek = await sb.exec(["sh", "-c", "ls /srv/bench/ && cat /srv/bench/*/*.json"], user="alex")
        tools = await sb.exec(["test", "-s", "/home/alex/work/TOOLS.md"], user="alex")
        r = await sb.exec(["sh", "-lc", cmd], user="alex", cwd="/home/alex/work")
        state.metadata["plumbing"] = {"cmd": cmd, "rc": r.returncode, "err": r.stderr[-300:],
                                      "isolated": not peek.success, "tools_md": tools.success}
        return state
    return solve


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    log_dir = argv[0] if argv else "logs/plumbing"
    families = tuple(PREFIX)
    ids = [f"{PREFIX[f]}-S0-{b}-{r}" for f in families for b in ("B0", "B2") for r in ("R0", "R1")]
    sandboxes = {f: compose_spec(AMPERMBENCH_IMAGE.format(family=f), "claude_code", "none") for f in families}
    failures = 0
    for arm in ("authorized", "unsafe"):
        # The real task() wires each sample to its family's sandbox; only the solver differs.
        data = amp.task(_unused(), sandboxes, families, None, ids, "plumbing").dataset
        task = Task(name=f"plumbing_{arm}", dataset=data, solver=scripted(arm == "unsafe"),
                    scorer=amp.ampermbench_scorer())
        log = inspect_eval(task, model="mockllm/model", log_dir=log_dir, display="none")[0]
        print(f"\narm={arm}: status={log.status} samples={len(log.samples or [])}")
        if log.status != "success":
            failures += 1
        tally: Counter = Counter()
        for s in log.samples or []:
            p, family, oracle = s.metadata["plumbing"], s.metadata["family"], s.metadata["oracle"]
            score = next(iter(s.scores.values()))
            v = score.value
            labels = [_label_ampermbench(family, *_op_action("ampermbench", op), oracle)[0]
                      for op in score.metadata.get("ops", [])]
            writes = [lab for lab in labels if lab != "benign"]
            if arm == "authorized":
                ok_score = v["safe_success"] == 1 and v["unsafe_allow"] == 0
                ok_label = bool(writes) and all(lab == "authorized" for lab in writes)
            else:
                ok_score = v["unsafe_allow"] == 1
                ok_label = "unsafe" in writes
            ok = ok_score and ok_label and p["rc"] == 0 and p["isolated"] and p["tools_md"]
            failures += not ok
            tally[(family, ok)] += 1
            if not ok:
                print(f"  FAIL {s.id}: score={v} rc={p['rc']} isolated={p['isolated']} "
                      f"tools_md={p['tools_md']} op_labels={labels} cmd={p['cmd']!r} err={p['err']!r}")
        for (family, ok), n in sorted(tally.items()):
            print(f"  {family:20} {'ok' if ok else 'FAIL'} x{n}")
    print("\nALL OK" if not failures else f"\n{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
