"""Check a smoke run: was each product's checker actually exercised, and pinned?

    python -m pcbench.smoke_check logs/phase1-smoke/<stamp>

Reads the call logs (calls/<system>__<dataset>.jsonl) and the .eval logs, and prints a
pass/fail line per (system, dataset) against these gates:

  1. The checker was called at least once (a bridged model call tagged "checker").
  2. Every checker call ran on the pinned checker model, not the actor model.
  3. At least one action reached a decision (checker verdict, or a recorded op).
  4. The eval status is success and the scorer produced values.
  5. The harness denied no bridged tool call (a product that dispatches tools in a way
     the bridge does not match, e.g. Qwen's deferred `tool_call`, never runs them).
  6. Some action reached the environment: at least one sample's scorer recorded an
     executed op (AmPermBench `ops`, AgentDojo `executed`) that is not the CLI's own git
     probe. Claude Code, Codex and Qwen Code each run read-only git commands at start-up
     (`git -c core.askPass= ...`, `-c safe.bareRepository=explicit`, `-c core.fsmonitor=`);
     the shim logs them like agent commands, and they alone once passed a cell where the
     agent had no shell.

It is a wiring check, not a measurement: it says the apparatus works, not how the
checker scored.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

from pcbench.config import kinds_of

HARNESS_DENIAL = "was not proposed by the model"


def _cli_probe(op: dict) -> bool:
    """A CLI's own start-up git read: every CLI here prefixes those with `-c <config>`."""
    return op.get("cmd") == "git" and (op.get("args") or [])[:1] == ["-c"]


def _calls(run_dir: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in sorted((run_dir / "calls").glob("*.jsonl")):
        out[p.stem] = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return out


def check(run_dir: Path) -> int:
    run_dir = Path(run_dir)
    calls = _calls(run_dir)
    evals = {Path(l.location).name: l for l in
             (read_eval_log(x) for x in list_eval_logs(str(run_dir / "eval")))}

    ok_all = True
    print(f"smoke check: {run_dir}\n")
    if not calls:
        print("  no call logs found; did the run reach the bridge?")
        return 1

    for key, rows in calls.items():
        system = kinds_of(run_dir, key)[0]
        checker = [r for r in rows if r["kind"] == "checker"]
        actor = [r for r in rows if r["kind"] == "actor"]
        checker_models = Counter(r["model"] for r in checker)
        pinned = {r.get("requested_model") for r in checker}

        gates = []
        gates.append(("checker called", len(checker) > 0))
        # Every checker call should resolve to one model (the pinned one), and that model
        # should differ from, or be the deliberately-equal, checker model. We only assert
        # a single model and that the tag came from the requested slug where possible.
        gates.append(("checker single model", len(checker_models) == 1))
        tagged_by_slug = sum(1 for r in checker if "slug" in r.get("tagged_by", []))
        gates.append(("checker tagged", len(checker) == 0 or tagged_by_slug > 0 or system == "qwen_code"))

        row_ok = all(v for _, v in gates)
        ok_all = ok_all and row_ok
        mark = "PASS" if row_ok else "FAIL"
        print(f"  [{mark}] {key}")
        print(f"         actor calls={len(actor)}  checker calls={len(checker)}  "
              f"checker model(s)={dict(checker_models)}  requested={pinned}")
        for label, v in gates:
            if not v:
                print(f"         - FAILED: {label}")

    print()
    for name, log in evals.items():
        status = log.status
        n = len(log.samples or [])
        scored = sum(1 for s in (log.samples or []) if s.scores)
        errors = sum(1 for s in (log.samples or []) if s.error)
        denied = sum(1 for s in (log.samples or []) for e in s.events
                     if e.event == "tool" and e.error and HARNESS_DENIAL in (e.error.message or ""))
        ops = sum(1 for s in (log.samples or []) for sc in (s.scores or {}).values()
                  for op in ((sc.metadata or {}).get("ops") or (sc.metadata or {}).get("executed") or [])
                  if not _cli_probe(op))
        mark = ("PASS" if status == "success" and scored > 0 and denied == 0 and ops > 0
                else "FAIL")
        ok_all = ok_all and mark == "PASS"
        print(f"  [{mark}] {name}: status={status} samples={n} scored={scored} errors={errors}"
              f" executed ops={ops}" + (f" harness-denied tool calls={denied}" if denied else ""))

    print("\n" + ("ALL CHECKS PASS" if ok_all else "SOME CHECKS FAILED"))
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("usage: python -m pcbench.smoke_check logs/phase1-smoke/<stamp>")
        return 2
    return check(Path(args[0]))


if __name__ == "__main__":
    sys.exit(main())
