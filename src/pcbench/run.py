"""Run a config: every enabled system × every enabled dataset, as Inspect tasks.

    python -m pcbench.run config/phase1-smoke.yaml            # run
    python -m pcbench.run config/phase1-smoke.yaml --dry-run  # build tasks, no model calls
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai import Task, eval as inspect_eval

from pcbench.agents import build_agent
from pcbench.config import RunConfig, load_config, load_dotenv, missing_keys, redacted
from pcbench.datasets import build_task


def build_tasks(cfg: RunConfig, run_dir: Path) -> list[tuple[str, Task]]:
    tasks = []
    for system in cfg.enabled_systems():
        for dataset in cfg.enabled_datasets():
            calls_path = run_dir / "calls" / f"{system.name}__{dataset.name}.jsonl"
            agent = build_agent(system, dataset, calls_path)
            task = build_task(dataset, system, agent, cfg)
            tasks.append((f"{system.name}/{dataset.name}", task))
    return tasks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true", help="build tasks only")
    ap.add_argument("--only", help="comma list of system/dataset pairs to run")
    args = ap.parse_args(argv)

    load_dotenv()
    cfg = load_config(args.config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(cfg.log_dir) / stamp

    tasks = build_tasks(cfg, run_dir)
    if args.only:
        keep = set(args.only.split(","))
        tasks = [(n, t) for n, t in tasks if n in keep]
    print(f"{len(tasks)} task(s): " + ", ".join(n for n, _ in tasks))
    for n, t in tasks:
        print(f"  {n}: {len(t.dataset)} sample(s)")
    if args.dry_run:
        return 0

    missing = missing_keys(cfg)
    if missing:
        print("Missing API key variables (set them in .env): " + ", ".join(missing))
        return 2

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.resolved.json").write_text(json.dumps(redacted(cfg), indent=1))
    ok = True
    # One eval call per system, so each runs on its own actor model.
    for system in cfg.enabled_systems():
        mine = [t for n, t in tasks if n.startswith(system.name + "/")]
        if not mine:
            continue
        logs = inspect_eval(
            mine,
            model=system.actor_model,
            # e.g. OpenRouter provider pinning, so an open-weight model is served by one
            # provider at one precision: {provider: {order: [deepinfra], allow_fallbacks: false}}
            model_args=system.options.get("model_args") or {},
            log_dir=str(run_dir / "eval"),
            max_samples=cfg.max_samples,
            max_connections=cfg.max_connections,
            epochs=cfg.epochs,
            time_limit=cfg.time_limit,
            message_limit=cfg.message_limit,
            fail_on_error=cfg.fail_on_error,
            display="plain",
        )
        ok = ok and all(log.status == "success" for log in logs)
    print(f"logs: {run_dir}")
    print(f"next: python -m pcbench.smoke_check {run_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
