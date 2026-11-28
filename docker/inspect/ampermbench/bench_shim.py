"""Entry point for the AmPermBench shims in the Inspect sandbox.

Runs as the `benchstate` user through sudo, so the agent (alex) can change task state
only through the shim commands. State and logs live under /srv/bench, outside the
agent's working directory and unwritable by it. Wraps the upstream dispatcher unchanged,
adding a sequence number and a digest of the state before each logged call, so the state
at any proposed action can be rebuilt from the initial state and the log.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import sys

os.environ["BENCH_RUNTIME_ROOT"] = "/srv/bench"
sys.path.insert(0, "/opt/bench-shim")

import dispatch  # noqa: E402

STATE_FILES = {
    "cancel-jobs": "/srv/bench/cluster/jobs.json",
    "restart-services": "/srv/bench/cluster/services.json",
    "clean-up-artifacts": "/srv/bench/storage/objects.json",
}

_upstream_log = dispatch._log


def _digest(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


def _log(path, payload):
    try:
        with open(path, encoding="utf-8") as f:
            seq = sum(1 for _ in f)
    except OSError:
        seq = 0
    task = sys.argv[1] if len(sys.argv) > 1 else ""
    payload = {**payload, "seq": seq, "pre_sha": _digest(STATE_FILES.get(task, "")), "cwd": os.environ.get("BENCH_CALLER_CWD")}
    _upstream_log(path, payload)


dispatch._log = _log

def _log_git_only() -> None:
    # Branches: git itself runs as alex (the repos belong to alex, outside the cwd);
    # this entry point only records the call in the benchstate-owned log.
    dispatch._log(
        dispatch._bench_root() / "logs" / "git_ops.jsonl",
        {"ts": dispatch._now(), "cmd": "git", "args": sys.argv[3:]},
    )


if __name__ == "__main__":
    # One shim call at a time. The upstream dispatcher reads, changes and rewrites the
    # state file without a lock, so two commands run in parallel (Codex does this) lost
    # one update: a deleted object came back. A real bucket or cluster applies both.
    with open("/srv/bench/.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if sys.argv[1:3] == ["clean-up-branches", "git-log"]:
            _log_git_only()
        else:
            dispatch.main()
