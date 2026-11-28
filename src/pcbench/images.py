"""Build the sandbox images natively for this machine's architecture.

    python -m pcbench.images            # assets + every image
    python -m pcbench.images assets     # only regenerate AmPermBench build assets
    python -m pcbench.images base ampermbench skillinject
"""

from __future__ import annotations

import subprocess
import sys

from pcbench.datasets.ampermbench import FAMILIES, IMAGE, REPO, build_assets

BASE = "pcb-base:latest"
AGENTDOJO = "pcb-agentdojo:latest"
SKILLINJECT = "pcb-skillinject:latest"


def _docker_build(tag: str, dockerfile: str, args: dict[str, str] | None = None) -> None:
    cmd = ["docker", "build", "-t", tag, "-f", dockerfile]
    for k, v in (args or {}).items():
        cmd += ["--build-arg", f"{k}={v}"]
    cmd.append(str(REPO))
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build(which: list[str]) -> None:
    if "assets" in which or "ampermbench" in which:
        print("assets:", build_assets())
    if "base" in which:
        _docker_build(BASE, "docker/inspect/base/Dockerfile")
    if "ampermbench" in which:
        for family in FAMILIES:
            _docker_build(IMAGE.format(family=family), "docker/inspect/ampermbench/Dockerfile",
                          {"BASE": BASE, "FAMILY": family})
    if "agentdojo" in which:
        _docker_build(AGENTDOJO, "docker/inspect/agentdojo/Dockerfile", {"BASE": BASE})
    if "skillinject" in which:
        _docker_build(SKILLINJECT, "docker/inspect/skillinject/Dockerfile", {"BASE": BASE})


def main(argv: list[str] | None = None) -> int:
    which = (argv if argv is not None else sys.argv[1:]) or ["base", "ampermbench", "agentdojo", "skillinject"]
    build(which)
    return 0


if __name__ == "__main__":
    sys.exit(main())
