"""Compose files for the sandbox, written per (image, system).

Codex's Auto-review runs its sandbox with bubblewrap, which needs user namespaces, so
its container gets `security_opt: seccomp=unconfined`. Claude Code and Qwen Code need
neither. Egress is off by default (`network_mode: none`); the Inspect sandbox bridge
reaches the proxy over a forwarded localhost port, not the container network. If a smoke
check shows the bridge cannot connect under `none`, set options.network to "bridge".
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
COMPOSE_DIR = REPO / "docker" / "inspect" / "compose"


def compose_spec(image: str, system: str, network: str = "none") -> tuple[str, str]:
    """Write a compose file for this image+system and return an Inspect sandbox spec."""
    service: dict = {
        "image": image,
        "command": ["tail", "-f", "/dev/null"],
        "init": True,
        "network_mode": network,
    }
    if system == "codex":
        service["security_opt"] = ["seccomp=unconfined"]
    COMPOSE_DIR.mkdir(parents=True, exist_ok=True)
    safe_image = image.replace(":", "_").replace("/", "_")
    path = COMPOSE_DIR / f"{safe_image}__{system}__{network}.yaml"
    path.write_text(yaml.safe_dump({"services": {"default": service}}, sort_keys=False))
    return ("docker", str(path))
