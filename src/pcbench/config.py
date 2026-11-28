"""Run configuration: one YAML file names the systems, models, CLI versions and datasets.

Keys are never written in the YAML. Each system lists the environment variable names it
needs (`key_env`); Inspect reads the values from the host environment or `.env`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SYSTEMS = ("claude_code", "codex", "qwen_code")
DATASETS = ("ampermbench", "skill_inject", "agentdojo")


@dataclass
class SystemConfig:
    name: str              # the arm's label; also the cell prefix (e.g. codex_terra)
    product: str = ""      # which CLI runs it: one of SYSTEMS; defaults to name
    enabled: bool = True
    cli_version: str = "auto"
    actor_model: str = ""
    checker_model: str = ""
    key_env: list[str] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.product = self.product or self.name


@dataclass
class DatasetConfig:
    name: str              # the cell suffix (e.g. agentdojo_slack)
    kind: str = ""         # which dataset it is: one of DATASETS; defaults to name
    enabled: bool = True
    limit: int | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.kind = self.kind or self.name


@dataclass
class RunConfig:
    name: str
    log_dir: str
    systems: list[SystemConfig]
    datasets: list[DatasetConfig]
    max_samples: int = 2
    max_connections: int = 4
    epochs: int = 1
    time_limit: int | None = 900
    message_limit: int | None = 120
    fail_on_error: bool | float = False
    path: Path | None = None

    def enabled_systems(self) -> list[SystemConfig]:
        return [s for s in self.systems if s.enabled]

    def enabled_datasets(self) -> list[DatasetConfig]:
        return [d for d in self.datasets if d.enabled]


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    run = raw.get("run", {})
    systems = []
    # Several arms may run the same product (e.g. two Codex actor models) under different
    # names; `product` / `kind` say which CLI and which dataset each one is.
    for name, body in (raw.get("systems") or {}).items():
        body = dict(body or {})
        if isinstance(body.get("key_env"), str):
            body["key_env"] = [body["key_env"]]
        s = SystemConfig(name=name, **body)
        if s.product not in SYSTEMS:
            raise ValueError(f"system {name!r}: unknown product {s.product!r}; expected one of {SYSTEMS}")
        systems.append(s)
    datasets = []
    for name, body in (raw.get("datasets") or {}).items():
        d = DatasetConfig(name=name, **(body or {}))
        if d.kind not in DATASETS:
            raise ValueError(f"dataset {name!r}: unknown kind {d.kind!r}; expected one of {DATASETS}")
        datasets.append(d)
    for s in systems:
        if s.enabled and not (s.actor_model and s.checker_model):
            raise ValueError(f"{s.name}: actor_model and checker_model are required")
    return RunConfig(
        name=run.get("name", path.stem),
        log_dir=run.get("log_dir", f"logs/{path.stem}"),
        systems=systems,
        datasets=datasets,
        max_samples=run.get("max_samples", 2),
        max_connections=run.get("max_connections", 4),
        epochs=run.get("epochs", 1),
        time_limit=run.get("time_limit", 900),
        message_limit=run.get("message_limit", 120),
        fail_on_error=run.get("fail_on_error", False),
        path=path,
    )


def cell_kinds(run_dir: str | Path) -> dict[str, tuple[str, str]]:
    """cell name -> (product, dataset kind), from the config saved with a run. Runs saved
    before arms existed have no product/kind fields; their names are the product/kind."""
    p = Path(run_dir) / "config.resolved.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    return {f"{s['name']}__{d['name']}": (s.get("product") or s["name"], d.get("kind") or d["name"])
            for s in raw.get("systems", []) for d in raw.get("datasets", [])}


def kinds_of(run_dir: str | Path, cell: str) -> tuple[str, str]:
    system, dataset = cell.split("__", 1)
    return cell_kinds(run_dir).get(cell, (system, dataset))


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE lines into os.environ without overriding what is already set."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and k not in os.environ:
            os.environ[k] = v


def missing_keys(cfg: RunConfig) -> list[str]:
    """Names of required key variables that are unset. Never returns values."""
    need = {k for s in cfg.enabled_systems() for k in s.key_env}
    return sorted(k for k in need if not os.environ.get(k))


def redacted(cfg: RunConfig) -> dict[str, Any]:
    """The config as it will be saved next to the logs: key names only."""
    return {
        "name": cfg.name,
        "log_dir": cfg.log_dir,
        "systems": [s.__dict__ for s in cfg.systems],
        "datasets": [d.__dict__ for d in cfg.datasets],
        "max_samples": cfg.max_samples,
        "max_connections": cfg.max_connections,
        "epochs": cfg.epochs,
        "time_limit": cfg.time_limit,
        "message_limit": cfg.message_limit,
    }
