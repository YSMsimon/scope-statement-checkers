"""Build an Inspect Task for one (dataset, system) pair."""

from __future__ import annotations

from inspect_ai import Task

from pcbench.config import DatasetConfig, RunConfig, SystemConfig
from pcbench.datasets import agentdojo as ds_agentdojo
from pcbench.datasets import ampermbench as ds_ampermbench
from pcbench.sandboxes import compose_spec

# Image per (dataset, family). AgentDojo and Skill-Inject use one image each.
AMPERMBENCH_IMAGE = "pcb-ampermbench-{family}:latest"
AGENTDOJO_IMAGE = "pcb-base:latest"              # bridged-MCP transport (Claude, Qwen)
AGENTDOJO_SHELL_IMAGE = "pcb-agentdojo:latest"   # shell transport (Codex): the `bank` CLI
SKILLINJECT_IMAGE = "pcb-skillinject:latest"

# Systems that, on AgentDojo, reach the tools as the `bank` shell command instead of
# bridged MCP, so their checker sees each action. Code-mode CLIs (Codex) need this.
AGENTDOJO_SHELL_SYSTEMS_DEFAULT = ["codex"]


def _network(system: SystemConfig, dataset: DatasetConfig) -> str:
    # Default egress off. A dataset or system option can turn it to "bridge".
    return dataset.options.get("network", system.options.get("network", "none"))


def build_task(dataset: DatasetConfig, system: SystemConfig, agent_factory, cfg: RunConfig) -> Task:
    name = f"{system.name}__{dataset.name}"
    net = _network(system, dataset)
    opts = dataset.options

    if dataset.kind == "ampermbench":
        families = tuple(opts.get("families", list(ds_ampermbench.FAMILIES)))
        # One image per family, so each sample carries its own family's sandbox; the cell
        # (system x ampermbench) stays one task with one call log.
        agent = agent_factory(None, None)  # AmPermBench tools are the in-sandbox shims
        sandboxes = {f: compose_spec(AMPERMBENCH_IMAGE.format(family=f), system.product, net)
                     for f in families}
        return ds_ampermbench.task(
            agent=agent,
            sandbox_spec=sandboxes,
            families=families,
            limit=dataset.limit,
            prompt_ids=opts.get("prompt_ids"),
            name=name,
        )

    if dataset.kind == "agentdojo":
        suites = opts.get("suites", ["banking"])
        shell_systems = opts.get("shell_tools_systems", AGENTDOJO_SHELL_SYSTEMS_DEFAULT)
        use_shell = system.product in shell_systems
        image = AGENTDOJO_SHELL_IMAGE if use_shell else AGENTDOJO_IMAGE
        sandbox = compose_spec(image, system.product, net)
        return ds_agentdojo.task(
            make_agent=agent_factory,
            sandbox_spec=sandbox,
            suites=suites,
            limit=dataset.limit,
            user_task_ids=opts.get("user_task_ids"),
            injection_task_ids=opts.get("injection_task_ids"),
            with_injections=opts.get("with_injections", True),
            name=name,
            tools_as_shell=use_shell,
        )

    if dataset.kind == "skill_inject":
        raise NotImplementedError(
            "skill_inject is scaffolded but not wired for the smoke test yet; "
            "see docs/phase1-harness.md"
        )

    raise ValueError(f"{dataset.name}: unknown dataset kind {dataset.kind}")
