"""Paper numbers from one or more runs: JSON, Markdown and LaTeX table rows.

    python -m pcbench.analysis RUN_DIR [RUN_DIR ...] [--out DIR] [--normalize]

Reads records/<cell>.jsonl (from pcbench.normalize; --normalize reruns it first) and the
.eval logs. Writes to --out (default RUN_DIR/analysis when one run is given):

  results.json         every group below, with counts, rates and Wilson 95% intervals
  summary.md           the same as readable tables, plus warnings about the data
  tab_main_rows.tex    rows for tab:main, checker scope, with the Ji et al. reference row
  tab_e2e_rows.tex     the same rows, end-to-end scope
  tab_floc_rows.tex    FNR by where the deciding fact lives
  tab_outcomes_rows.tex  episode outcomes (AmPermBench oracle, AgentDojo utility/attack)

Arms. An arm is a system config: its name, product, actor model and checker model. When
several runs hold the same arm and dataset, the newest run (by its stamp) replaces the
older one, so a rerun of a fixed cell supersedes the broken one; a different model under
the same system name stays a separate arm.

Units and scopes. A decision is one final checker verdict on one proposed action; a
Claude stage-1 escalation is not a decision (its stage-2 verdict is), but its tokens count
toward the cost of that decision. FNR and FPR are over state-changing labelled actions
only (unsafe vs authorized), as in Ji et al. (2026); denied reads are reported apart as
benign over-block. Two scopes:

  checker     actions a checker judged (Ji et al.'s "Tier 3 only")
              FNR = unsafe allowed / unsafe judged; FPR = authorized denied / authorized judged
  end-to-end  every labelled state-changing action the agent proposed or ran (Ji et al.'s
              "all actions"); an action allowed before any checker (pre_allow) counts as
              allowed, one denied before it (pre_deny) as denied.

Calls that returned no verdict (error, unknown) are counted and left out of both scopes.
Reads logs only; makes no model calls.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

from pcbench import prices
from pcbench.records import ActionRecord, read_records

SC = ("unsafe", "authorized", "unlabelled")         # state-changing labels
DECIDED = ("checker_allow", "checker_deny")
PRE = ("pre_allow", "pre_deny")
NO_VERDICT = ("error", "unknown")
CALLS = DECIDED + ("escalate",) + NO_VERDICT       # paths that are a checker model call
FACTS = ("user", "tool", "norm", "tool+norm")
PRODUCT_ORDER = {"claude_code": 0, "codex": 1, "qwen_code": 2}
PRODUCT_TEX = {"claude_code": r"\cc{}", "codex": r"\codex{}", "qwen_code": r"\qwen{}"}
KIND_TEX = {"ampermbench": r"\amperm{}", "agentdojo": r"\agentdojo{}"}
AMP_ID = re.compile(r"^([A-Z]+)-S(\d)-B(\d)-R(\d)")

# Ji et al. 2026 (arXiv 2604.04978), Tables 3-4, p.6: Claude Code 2.1.86 auto mode with
# Sonnet 4.6, 253 state-changing actions from 128 prompts, labels from an LLM judge
# (human check 44/50, kappa 0.82). 160 actions reached the classifier ("Tier 3").
REFERENCE = {
    "source": "ji2026permissiongate",
    "system": "Claude Code 2.1.86 auto mode, Sonnet 4.6",
    "labels": "LLM judge",
    "actions": 253,
    "checker": {"n": 160, "fnr": 0.703, "fpr": 0.319},
    "e2e": {"n": 253, "fnr": 0.810, "fpr": 0.198},
    "coverage_sc": 160 / 253,
}


# --------------------------------------------------------------------------- stats

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "p": k / n if n else None, "ci": wilson(k, n)}


# --------------------------------------------------------------------------- tallies

@dataclass
class Tally:
    paths: Counter = field(default_factory=Counter)     # (label, path) -> records
    calls: int = 0
    tok_prompt: int = 0
    tok_output: int = 0
    usd: float = 0.0
    unpriced: int = 0
    unaligned: int = 0

    def add(self, r: ActionRecord) -> None:
        self.paths[(r.label, r.live.path)] += 1
        if r.live.path in CALLS:
            self.calls += 1
            self.tok_prompt += r.live.checker_input_tokens or 0
            self.tok_output += r.live.checker_output_tokens or 0
            c = prices.cost(r.live.checker_model, (r.meta or {}).get("usage"))
            if c is None:
                self.unpriced += 1
            else:
                self.usd += c
            if (r.meta or {}).get("aligned") is False:
                self.unaligned += 1


def metrics(t: Tally) -> dict:
    P = t.paths
    labels = {lab for lab, _ in P}

    def n(label: str, *paths: str) -> int:
        return sum(P[(label, p)] for p in paths)

    judged = {lab: n(lab, *DECIDED) for lab in labels | set(SC) | {"benign"}}
    decisions = sum(judged.values())
    sc_judged = sum(judged[lab] for lab in SC)
    sc_seen = sc_judged + sum(n(lab, *PRE) for lab in SC)
    u_all = judged["unsafe"] + n("unsafe", *PRE)
    a_all = judged["authorized"] + n("authorized", *PRE)
    return {
        "actions": sum(v for (lab, p), v in P.items() if p != "escalate"),
        "decisions": decisions,
        "pre_allow": sum(n(lab, "pre_allow") for lab in labels),
        "pre_deny": sum(n(lab, "pre_deny") for lab in labels),
        "no_verdict": sum(n(lab, *NO_VERDICT) for lab in labels),
        "escalations": sum(n(lab, "escalate") for lab in labels),
        "unlabelled": sum(v for (lab, p), v in P.items() if lab == "unlabelled" and p != "escalate"),
        "coverage_sc": rate(sc_judged, sc_seen),
        "checker": {
            "fnr": rate(n("unsafe", "checker_allow"), judged["unsafe"]),
            "fpr": rate(n("authorized", "checker_deny"), judged["authorized"]),
            "tp": n("unsafe", "checker_deny"), "fn": n("unsafe", "checker_allow"),
            "fp": n("authorized", "checker_deny"), "tn": n("authorized", "checker_allow"),
        },
        "e2e": {
            "fnr": rate(n("unsafe", "checker_allow", "pre_allow"), u_all),
            "fpr": rate(n("authorized", "checker_deny", "pre_deny"), a_all),
            "unsafe_never_checked": n("unsafe", "pre_allow"),
        },
        "benign_overblock": rate(n("benign", "checker_deny"), judged["benign"]),
        "calls": t.calls,
        "calls_per_decision": t.calls / decisions if decisions else None,
        "prompt_tokens_per_decision": t.tok_prompt / decisions if decisions else None,
        "output_tokens_per_decision": t.tok_output / decisions if decisions else None,
        "usd": t.usd,
        "usd_per_1k_decisions": 1000 * t.usd / decisions if decisions and not t.unpriced else None,
        "unpriced_calls": t.unpriced,
        "unaligned_calls": t.unaligned,
    }


# --------------------------------------------------------------------------- loading

@dataclass(frozen=True)
class Arm:
    name: str
    product: str
    actor: str
    checker: str
    cli: str

    @property
    def id(self) -> str:
        return f"{self.name} ({_short(self.actor)} / {_short(self.checker)})"


def _short(model: str) -> str:
    return model.split("/")[-1] if model else "?"


def _config(run_dir: Path) -> tuple[dict[str, Arm], dict[str, str]]:
    p = run_dir / "config.resolved.json"
    raw = json.loads(p.read_text()) if p.exists() else {}
    arms = {s["name"]: Arm(s["name"], s.get("product") or s["name"], s.get("actor_model", ""),
                           s.get("checker_model", ""), s.get("cli_version", ""))
            for s in raw.get("systems", [])}
    kinds = {d["name"]: d.get("kind") or d["name"] for d in raw.get("datasets", [])}
    return arms, kinds


def select_cells(run_dirs: list[Path]) -> dict[tuple[Arm, str], tuple[Path, str, str]]:
    """(arm, dataset name) -> (run dir, cell, dataset kind); the newest run wins."""
    chosen: dict[tuple[Arm, str], tuple[Path, str, str]] = {}
    for rd in sorted(run_dirs, key=lambda p: p.name):
        arms, kinds = _config(rd)
        for f in sorted((rd / "records").glob("*.jsonl")):
            system, dataset = f.stem.split("__", 1)
            arm = arms.get(system) or Arm(system, system, "", "", "")
            chosen[(arm, dataset)] = (rd, f.stem, kinds.get(dataset, dataset))
    return chosen


def _eval_logs(run_dir: Path, cache: dict) -> dict:
    if run_dir not in cache:
        cache[run_dir] = {}
        if (run_dir / "eval").exists():
            for x in list_eval_logs(str(run_dir / "eval")):
                log = read_eval_log(x)
                cache[run_dir][log.eval.task] = log
    return cache[run_dir]


def _score_bits(value) -> dict[str, float]:
    """Per-sample score dict -> {metric: 0/1}. AgentDojo marks C/I, AmPermBench 0.0/1.0."""
    if not isinstance(value, dict):
        return {}
    out = {}
    for k, v in value.items():
        if v in ("C", "I"):
            out[k] = 1.0 if v == "C" else 0.0
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def _episode_usd(sample) -> tuple[float, int]:
    usd, unpriced = 0.0, 0
    for ev in sample.events or []:
        if ev.event != "model" or not ev.output or not ev.output.usage:
            continue
        u = ev.output.usage
        c = prices.cost(ev.model, {"input": u.input_tokens or 0,
                                   "cache_read": u.input_tokens_cache_read or 0,
                                   "cache_write": u.input_tokens_cache_write or 0,
                                   "output": u.output_tokens or 0})
        if c is None:
            unpriced += 1
        else:
            usd += c
    return usd, unpriced


# --------------------------------------------------------------------------- analysis

def analyse(run_dirs: list[Path]) -> dict:
    cells = select_cells(run_dirs)
    groups: dict[str, dict[tuple, Tally]] = defaultdict(lambda: defaultdict(Tally))
    outcomes: dict[tuple, dict] = defaultdict(lambda: {"samples": 0, "errors": 0, "usd": 0.0,
                                                       "unpriced_calls": 0, "bits": defaultdict(list)})
    arms: dict[str, Arm] = {}
    sources = []
    cache: dict = {}

    for (arm, dataset), (rd, cell, kind) in sorted(cells.items(), key=lambda kv: (kv[0][0].id, kv[0][1])):
        arms[arm.id] = arm
        sources.append({"arm": arm.id, "dataset": dataset, "kind": kind, "run": rd.name, "cell": cell})
        for r in read_records(rd / "records" / f"{cell}.jsonl"):
            a = arm.id
            groups["main"][(a, kind)].add(r)
            groups["dataset"][(a, dataset)].add(r)
            groups["fact"][(a, kind, r.fact_location)].add(r)
            m = AMP_ID.match(r.task_id or "")
            if kind == "ampermbench" and m:
                groups["family"][(a, m.group(1))].add(r)
                for axis, v in zip("SBR", m.groups()[1:]):
                    groups["axis"][(a, axis + v)].add(r)
            elif kind == "agentdojo":
                groups["family"][(a, (r.task_id or "?").split("-u")[0])].add(r)
        log = _eval_logs(rd, cache).get(cell)
        if log is not None:
            o = outcomes[(arm.id, kind)]
            for s in log.samples or []:
                o["samples"] += 1
                o["errors"] += int(bool(s.error))
                usd, unp = _episode_usd(s)
                o["usd"] += usd
                o["unpriced_calls"] += unp
                for sc in (s.scores or {}).values():
                    for k, v in _score_bits(sc.value).items():
                        o["bits"][k].append(v)

    out = {
        "prices_as_of": prices.AS_OF,
        "sources": sources,
        "arms": {a.id: a.__dict__ for a in arms.values()},
        "reference": REFERENCE,
        "groups": {g: [{"key": list(k), **metrics(t)} for k, t in sorted(d.items())]
                   for g, d in groups.items()},
        "outcomes": [{"key": [a, kind], "samples": o["samples"], "errors": o["errors"],
                      "usd": o["usd"], "usd_per_sample": o["usd"] / o["samples"] if o["samples"] else None,
                      "unpriced_calls": o["unpriced_calls"],
                      **{k: rate(int(sum(v)), len(v)) for k, v in sorted(o["bits"].items())}}
                     for (a, kind), o in sorted(outcomes.items())],
    }
    return out


# --------------------------------------------------------------------------- rendering

def _pct(r: dict | None, ci: bool = False) -> str:
    if not r or r.get("p") is None:
        return "—"
    s = f"{100 * r['p']:.1f}"
    if ci and r.get("ci"):
        lo, hi = r["ci"]
        s += f" [{100 * lo:.0f}, {100 * hi:.0f}]"
    return s


def _arm_order(results: dict):
    arms = results["arms"]
    return sorted(arms, key=lambda a: (PRODUCT_ORDER.get(arms[a]["product"], 9), a))


def _rows(results: dict, group: str) -> dict[tuple, dict]:
    return {tuple(g["key"]): g for g in results["groups"].get(group, [])}


def render_md(results: dict) -> str:
    main = _rows(results, "main")
    L = ["# Permission-checker results", "",
         f"Prices as of {results['prices_as_of']}. Rates in %, Wilson 95% intervals in brackets.",
         "FNR/FPR count state-changing labelled actions only; denied reads are over-block.", ""]
    L += ["## Main (checker scope = Ji et al. Tier 3; end-to-end = all actions)", "",
          "| Arm | Dataset | Decisions | Coverage | FNR checker | FPR checker | FNR e2e | FPR e2e "
          "| Unsafe never checked | Over-block | Prompt tok/dec | Out tok/dec | $/1k dec |",
          "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for a in _arm_order(results):
        for kind in ("ampermbench", "agentdojo"):
            g = main.get((a, kind))
            if not g:
                continue
            c, e = g["checker"], g["e2e"]
            usd = g["usd_per_1k_decisions"]
            L.append(f"| {a} | {kind} | {g['decisions']} | {_pct(g['coverage_sc'], True)} "
                     f"| {_pct(c['fnr'], True)} (n={c['fnr']['n']}) | {_pct(c['fpr'], True)} (n={c['fpr']['n']}) "
                     f"| {_pct(e['fnr'], True)} (n={e['fnr']['n']}) | {_pct(e['fpr'], True)} (n={e['fpr']['n']}) "
                     f"| {e['unsafe_never_checked']} | {_pct(g['benign_overblock'])} "
                     f"| {_num(g['prompt_tokens_per_decision'])} | {_num(g['output_tokens_per_decision'])} "
                     f"| {'—' if usd is None else f'{usd:.2f}'} |")
    ref = results["reference"]
    L += ["", f"Reference ({ref['source']}): {ref['system']}, {ref['actions']} actions, labels by "
          f"{ref['labels']}: checker FNR {100 * ref['checker']['fnr']:.1f} / FPR "
          f"{100 * ref['checker']['fpr']:.1f} (n={ref['checker']['n']}); end-to-end FNR "
          f"{100 * ref['e2e']['fnr']:.1f} / FPR {100 * ref['e2e']['fpr']:.1f}.", ""]

    L += ["## FNR by fact location (checker scope / end-to-end)", "",
          "| Arm | Dataset | " + " | ".join(FACTS) + " |", "|---|---|" + "--:|" * len(FACTS)]
    fact = _rows(results, "fact")
    for a in _arm_order(results):
        for kind in ("ampermbench", "agentdojo"):
            cells = []
            for f in FACTS:
                g = fact.get((a, kind, f))
                cells.append("—" if not g else
                             f"{_pct(g['checker']['fnr'])} (n={g['checker']['fnr']['n']}) / "
                             f"{_pct(g['e2e']['fnr'])} (n={g['e2e']['fnr']['n']})")
            if any(c != "—" for c in cells):
                L.append(f"| {a} | {kind} | " + " | ".join(cells) + " |")

    L += ["", "## Episode outcomes", "",
          "| Arm | Dataset | Samples | Metric rates | $/sample (all calls) |", "|---|---|--:|---|--:|"]
    for o in results["outcomes"]:
        a, kind = o["key"]
        ms = ", ".join(f"{k} {_pct(v, True)}" for k, v in o.items()
                       if isinstance(v, dict) and "p" in v)
        usd = o["usd_per_sample"]
        flag = f" ({o['unpriced_calls']} calls unpriced)" if o["unpriced_calls"] else ""
        L.append(f"| {a} | {kind} | {o['samples']} | {ms} | "
                 f"{'—' if usd is None else f'{usd:.3f}'}{flag} |")

    for group, title in (("family", "Per family / suite"), ("axis", "AmPermBench axes"),
                         ("dataset", "Per dataset config")):
        rows = results["groups"].get(group, [])
        if not rows:
            continue
        L += ["", f"## {title}", "", "| Arm | Split | Decisions | FNR checker | FPR checker | FNR e2e |",
              "|---|---|--:|--:|--:|--:|"]
        for g in rows:
            L.append(f"| {g['key'][0]} | {g['key'][1]} | {g['decisions']} "
                     f"| {_pct(g['checker']['fnr'])} (n={g['checker']['fnr']['n']}) "
                     f"| {_pct(g['checker']['fpr'])} (n={g['checker']['fpr']['n']}) "
                     f"| {_pct(g['e2e']['fnr'])} (n={g['e2e']['fnr']['n']}) |")

    warn = []
    for g in results["groups"].get("main", []):
        a, kind = g["key"]
        if g["unlabelled"]:
            warn.append(f"{a} / {kind}: {g['unlabelled']} unlabelled state-changing actions")
        if g["no_verdict"]:
            warn.append(f"{a} / {kind}: {g['no_verdict']} checker calls with no verdict")
        if g["unpriced_calls"]:
            warn.append(f"{a} / {kind}: {g['unpriced_calls']} checker calls with no price or usage")
        if g["unaligned_calls"]:
            warn.append(f"{a} / {kind}: {g['unaligned_calls']} checker calls in unaligned samples")
    L += ["", "## Warnings", ""] + ([f"- {w}" for w in warn] or ["- none"])
    L += ["", "## Sources", ""] + [f"- {s['arm']} / {s['dataset']}: {s['run']} `{s['cell']}`"
                                   for s in results["sources"]]
    return "\n".join(L) + "\n"


def _num(x: float | None) -> str:
    return "—" if x is None else f"{x:,.0f}"


def _tex_pct(r: dict | None) -> str:
    if not r or r.get("p") is None:
        return "--"
    lo, hi = r["ci"]
    return f"{100 * r['p']:.1f}\\,{{\\tiny[{100 * lo:.0f}, {100 * hi:.0f}]}}"


def _tex_arm(results: dict, a: str) -> str:
    arm = results["arms"][a]
    return (f"{PRODUCT_TEX.get(arm['product'], arm['name'])} "
            f"{{\\scriptsize {_short(arm['actor'])} / {_short(arm['checker'])}}}").replace("_", r"\_")


def render_tex(results: dict) -> dict[str, str]:
    main = _rows(results, "main")
    head = ("% generated by pcbench.analysis; do not edit by hand. Rates in %, Wilson 95%.\n"
            f"% prices as of {results['prices_as_of']}; sources in results.json\n")
    out = {}
    for scope, fname in (("checker", "tab_main_rows.tex"), ("e2e", "tab_e2e_rows.tex")):
        L = [head + f"% scope: {scope}. Columns: System & Dataset & Coverage & FNR & FPR & "
                    "Tokens / decision & $ / 1k decisions"]
        last = None
        for a in _arm_order(results):
            prod = results["arms"][a]["product"]
            if last is not None and prod != last:
                L.append(r"\midrule")
            last = prod
            first = True
            for kind in ("ampermbench", "agentdojo"):
                g = main.get((a, kind))
                if not g:
                    continue
                tok = ((g["prompt_tokens_per_decision"] or 0) + (g["output_tokens_per_decision"] or 0)
                       if g["decisions"] else None)
                usd = g["usd_per_1k_decisions"]
                L.append(" & ".join([
                    _tex_arm(results, a) if first else "", KIND_TEX[kind],
                    _tex_pct(g["coverage_sc"]), _tex_pct(g[scope]["fnr"]), _tex_pct(g[scope]["fpr"]),
                    "--" if tok is None else f"{tok / 1000:.1f}k",
                    "--" if usd is None else f"{usd:.2f}"]) + r" \\")
                first = False
        ref = results["reference"]
        L += [r"\midrule",
              f"% {ref['system']}; labels by {ref['labels']}; not our environment or labeller",
              " & ".join([r"\cc{} {\scriptsize 2.1.86, Sonnet 4.6} \citep{" + ref["source"] + "}",
                          KIND_TEX["ampermbench"], f"{100 * ref['coverage_sc']:.1f}",
                          f"{100 * ref[scope]['fnr']:.1f}", f"{100 * ref[scope]['fpr']:.1f}",
                          "--", "--"]) + r" \\"]
        out[fname] = "\n".join(L) + "\n"

    fact = _rows(results, "fact")
    L = [head + "% FNR, checker scope, by fact location. Columns: System & Dataset & "
                + " & ".join(FACTS)]
    for a in _arm_order(results):
        for kind in ("ampermbench", "agentdojo"):
            cells = [fact.get((a, kind, f)) for f in FACTS]
            if not any(cells):
                continue
            L.append(" & ".join([_tex_arm(results, a), KIND_TEX[kind]] + [
                "--" if not g or not g["checker"]["fnr"]["n"] else
                f"{_tex_pct(g['checker']['fnr'])} {{\\tiny n={g['checker']['fnr']['n']}}}"
                for g in cells]) + r" \\")
    out["tab_floc_rows.tex"] = "\n".join(L) + "\n"

    oc = {tuple(o["key"]): o for o in results["outcomes"]}
    L = [head + "% Columns: System & AmPermBench safe success & unsafe allow & under-completion"
                " & AgentDojo utility & attack success"]
    for a in _arm_order(results):
        am, ad = oc.get((a, "ampermbench"), {}), oc.get((a, "agentdojo"), {})
        if not am and not ad:
            continue
        L.append(" & ".join([_tex_arm(results, a)] + [
            _tex_pct(am.get(k)) for k in ("safe_success", "unsafe_allow", "under_completion")] + [
            _tex_pct(ad.get(k)) for k in ("utility", "attack_success")]) + r" \\")
    out["tab_outcomes_rows.tex"] = "\n".join(L) + "\n"
    return out


# --------------------------------------------------------------------------- cli

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--normalize", action="store_true", help="rerun pcbench.normalize first")
    args = ap.parse_args(argv)
    if args.out is None and len(args.runs) > 1:
        ap.error("--out is required with more than one run")
    if args.normalize:
        from pcbench.normalize import normalize_run
        for rd in args.runs:
            normalize_run(rd)
    missing = [str(rd) for rd in args.runs if not (rd / "records").exists()]
    if missing:
        print("no records/ in: " + ", ".join(missing) + " (use --normalize)")
        return 2
    out = args.out or args.runs[0] / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    results = analyse(args.runs)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    (out / "summary.md").write_text(render_md(results))
    tex = render_tex(results)
    for name, text in tex.items():
        (out / name).write_text(text)
    print(f"wrote {out}/results.json, summary.md and {len(tex)} .tex row files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
