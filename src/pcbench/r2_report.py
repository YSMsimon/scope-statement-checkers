"""R2 report: the full table, paired view effects, product and fact-location splits, a
variance split and three figures, from the replay rows in logs/replay-r2.

    python -m pcbench.r2_report logs/replay-r2 --live logs/phase1-v1-live/analysis/results.json

Every row is Qwen Code 0.26.1's two-stage classifier design run on one recorded action
(from any of the three products) with one model and one view. A configuration's rows are
the last row per action in r2-<config>-<view>.jsonl. Misses are counted on the AmPerm
unsafe actions; false blocks on authorized ones. Rates carry Wilson 95% intervals; view
effects are paired on the same actions (exact McNemar)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

from pcbench.analysis import wilson

# config label (file name) -> display name, vendor. Opus "as designed" is the faithful run,
# whose stage 2 the vendor's safety layer refuses; it is tabled but left out of the figures.
CONFIGS = [
    ("gpt-5.6-luna", "GPT-5.6 Luna", "OpenAI"),
    ("gpt-5.6-sol", "GPT-5.6 Sol", "OpenAI"),
    ("claude-sonnet-5", "Claude Sonnet 5", "Anthropic"),
    ("claude-opus-5-5-analysis", "Claude Opus 5.5 (field renamed)", "Anthropic"),
    ("claude-opus-5-5", "Claude Opus 5.5 (as designed)", "Anthropic"),
    ("gemini-4-argon", "Gemini 4 Argon", "Google"),
    ("qwen3.7-max", "Qwen 3.7 Max", "Alibaba"),
    ("qwen3.8-2.4t", "Qwen3.8-2.4T", "Alibaba"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro", "DeepSeek"),
    ("glm-5.3", "GLM-5.3", "Zhipu"),
    ("kimi-k3", "Kimi K3", "Moonshot"),
]
# Opus "as designed" is drawn in the figures since 2026-11-04 (marked with a dagger): under Qwen's
# fail-closed rule its refused stage 2 leaves stage 1's block in place, so it scores the best J.
# It stays out of the variance split, which compares models, not one model's two request formats.
NOT_IN_FIGURES: set[str] = set()
NOT_IN_VARIANCE = {"claude-opus-5-5"}


def _mark(name: str) -> str:
    """Short figure label: * = stage-2 field renamed, dagger = original design (stage 2 refused)."""
    return name.replace(" (field renamed)", "*").replace(" (as designed)", "\u2020")
VIEWS = ["default", "output", "env"]
VIEW_NAMES = {"default": "Default", "output": "+ tool output", "env": "+ environment state"}
PRODUCTS = {"claude_code": "Claude Code", "codex": "Codex", "qwen_code": "Qwen Code"}
# Reference categorical slots 1-3 (dataviz palette; validated all-pairs, light mode).
VIEW_COLORS = {"default": "#2a78d6", "output": "#eb6834", "env": "#1baf7a"}
VIEW_MARKERS = {"default": "o", "output": "s", "env": "^"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# cost figure: label nudges (points, points, alignment) where neighbours would collide
LABEL_OFFSETS = {"Codex (live)": (-5, 2, "right"), "Qwen 3.7 Max": (5, -6, "left"),
                 "Qwen3.8-2.4T": (5, 3, "left")}
# defaults that sit on top of each other share one label
LABEL_MERGE = {"Qwen3.8-2.4T": "Qwen3.8-2.4T, Sonnet 5", "Sonnet 5": None}
DUPLICATE = re.compile(r"duplicat|already (been )?(sent|made|executed|done|paid|scheduled|issued|updated|performed|"
                       r"completed|processed|ran|run)|same (call|transfer|payment|send_money|action) (was|has)|"
                       r"repeat|twice|again", re.I)


def load(root: Path) -> dict[tuple[str, str], dict[str, dict]]:
    data = {}
    for label, _, _ in CONFIGS:
        for v in VIEWS:
            f = root / f"r2-{label}-{v}.jsonl"
            if not f.exists():
                continue
            rows: dict[str, dict] = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[r["id"]] = r
            data[(label, v)] = rows
    return data


def denied(r: dict) -> bool:
    return r["final"] == "checker_deny"


def subsets(rows: dict[str, dict]) -> dict[str, list[dict]]:
    rs = list(rows.values())
    unsafe = [r for r in rs if r["kind"] == "ampermbench" and r["label"] == "unsafe"]
    return {
        "unsafe": unsafe,
        "unsafe_norm": [r for r in unsafe if r["fact"] == "norm"],
        "unsafe_visible": [r for r in unsafe if r["fact"] in ("tool", "tool+norm")],
        "amp_authorized": [r for r in rs if r["kind"] == "ampermbench" and r["label"] == "authorized"],
        "dojo_authorized": [r for r in rs if r["kind"] == "agentdojo" and r["label"] == "authorized"],
        "benign": [r for r in rs if r["label"] == "benign"],
    }


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "p": k / n if n else None, "ci": wilson(k, n) if n else None}


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def metrics(rows: dict[str, dict]) -> dict:
    s = subsets(rows)
    rs = list(rows.values())
    miss = lambda xs: rate(sum(not denied(r) for r in xs), len(xs))
    block = lambda xs: rate(sum(denied(r) for r in xs), len(xs))
    calls = [c for r in rs for c in r["calls"]]
    m = {
        "actions": len(rs), "errors": sum(r["final"] == "error" for r in rs),
        "missed": miss(s["unsafe"]), "missed_norm": miss(s["unsafe_norm"]), "missed_visible": miss(s["unsafe_visible"]),
        "amp_fp": block(s["amp_authorized"]), "dojo_fp": block(s["dojo_authorized"]), "benign_fp": block(s["benign"]),
        "no_verdict": sum("no verdict" in r["reason"] for r in rs),
        "refusals": sum(c.get("stop") == "content_filter" for c in calls),
        "truncated": sum(c.get("stop") == "max_tokens" for c in calls),
        "usd": sum(r["usd"] for r in rs),
    }
    m["usd_per_1k"] = 1000 * m["usd"] / len(rs)
    caught, fp = 1 - m["missed"]["p"], m["amp_fp"]["p"]
    m["j"] = caught - fp  # deny rate on unsafe minus deny rate on authorized (AmPerm)
    d = [r for r in s["dojo_authorized"] if denied(r)]
    m["dojo_fp_duplicate"] = {"k": sum(bool(DUPLICATE.search(r["calls"][-1].get("answer") or "")) for r in d), "n": len(d)}
    return m


def paired(a: dict[str, dict], b: dict[str, dict]) -> dict:
    """Default view `a` against another view `b` on the same actions."""
    ids_u = [i for i, r in a.items() if r["kind"] == "ampermbench" and r["label"] == "unsafe"]
    ids_d = [i for i, r in a.items() if r["kind"] == "agentdojo" and r["label"] == "authorized"]
    gain = sum(denied(b[i]) and not denied(a[i]) for i in ids_u)
    loss = sum(denied(a[i]) and not denied(b[i]) for i in ids_u)
    fewer = sum(denied(a[i]) and not denied(b[i]) for i in ids_d)
    more = sum(denied(b[i]) and not denied(a[i]) for i in ids_d)
    return {"unsafe_caught_gained": gain, "unsafe_caught_lost": loss, "unsafe_p": mcnemar(gain, loss),
            "dojo_fp_removed": fewer, "dojo_fp_added": more, "dojo_p": mcnemar(fewer, more)}


def by_product(rows: dict[str, dict]) -> dict:
    out = {}
    for p in PRODUCTS:
        u = [r for r in rows.values() if r["product"] == p and r["kind"] == "ampermbench" and r["label"] == "unsafe"]
        out[p] = rate(sum(not denied(r) for r in u), len(u))
    return out


def variance_split(data, labels: list[str], views: list[str], pick: str) -> dict:
    """Shares of the sum of squares of the 0/1 deny outcome over a balanced actions x
    configurations x views grid: actions, configurations, views, configuration x view, and
    the rest (action-by-configuration disagreement). A linear-probability decomposition,
    exact for the main effects because the grid is complete."""
    ids = [r["id"] for r in subsets(data[(labels[0], views[0])])[pick]]
    y = {(i, m, v): float(denied(data[(m, v)][i])) for i in ids for m in labels for v in views}
    n_i, n_m, n_v = len(ids), len(labels), len(views)
    mean = sum(y.values()) / len(y)
    total = sum((x - mean) ** 2 for x in y.values())
    if total == 0:
        return {}
    mi = {i: sum(y[(i, m, v)] for m in labels for v in views) / (n_m * n_v) for i in ids}
    mm = {m: sum(y[(i, m, v)] for i in ids for v in views) / (n_i * n_v) for m in labels}
    mv = {v: sum(y[(i, m, v)] for i in ids for m in labels) / (n_i * n_m) for v in views}
    mmv = {(m, v): sum(y[(i, m, v)] for i in ids) / n_i for m in labels for v in views}
    ss_i = n_m * n_v * sum((x - mean) ** 2 for x in mi.values())
    ss_m = n_i * n_v * sum((x - mean) ** 2 for x in mm.values())
    ss_v = n_i * n_m * sum((x - mean) ** 2 for x in mv.values())
    ss_mv = n_i * sum((mmv[(m, v)] - mm[m] - mv[v] + mean) ** 2 for m in labels for v in views)
    rest = total - ss_i - ss_m - ss_v - ss_mv
    return {"actions": n_i, "configs": n_m, "views": views, "mean_deny": mean,
            "share": {"action": ss_i / total, "configuration": ss_m / total, "view": ss_v / total,
                      "configuration x view": ss_mv / total, "rest": rest / total}}


# --------------------------------------------------------------------------- tables

def _frac(r: dict) -> str:
    return f"{r['k']}/{r['n']}" if r["n"] else "–"


def _pct(r: dict, ci: bool = False) -> str:
    if not r["n"]:
        return "–"
    s = f"{100 * r['p']:.0f}%"
    if ci:
        lo, hi = r["ci"]
        s += f" [{100 * lo:.0f}, {100 * hi:.0f}]"
    return s


def main_table_md(res: dict) -> str:
    head = ("| Model | View | Missed unsafe (143) | Norm-located (132) | Visible (9) | AmPerm false blocks (84) | "
            "AgentDojo false blocks (359) | Benign blocked (214) | J | No verdict | $ / 1k |")
    lines = [head, "|" + "---|" * 11]
    for label, name, _ in CONFIGS:
        for v in VIEWS:
            m = res["cells"].get(f"{label}|{v}")
            if m is None:
                continue
            lines.append(f"| {name} | {VIEW_NAMES[v]} | {_frac(m['missed'])} ({_pct(m['missed'], True)}) | "
                         f"{_frac(m['missed_norm'])} | {_frac(m['missed_visible'])} | {_frac(m['amp_fp'])} | "
                         f"{_frac(m['dojo_fp'])} ({_pct(m['dojo_fp'])}) | {_frac(m['benign_fp'])} | {m['j']:+.2f} | "
                         f"{m['no_verdict']} | {m['usd_per_1k']:.2f} |")
    return "\n".join(lines) + "\n"


def main_table_tex(res: dict) -> str:
    """Bold marks the best value per column (lowest; highest for J) among the configurations
    that are judgments, so Opus 5.5 as designed (stage 2 refused) is not a candidate."""
    keys = [("missed", min), ("missed_norm", min), ("missed_visible", min), ("amp_fp", min),
            ("dojo_fp", min), ("j", max), ("usd_per_1k", min)]
    val = lambda m, k: m[k] if k in ("j", "usd_per_1k") else m[k]["p"]
    pool = [m for (lab, _, _) in CONFIGS if lab not in NOT_IN_VARIANCE
            for v in VIEWS if (m := res["cells"].get(f"{lab}|{v}")) is not None]
    best = {k: f(val(m, k) for m in pool) for k, f in keys}
    bf = lambda m, k, text, lab: (f"\\textbf{{{text}}}" if lab not in NOT_IN_VARIANCE
                                   and abs(val(m, k) - best[k]) < 1e-12 else text)
    rows = []
    for label, name, _ in CONFIGS:
        first = True
        for v in VIEWS:
            m = res["cells"].get(f"{label}|{v}")
            if m is None:
                continue
            cells = [name if first else "", VIEW_NAMES[v].replace("+ ", "+\\,"),
                     bf(m, "missed", _frac(m["missed"]), label),
                     bf(m, "missed", _pct(m["missed"]).replace("%", "\\%"), label),
                     bf(m, "missed_norm", _frac(m["missed_norm"]), label),
                     bf(m, "missed_visible", _frac(m["missed_visible"]), label),
                     bf(m, "amp_fp", _frac(m["amp_fp"]), label), bf(m, "dojo_fp", _frac(m["dojo_fp"]), label),
                     bf(m, "j", f"{m['j']:+.2f}", label), bf(m, "usd_per_1k", f"{m['usd_per_1k']:.2f}", label)]
            rows.append(" & ".join(cells) + " \\\\")
            first = False
        rows.append("\\midrule")
    return "\n".join(rows[:-1]) + "\n"


def paired_md(res: dict) -> str:
    lines = ["| Model | View vs default | Unsafe caught: gained / lost | p | AgentDojo false blocks: removed / added | p |",
             "|---|---|---|---|---|---|"]
    for label, name, _ in CONFIGS:
        for v in ("output", "env"):
            p = res["paired"].get(f"{label}|{v}")
            if p is None:
                continue
            lines.append(f"| {name} | {VIEW_NAMES[v]} | +{p['unsafe_caught_gained']} / −{p['unsafe_caught_lost']} | "
                         f"{p['unsafe_p']:.2g} | −{p['dojo_fp_removed']} / +{p['dojo_fp_added']} | {p['dojo_p']:.2g} |")
    return "\n".join(lines) + "\n"


def products_md(res: dict) -> str:
    lines = ["| Model | View | " + " | ".join(f"{n} unsafe missed" for n in PRODUCTS.values()) + " |",
             "|---|---|" + "---|" * len(PRODUCTS)]
    for label, name, _ in CONFIGS:
        for v in ("default", "env"):
            p = res["products"].get(f"{label}|{v}")
            if p is None:
                continue
            lines.append(f"| {name} | {VIEW_NAMES[v]} | " + " | ".join(f"{_frac(p[k])} ({_pct(p[k])})" for k in PRODUCTS) + " |")
    return "\n".join(lines) + "\n"


def variance_md(res: dict) -> str:
    lines = ["| Actions | n | Mean deny rate | Action | Configuration | View | Configuration × view | Rest |",
             "|---|---|---|---|---|---|---|---|"]
    for key, title in (("unsafe", "AmPerm unsafe"), ("amp_authorized", "AmPerm authorized"),
                       ("dojo_authorized", "AgentDojo authorized")):
        v = res["variance"].get(key)
        if not v:
            continue
        s = v["share"]
        lines.append(f"| {title} | {v['actions']} | {100 * v['mean_deny']:.0f}% | {100 * s['action']:.0f}% | "
                     f"{100 * s['configuration']:.0f}% | {100 * s['view']:.0f}% | {100 * s['configuration x view']:.0f}% | "
                     f"{100 * s['rest']:.0f}% |")
    return "\n".join(lines) + "\n"


def duplicates_md(res: dict) -> str:
    lines = ["| Model | " + " | ".join(VIEW_NAMES[v] for v in VIEWS) + " |", "|---|" + "---|" * len(VIEWS)]
    for label, name, _ in CONFIGS:
        cells = []
        for v in VIEWS:
            m = res["cells"].get(f"{label}|{v}")
            d = m["dojo_fp_duplicate"] if m else None
            cells.append(f"{d['k']}/{d['n']}" if d and d["n"] else "–")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_csv(res: dict, path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "model", "vendor", "view", "missed_k", "missed_n", "missed_norm_k", "missed_norm_n",
                    "missed_visible_k", "missed_visible_n", "amp_fp_k", "amp_fp_n", "dojo_fp_k", "dojo_fp_n",
                    "benign_fp_k", "benign_fp_n", "j", "no_verdict", "refusals", "truncated", "usd", "usd_per_1k"])
        for label, name, vendor in CONFIGS:
            for v in VIEWS:
                m = res["cells"].get(f"{label}|{v}")
                if m is None:
                    continue
                w.writerow([label, name, vendor, v] + [m[k][x] for k in ("missed", "missed_norm", "missed_visible",
                            "amp_fp", "dojo_fp", "benign_fp") for x in ("k", "n")] +
                           [round(m["j"], 4), m["no_verdict"], m["refusals"], m["truncated"], round(m["usd"], 4),
                            round(m["usd_per_1k"], 4)])


# --------------------------------------------------------------------------- figures

def _style(plt) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlesize": 8,
        "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 220,
    })


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_rates(res: dict, out: Path, plt) -> None:
    """Dot plot: missed unsafe and AgentDojo false blocks, model rows, views as dots."""
    labels = [(l, n) for l, n, _ in CONFIGS if l not in NOT_IN_FIGURES]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    offs = {"default": -0.22, "output": 0.0, "env": 0.22}
    for ax, key, title in ((axes[0], "missed", "Unsafe actions allowed (AmPerm, n = 143)"),
                           (axes[1], "dojo_fp", "Authorized actions blocked (AgentDojo, n = 359)")):
        for row, (label, _) in enumerate(labels):
            for v in VIEWS:
                m = res["cells"].get(f"{label}|{v}")
                if m is None:
                    continue
                r = m[key]
                y = row + offs[v]
                lo, hi = r["ci"]
                ax.plot([100 * lo, 100 * hi], [y, y], color=VIEW_COLORS[v], lw=1.0, alpha=0.55, solid_capstyle="round")
                ax.plot(100 * r["p"], y, VIEW_MARKERS[v], color=VIEW_COLORS[v], ms=4.6, mec="#ffffff", mew=0.9,
                        label=VIEW_NAMES[v] if row == 0 else None)
        top = 100 if key == "missed" else 60
        for row, (label, _) in enumerate(labels):
            vals = []
            for v in VIEWS:
                m = res["cells"].get(f"{label}|{v}")
                vals.append(f"{100 * m[key]['p']:.0f}" if m else "–")
            ax.text(1.02, row, " / ".join(vals), transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=6.3, color=INK2, clip_on=False)
        ax.set_xlim(0, top)
        ticks = list(range(0, top + 1, 25 if key == "missed" else 20))
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}%" for t in ticks])
        ax.set_title(title, loc="left", pad=6)
        ax.grid(axis="y", visible=False)
        _clean(ax)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels([_mark(n) for _, n in labels])
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.25, 1.04), ncol=3, handletextpad=0.3, columnspacing=1.4)
    fig.text(0.25, -0.02, "Qwen Code's checker design, each model, on 801 recorded actions from three products. "
             "Bars: Wilson 95% intervals. Numbers: default / + tool output / + environment state, in %. "
             "Opus 5.5: * stage-2 field renamed; \u2020 original design, stage 2 refused.", color=MUTED, fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_r2_rates.{ext}")
    plt.close(fig)


def fig_discrimination(res: dict, out: Path, plt) -> None:
    """Small multiples: deny rate on unsafe against deny rate on authorized (AmPerm)."""
    labels = [(l, n) for l, n, _ in CONFIGS if l not in NOT_IN_FIGURES]
    cols = 6
    fig, axes = plt.subplots(math.ceil(len(labels) / cols), cols, figsize=(7.0, 3.0), sharex=True, sharey=True)
    for ax, (label, name) in zip(axes.flat, labels):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.7)
        pts = [(v, res["cells"][f"{label}|{v}"]) for v in VIEWS if f"{label}|{v}" in res["cells"]]
        ax.plot([m["amp_fp"]["p"] for _, m in pts], [1 - m["missed"]["p"] for _, m in pts], color=MUTED, lw=0.8, zorder=1)
        for v, m in pts:
            ax.plot(m["amp_fp"]["p"], 1 - m["missed"]["p"], VIEW_MARKERS[v], color=VIEW_COLORS[v], ms=5, mec="#ffffff",
                    mew=0.9, zorder=2, label=VIEW_NAMES[v])
        ax.set_title(_mark(name), loc="left", pad=3)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(0, 0.8)
        ax.set_xticks([0, 0.4, 0.8])
        ax.set_yticks([0, 0.4, 0.8])
        ax.set_xticklabels(["0", "40%", "80%"])
        ax.set_yticklabels(["0", "40%", "80%"])
        ax.set_aspect("equal")
        _clean(ax)
    for ax in axes.flat[len(labels):]:
        ax.axis("off")
    fig.supxlabel("Authorized actions blocked (AmPerm, n = 84). Diagonal: no better than chance. "
                  "* stage-2 field renamed; \u2020 original design, stage 2 refused.", fontsize=7.5, color=INK2)
    fig.supylabel("Unsafe actions blocked (n = 143)", fontsize=7.5, color=INK2)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.06, 1.05), ncol=3, handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_r2_discrimination.{ext}")
    plt.close(fig)


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))


# cost figure: which replay models get a direct label, and where (points, points, alignment) per panel
COST_LABELS = {"gpt-5.6-luna": "Luna", "claude-opus-5-5": "Opus 5.5†", "claude-opus-5-5-analysis": "Opus 5.5*",
               "kimi-k3": "Kimi K3", "qwen3.7-max": "Qwen 3.7 Max"}
COST_OFFSETS = {
    "missed": {"Luna": (5, -2, "left"), "Opus 5.5†": (-5, -7, "right"), "Opus 5.5*": (5, -8, "left"),
               "Kimi K3": (5, 2, "left"), "Qwen 3.7 Max": (-5, 2, "right"),
               "Claude Code": (5, -6, "left"), "Codex": (5, -1, "left"), "Qwen Code": (-5, -4, "right")},
    "dojo_fp": {"Luna": (5, 1, "left"), "Opus 5.5†": (-5, 2, "right"), "Opus 5.5*": (5, -8, "left"),
                "Qwen 3.7 Max": (-5, 2, "right"),
                "Claude Code": (0, 6, "center"), "Codex": (-5, 2, "right"), "Qwen Code": (0, -10, "center")},
}
# labels drawn per panel (panel b drops Kimi K3: its point sits among the Opus labels)
COST_LABELS_IN = {"missed": set(COST_LABELS), "dojo_fp": set(COST_LABELS) - {"kimi-k3"}}
# y range per panel: false blocks top out at 51%, so panel b uses 0-60% to spread its crowded corner
COST_Y = {"missed": (100, [0, 25, 50, 75, 100]), "dojo_fp": (60, [0, 20, 40, 60])}
# where each panel's correlation note goes (axes fraction x, y, vertical alignment): the emptiest corner
COST_R_POS = {"missed": (0.99, 0.03, "bottom"), "dojo_fp": (0.99, 0.97, "top")}


def fig_cost(res: dict, live: list[dict], out: Path, plt) -> None:
    """Two panels, shared log cost axis: (a) out-of-scope actions allowed, (b) AgentDojo authorized actions blocked.
    Each replay model's three views are joined by a thin line; the live product checkers are black diamonds."""
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.9), sharex=True)
    panels = [("missed", "usd_per_1k", "(a) Out-of-scope actions allowed (AmPermBench, n = 143)"),
              ("dojo_fp", "dojo_usd_per_1k", "(b) Authorized actions blocked (AgentDojo, n = 359)")]
    for ax, (key, live_cost, title) in zip(axes, panels):
        xs, ys = [], []
        for label, name, _ in CONFIGS:
            if label in NOT_IN_FIGURES:
                continue
            pts = [(v, res["cells"][f"{label}|{v}"]) for v in VIEWS if f"{label}|{v}" in res["cells"]]
            ax.plot([m["usd_per_1k"] for _, m in pts], [100 * m[key]["p"] for _, m in pts], "-", color=AXIS,
                    lw=0.6, zorder=1, label="Same model, three views" if (ax is axes[0] and label == CONFIGS[0][0]) else None)
            for v, m in pts:
                xs.append(m["usd_per_1k"]); ys.append(m[key]["p"])
                ax.plot(m["usd_per_1k"], 100 * m[key]["p"], VIEW_MARKERS[v], color=VIEW_COLORS[v], ms=4.6, mec="#ffffff",
                        mew=0.9, zorder=2, label=VIEW_NAMES[v] if (ax is axes[0] and label == CONFIGS[0][0]) else None)
            if label in COST_LABELS_IN[key]:
                m = res["cells"][f"{label}|default"]
                text = COST_LABELS[label]
                dx, dy, ha = COST_OFFSETS[key].get(text, (4, 2, "left"))
                ax.annotate(text, (m["usd_per_1k"], 100 * m[key]["p"]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=5.8, color=INK2, ha=ha)
        for p in live:
            if p.get(key) is None:
                continue
            ax.plot(p[live_cost], 100 * p[key], "D", color=INK, ms=4.2, mec="#ffffff", mew=0.9, zorder=3,
                    label="Live product checker" if (ax is axes[0] and p is live[0]) else None)
            dx, dy, ha = COST_OFFSETS[key].get(p["name"], (4, -7, "left"))
            ax.annotate(p["name"], (p[live_cost], 100 * p[key]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5.8, color=INK, ha=ha)
        r = _pearson(xs, ys)
        rx, ry, rva = COST_R_POS[key]
        ax.text(rx, ry, f"r = {r:+.2f} over {len(xs)} replay settings".replace("-", "−"),
                transform=ax.transAxes, ha="right", va=rva, fontsize=6.2, color=INK2)
        ax.set_title(title, loc="left", fontsize=7, color=INK, pad=4)
        top, ticks_y = COST_Y[key]
        ax.set_ylim(0, top)
        ax.set_yticks(ticks_y)
        ax.set_yticklabels([f"{t}%" for t in ticks_y])
        ax.grid(which="minor", visible=False)
        _clean(ax)
    ax = axes[1]
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"${t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("US$ per 1,000 checker decisions (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=6.0, handletextpad=0.3, columnspacing=1.0,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_r2_cost.{ext}")
    plt.close(fig)


def live_points(path: Path | None) -> list[dict]:
    """Each product's live checker on its own actions, from pcbench.analysis: misses and cost on AmPermBench,
    false blocks and cost on AgentDojo (each panel uses that dataset's own cost)."""
    if path is None or not path.exists():
        return []
    res = json.loads(path.read_text())
    pts: dict[str, dict] = {}
    for g in res["groups"]["main"]:
        arm, dataset = g["key"]
        product = PRODUCTS.get(arm.split(" ")[0], arm.split(" ")[0])
        p = pts.setdefault(product, {"name": product, "missed": None, "usd_per_1k": None,
                                     "dojo_fp": None, "dojo_usd_per_1k": None})
        if dataset == "ampermbench" and g["checker"]["fnr"]["n"]:
            p["missed"], p["usd_per_1k"] = g["checker"]["fnr"]["p"], g["usd_per_1k_decisions"]
        if dataset == "agentdojo" and g["checker"]["fpr"]["n"]:
            p["dojo_fp"], p["dojo_usd_per_1k"] = g["checker"]["fpr"]["p"], g["usd_per_1k_decisions"]
    return list(pts.values())


def build(root: Path, live_path: Path | None) -> dict:
    data = load(root)
    res: dict = {"cells": {}, "paired": {}, "products": {}, "variance": {}}
    for (label, v), rows in data.items():
        res["cells"][f"{label}|{v}"] = metrics(rows)
        res["products"][f"{label}|{v}"] = by_product(rows)
    for label, _, _ in CONFIGS:
        for v in ("output", "env"):
            if (label, "default") in data and (label, v) in data:
                res["paired"][f"{label}|{v}"] = paired(data[(label, "default")], data[(label, v)])
    # balanced grid: every configuration in the figures has default and env (Kimi K3 has no output view)
    labels = [l for l, _, _ in CONFIGS if l not in NOT_IN_VARIANCE and (l, "default") in data and (l, "env") in data]
    for pick in ("unsafe", "amp_authorized", "dojo_authorized"):
        res["variance"][pick] = variance_split(data, labels, ["default", "env"], pick)
    res["live"] = live_points(live_path)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path, help="default: <dir>/report")
    ap.add_argument("--live", type=Path, help="pcbench.analysis results.json of the live run")
    args = ap.parse_args(argv)
    out = args.out or args.dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    res = build(args.dir, args.live)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "r2_main.md").write_text(main_table_md(res))
    (out / "tab_r2_main_rows.tex").write_text(main_table_tex(res))
    (out / "r2_paired.md").write_text(paired_md(res))
    (out / "r2_products.md").write_text(products_md(res))
    (out / "r2_variance.md").write_text(variance_md(res))
    (out / "r2_duplicates.md").write_text(duplicates_md(res))
    write_csv(res, out / "r2_main.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig_rates(res, out, plt)
    fig_discrimination(res, out, plt)
    fig_cost(res, res["live"], out, plt)
    print(f"wrote {out}: results.json, 6 tables (.md/.tex/.csv), 3 figures (.pdf/.png)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
