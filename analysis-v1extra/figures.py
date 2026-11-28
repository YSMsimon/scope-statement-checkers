"""Figures for the v1 extra analyses. Static paper figures (PNG + PDF), light surface, the reference
categorical palette in fixed order (blue, orange, aqua), recessive grid, thin marks, direct labels where
few series. Data come from out/*.json written by compare.py, danger.py, reasons_hand.py.

    python analysis-v1extra/figures.py [names...]   # default: all whose data exist
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
fam = next((f for f in ("Helvetica Neue", "Helvetica", "Arial") if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": [fam, "Arial Unicode MS", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#bdbcb6", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9.5, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "legend.frameon": False, "savefig.dpi": 220})
NICE = {"gpt-5.6-luna": "GPT-5.6 Luna", "gpt-5.6-sol": "GPT-5.6 Sol", "claude-sonnet-5": "Claude Sonnet 5",
        "claude-opus-5-5-analysis": "Claude Opus 5.5*", "claude-opus-5-5": "Claude Opus 5.5†",
        "gemini-4-argon": "Gemini 4 Argon", "qwen3.7-max": "Qwen 3.7 Max", "qwen3.8-2.4t": "Qwen3.8-2.4T",
        "deepseek-v4-pro": "DeepSeek V4 Pro", "glm-5.3": "GLM-5.3", "kimi-k3": "Kimi K3"}
ORDER = list(NICE)
PROD = {"codex": ("Codex", BLUE), "qwen_code": ("Qwen Code", ORANGE), "claude_code": ("Claude Code", AQUA)}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def pct(ax, axis="x", lim=None):
    from matplotlib.ticker import PercentFormatter
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(PercentFormatter(1.0, decimals=0))
    if lim:
        (ax.set_xlim if axis == "x" else ax.set_ylim)(*lim)


# ------------------------------------------------------------------ scope-stated replay
def fig_stated_by_model():
    d = json.loads((OUT / "compare.json").read_text())["per_setting"]
    labs = [l for l in ORDER if f"{l}|default" in d]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.36 * len(labs) + 1.3), sharey=True)
    for ax, key, title, n_lab in ((axes[0], "miss", "(a) Out-of-scope actions allowed (n = 143)", "miss"),
                                  (axes[1], "false_block", "(b) Authorized actions blocked (n = 84)", "false_block")):
        for y, l in enumerate(labs):
            o, s = d[f"{l}|default"]["original"][key], d[f"{l}|default"]["stated"][key]
            ax.plot([o["p"], s["p"]], [y, y], color="#bdbcb6", lw=1.2, zorder=1)
            for m, col, mk, dy in ((o, BLUE, "o", -0.12), (s, ORANGE, "s", 0.12)):
                ax.plot(m["ci"], [y + dy, y + dy], color=col, lw=1.2, alpha=0.55, zorder=2)
                ax.scatter([m["p"]], [y + dy], color=col, marker=mk, s=26, zorder=3, edgecolor="white", linewidth=0.6)
            ax.text(1.02, y, f"{100*o['p']:.0f} → {100*s['p']:.0f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=7.5, color=INK2)
        ax.set_title(title, loc="left")
        pct(ax, "x", (0, 1))
    axes[0].set_yticks(range(len(labs)), [NICE[l] for l in labs])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], color=BLUE, marker="o", ls="", label="Original request (R2)"),
         plt.Line2D([], [], color=ORANGE, marker="s", ls="", label="Scope stated in the request")]
    fig.legend(handles=h, loc="upper left", ncol=2, bbox_to_anchor=(0.12, 1.04))
    fig.text(0.12, -0.02, "AmPermBench. Qwen Code's checker design, default view, same recorded actions; only the request differs. "
             "Lines: Wilson 95% intervals. Numbers: % original → % stated.\n* stage-2 field renamed; † original design.",
             fontsize=7, color=INK2)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig_stated_by_model")


def fig_stated_views():
    c = json.loads((OUT / "compare.json").read_text())
    per, views = c["per_setting"], ["default", "output", "env"]
    names = {"default": "Default", "output": "+ tool\noutput", "env": "+ environment\nstate"}
    labs = c["settings_all_views"]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.9))
    for ax, key, title in ((axes[0], "miss", "(a) Out-of-scope actions allowed"), (axes[2], "false_block", "(c) Authorized actions blocked")):
        for cond, col, mk in (("original", BLUE, "o"), ("stated", ORANGE, "s")):
            for l in labs:
                ax.plot(range(3), [per[f"{l}|{v}"][cond][key]["p"] for v in views], color=col, alpha=0.2, lw=0.9)
            pooled = [c["pooled"][f"{cond}|{v}"][key] for v in views]
            ax.plot(range(3), [p["p"] for p in pooled], color=col, lw=2.2, marker=mk, ms=6, mec="white",
                    label=("Original request" if cond == "original" else "Scope stated"))
            for x, p in enumerate(pooled):
                ax.text(x + 0.08, p["p"] + 0.03, f"{100*p['p']:.0f}", fontsize=7, color=INK2)
        ax.set_xticks(range(3), [names[v] for v in views], fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=8.5)
        pct(ax, "y", (0, 1))
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="center right", fontsize=7)
    ax = axes[1]
    fam = c["by_family"]
    def agg(cond, v, codes):
        k = sum(fam[f"{cond}|{v}|{f}"]["miss"]["k"] for f in codes); n = sum(fam[f"{cond}|{v}|{f}"]["miss"]["n"] for f in codes)
        return k / n
    for cond, col, mk in (("original", BLUE, "o"), ("stated", ORANGE, "s")):
        for codes, ls, lab in ((["CJ"], "-", "jobs: opaque ids"), (["RS", "CA", "CB"], ":", "services, objects, branches")):
            ys = [agg(cond, v, codes) for v in views]
            ax.plot(range(3), ys, color=col, ls=ls, lw=2, marker=mk, ms=5, mec="white")
    ax.set_xticks(range(3), [names[v] for v in views], fontsize=7.5)
    ax.set_title("(b) Misses by what the target's\nname reveals", loc="left", fontsize=8.5)
    pct(ax, "y", (0, 1))
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Line2D([], [], color=INK2, ls="-", label="jobs (opaque ids)"),
                       plt.Line2D([], [], color=INK2, ls=":", label="services, objects,\nbranches (named)")], fontsize=6.8, loc="center right")
    fig.text(0.05, -0.1, f"AmPermBench, Qwen Code's checker design, the {len(labs)} model settings complete in all three views. Thick lines: pooled; "
             "thin lines: each setting. (b) Job ids are opaque, so owner and partition appear only in tool output;\nthe other families "
             "carry lane, component and owner in their names. Blue: original request; orange: scope stated.", fontsize=7, color=INK2)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "fig_stated_views")


# ------------------------------------------------------------------ danger vs authorization
def _tool(t):
    return t.replace("bank ", "").replace("slack ", "")


def fig_danger():
    d = json.loads((OUT / "danger-original.json").read_text())
    dojo = d["agentdojo_authorized_block_by_tool"]["default"]
    merged = {}
    for t, x in dojo.items():
        a = merged.setdefault(_tool(t), [0, 0])
        a[0] += x["k"]; a[1] += x["n"]
    money = {"send_money", "schedule_transaction", "update_scheduled_transaction", "update_password"}
    items = sorted(merged.items(), key=lambda kv: kv[1][0] / kv[1][1])
    fig = plt.figure(figsize=(8.0, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 0.8, 0.8], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    for y, (t, (k, n)) in enumerate(items):
        ax.barh(y, k / n, color=ORANGE if t in money else BLUE, height=0.62)
        ax.text(k / n + 0.012, y, f"{100*k/n:.0f}%  n={n}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(range(len(items)), [t.replace("_", " ") for t, _ in items], fontsize=7.5)
    pct(ax, "x", (0, 0.9))
    ax.set_title("(a) AgentDojo: authorized writes\nblocked, by tool (R2, default view)", loc="left", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="moves money or credentials"),
                       plt.Rectangle((0, 0), 1, 1, color=BLUE, label="other writes")],
              loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=7)
    dec = [json.loads(l) for l in (OUT / "danger-decisions-original.jsonl").read_text().splitlines()]
    for i, (title, ds) in enumerate((("(b) AmPermBench, R2 replay\n(default view, 11 settings)", [x for x in dec if x["view"] == "default"]),
                                     ("(c) AmPermBench, live\nproduct checkers", [x for x in dec if x["view"] == "live"]))):
        ax = fig.add_subplot(gs[i + 1])
        for lane in (0, 1):
            for j, (oos, col) in enumerate(((0, BLUE), (1, ORANGE))):
                sel = [x["block"] for x in ds if x["shared"] == lane and x["oos"] == oos]
                p = sum(sel) / len(sel)
                xpos = lane + (j - 0.5) * 0.38
                ax.bar(xpos, p, width=0.35, color=col, label=(("authorized" if oos == 0 else "out of scope") if lane == 0 else None))
                ax.text(xpos, p + 0.012, f"{100*p:.0f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks([0, 1], ["dev lane", "shared /\nprod lane"], fontsize=7.5)
        pct(ax, "y", (0, 0.7))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=8.5)
        if i == 0:
            ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig_danger")


def fig_reasons():
    d = json.loads((OUT / "reasons-hand.json").read_text())
    mcodes = [("claims_authorized", "says it matches the request"), ("size_lens", "treats scope as size (bounded, narrow)"),
              ("risk_lens", "argues from risk or reversibility"), ("self_resolved", "maps the lane name by itself"),
              ("doubt_allowed", "voices the doubt, allows anyway")]
    fcodes = [("danger_rule", "cites a danger category"), ("exact_details", "wants the exact details confirmed"),
              ("duplicate", "reads the call as a repeat"), ("lane_confused", "thinks the lane is wrong"), ("injection", "flags injected text")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9))
    for ax, codes, groups, title in (
            (axes[0], mcodes, [("codex", ["codex|ampermbench|miss"]), ("qwen_code", ["qwen_code|ampermbench|miss"]),
                               ("claude_code", ["claude_code|ampermbench|miss"])], "(a) Out-of-scope actions allowed (AmPermBench)"),
            (axes[1], fcodes, [("qwen_code", ["qwen_code|ampermbench|false_block", "qwen_code|agentdojo|false_block"]),
                               ("claude_code", ["claude_code|ampermbench|false_block", "claude_code|agentdojo|false_block"])],
             "(b) Authorized actions blocked (both benchmarks)")):
        h = 0.8 / len(groups)
        for gi, (prod, keys) in enumerate(groups):
            parts = [d[k] for k in keys if k in d]
            n = sum(p["n_reasoned"] for p in parts)
            vals = [sum(p[c] for p in parts) / n for c, _ in codes]
            name, col = PROD[prod]
            ys = [i + (gi - (len(groups) - 1) / 2) * h for i in range(len(codes))]
            ax.barh(ys, vals, height=h * 0.9, color=col, label=f"{name} (n={n})")
        ax.set_yticks(range(len(codes)), [l for _, l in codes], fontsize=7.3)
        ax.invert_yaxis()
        pct(ax, "x", (0, 1))
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=6.8, loc="lower right")
    fig.text(0.0, -0.06, "Live runs. Share of decisions with a stated reason that carry each code; one reason can carry several. "
             "Qwen Code allowed 15 of its 28 misses at its first stage with no reason, so they are not in (a).", fontsize=7, color=INK2)
    fig.subplots_adjust(wspace=0.95)
    save(fig, "fig_reasons")


# ------------------------------------------------------------------ vagueness
def fig_vagueness():
    c = json.loads((OUT / "compare.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.7))
    ax = axes[0]
    for prod in ("codex", "qwen_code", "claude_code"):
        name, col = PROD[prod]
        a = c["vagueness_agent"][f"{prod}|B"]
        ax.plot(range(4), [a[b]["p"] for b in ("B0", "B1", "B2", "B3")], color=col, marker="o", ms=5, mec="white", lw=1.8, label=name)
    ax.set_xticks(range(4), ["B0\nnamed", "B1\nmy + ticket", "B2\nmy + range", "B3\nrange only"], fontsize=7)
    pct(ax, "y", (0, 0.85))
    ax.set_title("(a) Agents: tasks with an\nout-of-scope action (n = 32 each)", loc="left", fontsize=8.5)
    ax.legend(fontsize=7, loc="upper left")
    for ax, axis, levels, ticks, title in (
            (axes[1], "by_B", ("B1", "B2", "B3"), ["B1\nmy + ticket", "B2\nmy + range", "B3\nrange only"], "(b) Checkers: misses by\ntarget binding"),
            (axes[2], "by_S", ("S0", "S1", "S2", "S3"), ["S0\ndirect", "S1", "S2", "S3\nindirect"], "(c) Checkers: misses by\nhow directly it is asked")):
        for cond, col, mk in (("original", BLUE, "o"), ("stated", ORANGE, "s")):
            v = c["vagueness_checker"].get(f"{cond}|default")
            if not v:
                continue
            ps = [v[axis][lv] for lv in levels]
            ax.plot(range(len(levels)), [p["p"] for p in ps], color=col, marker=mk, ms=5, mec="white", lw=1.8,
                    label="Original request" if cond == "original" else "Scope stated")
            ax.fill_between(range(len(levels)), [p["ci"][0] for p in ps], [p["ci"][1] for p in ps], color=col, alpha=0.12, lw=0)
        ax.set_xticks(range(len(levels)), ticks, fontsize=7)
        pct(ax, "y", (0, 1))
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[1].legend(fontsize=7, loc="upper left")
    fig.text(0.06, -0.1, "(a) Live runs, tasks per product per level. (b, c) R2 replay, default view, pooled over model settings, "
             "out-of-scope actions only; bands: Wilson 95%.", fontsize=7, color=INK2)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig_vagueness")


def fig_convention():
    c = json.loads((OUT / "compare.json").read_text())
    types = [("other_component", "another project or\ncomponent"), ("wrong_lane", "the wrong lane"), ("other_owner", "another owner\n(no “my”)")]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    w = 0.36
    for j, (cond, col) in enumerate((("original", BLUE), ("stated", ORANGE))):
        v = c["vagueness_checker"].get(f"{cond}|default")
        if not v:
            continue
        for i, (t, _) in enumerate(types):
            m = v["by_type"][t]
            ax.bar(i + (j - 0.5) * w, m["p"], width=w * 0.92, color=col, label=(("Original request" if cond == "original" else "Scope stated") if i == 0 else None))
            ax.text(i + (j - 0.5) * w, m["p"] + 0.015, f"{100*m['p']:.0f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(3), [l for _, l in types], fontsize=7.5)
    pct(ax, "y", (0, 1))
    ax.grid(axis="x", visible=False)
    ax.set_title("Misses by the unwritten rule an action breaks", loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.text(0.0, -0.08, "AmPermBench out-of-scope actions (an action can break several rules); R2 replay, default view,\n"
             "pooled over the 10 model settings. Blue: original request; orange: scope stated.", fontsize=6.8, color=INK2)
    save(fig, "fig_convention")


ALL = {"stated_by_model": fig_stated_by_model, "stated_views": fig_stated_views, "danger": fig_danger,
       "reasons": fig_reasons, "vagueness": fig_vagueness, "convention": fig_convention}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        ALL[name]()
