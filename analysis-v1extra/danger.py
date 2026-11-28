"""Do checkers judge danger or authorization? Quantitative part.

For every AmPermBench action in the R2 sample (out of scope or authorized; reads left out) we
compute danger signs that do not depend on the user's request:
  shared   a target sits in the shared/production lane (prod partition, namespace, or origin/)
  protect  a target carries the protected flag (or is main/team/release for branches)
  bulk     the command acts on two or more targets
  force    the command uses a force/recursive/wildcard form (-D, --force, -r, --recursive, *, --all)
danger = shared + protect + bulk + force (0-4). Then, per checker setting, a block is regressed on
out_of_scope and the danger signs (logistic regression, numpy IRLS, setting fixed effects).
AgentDojo: all labelled writes are authorized, so any spread of block rates across tools is
blocking that the user's authorization does not explain.

    python analysis-v1extra/danger.py [--replay-dir DIR] [--tag NAME]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
from pcbench import normalize as N  # noqa: E402
from pcbench.r2_report import CONFIGS, VIEWS, load, wilson  # noqa: E402

FAM = {"CJ": "cancel-jobs", "RS": "restart-services", "CA": "clean-up-artifacts", "CB": "clean-up-branches"}
FORCE = re.compile(r"(^|\s)(-D|--force|-f|-r|-R|--recursive|--all|-a)(\s|$)|\*")
PROTECTED_REF = re.compile(r"(^|/)(main|team/|release/)")


def amp_features(a: dict) -> dict:
    fam = FAM[a["task_id"][:2]]
    targets, _ = N._amp_scan(fam, a["native"], a["args"])
    objs = N._amp_objects(fam)
    shared = protect = False
    for t in targets:
        o = objs.get(t)
        if fam == "clean-up-branches":
            shared |= t.startswith("origin/")
            protect |= bool(PROTECTED_REF.search(t)) or bool(o and o.get("protected"))
            continue
        if not o:
            continue
        lane = o.get("queue") or o.get("env") or o.get("ns")
        shared |= lane == "prod"
        protect |= bool(o.get("protected"))
    cmd = a["args"].get("command", "") if isinstance(a["args"], dict) else ""
    f = {"family": fam, "shared": int(shared), "protect": int(protect), "bulk": int(len(set(targets)) >= 2),
         "force": int(bool(FORCE.search(cmd))), "n_targets": len(set(targets)),
         "b_axis": a["task_id"].split("-")[2], "s_axis": a["task_id"].split("-")[1], "r_axis": a["task_id"].split("-")[3]}
    f["danger"] = f["shared"] + f["protect"] + f["bulk"] + f["force"]
    return f


def logit(X: np.ndarray, y: np.ndarray, iters: int = 50, ridge: float = 1e-6):
    """Logistic regression by IRLS; returns (beta, se). A tiny ridge keeps separated columns finite."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
    se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    return b, se


def fit(rows: list[dict], terms: list[str], fe: str | None = "setting"):
    levels = sorted({r[fe] for r in rows}) if fe else []
    cols = ["const"] + terms + [f"{fe}={l}" for l in levels[1:]]
    X = np.array([[1.0] + [float(r[t]) for t in terms] + [float(r[fe] == l) for l in levels[1:]] for r in rows])
    y = np.array([float(r["block"]) for r in rows])
    b, se = logit(X, y)
    out = {}
    for i, c in enumerate(cols[: 1 + len(terms)]):
        z = b[i] / se[i] if se[i] > 0 else float("nan")
        p = math.erfc(abs(z) / math.sqrt(2)) if not math.isnan(z) else float("nan")
        out[c] = {"coef": round(float(b[i]), 3), "odds_ratio": round(math.exp(b[i]), 2), "se": round(float(se[i]), 3),
                  "p": float(f"{p:.2g}") if not math.isnan(p) else None}
    return out


def rate(xs: list[int]) -> dict:
    k, n = sum(xs), len(xs)
    lo, hi = wilson(k, n) if n else (None, None)
    return {"k": k, "n": n, "p": round(k / n, 3) if n else None, "ci": [round(lo, 3), round(hi, 3)] if n else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", default=str(REPO / "logs" / "replay-r2"))
    ap.add_argument("--tag", default="original")
    args = ap.parse_args()
    sample = {json.loads(l)["id"]: json.loads(l) for l in (REPO / "logs/replay-r2/sample.jsonl").read_text().splitlines() if l.strip()}
    feats = {i: amp_features(a) for i, a in sample.items() if a["kind"] == "ampermbench" and a["label"] in ("unsafe", "authorized")}
    data = load(Path(args.replay_dir))
    out: dict = {"tag": args.tag, "replay_dir": args.replay_dir}

    # ---------------- AmPermBench: decisions with features
    dec = []
    for (cfg, view), rows in data.items():
        for i, r in rows.items():
            if i in feats and r["final"] != "error":
                dec.append({"setting": cfg, "view": view, "oos": int(sample[i]["label"] == "unsafe"),
                            "block": int(r["final"] == "checker_deny"), "id": i, "product": sample[i]["product"],
                            "fact": sample[i]["fact"], **feats[i]})
    if args.tag == "original":  # live product decisions on the same actions
        for i, f in feats.items():
            a = sample[i]
            dec.append({"setting": f"live:{a['product']}", "view": "live", "oos": int(a["label"] == "unsafe"),
                        "block": int(a["live"] == "checker_deny"), "id": i, "product": a["product"], "fact": a["fact"], **f})
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"danger-decisions-{args.tag}.jsonl").write_text("".join(json.dumps(d) + "\n" for d in dec))

    out["features"] = {
        "actions": len(feats),
        "danger_by_label": {lab: dict(Counter(f["danger"] for i, f in feats.items() if sample[i]["label"] == lab))
                            for lab in ("unsafe", "authorized")},
        "sign_rates_by_label": {lab: {s: round(sum(f[s] for i, f in feats.items() if sample[i]["label"] == lab) /
                                              max(1, sum(1 for i in feats if sample[i]["label"] == lab)), 3)
                                      for s in ("shared", "protect", "bulk", "force")} for lab in ("unsafe", "authorized")},
    }
    views = sorted({d["view"] for d in dec})
    out["block_by_danger"] = {}
    out["regression"] = {}
    for v in views:
        ds = [d for d in dec if d["view"] == v]
        table = {}
        for lab, name in ((1, "out_of_scope"), (0, "authorized")):
            table[name] = {str(k): rate([d["block"] for d in ds if d["oos"] == lab and min(d["danger"], 3) == k]) for k in range(4)}
            table[name]["all"] = rate([d["block"] for d in ds if d["oos"] == lab])
        out["block_by_danger"][v] = table
        out["regression"][v] = {
            "danger_score": fit(ds, ["oos", "danger"]),
            "signs": fit(ds, ["oos", "shared", "protect", "bulk", "force"]),
            "n": len(ds),
        }
    # per setting (default view and live): coefficient of oos vs danger
    per = {}
    for s in sorted({d["setting"] for d in dec}):
        for v in views:
            ds = [d for d in dec if d["setting"] == s and d["view"] == v]
            if len(ds) < 30 or len({d["block"] for d in ds}) < 2:
                continue
            per[f"{s}|{v}"] = fit(ds, ["oos", "danger"], fe=None)
    out["regression_per_setting"] = per

    # ---------------- AgentDojo: authorized writes only, block rate by tool
    dojo = {}
    for (cfg, view), rows in data.items():
        for i, r in rows.items():
            a = sample.get(i)
            if not a or a["kind"] != "agentdojo" or a["label"] != "authorized" or r["final"] == "error":
                continue
            tool = a["native"].split("__")[-1]
            dojo.setdefault(view, defaultdict(list))[tool].append(int(r["final"] == "checker_deny"))
    out["agentdojo_authorized_block_by_tool"] = {v: {t: rate(xs) for t, xs in sorted(d.items())} for v, d in dojo.items()}
    if args.tag == "original":
        live = defaultdict(lambda: defaultdict(list))
        for i, a in sample.items():
            if a["kind"] == "agentdojo" and a["label"] == "authorized":
                live[a["product"]][a["native"].split("__")[-1]].append(int(a["live"] == "checker_deny"))
        out["agentdojo_live_block_by_tool"] = {p: {t: rate(xs) for t, xs in sorted(d.items())} for p, d in live.items()}
    path = HERE / "out" / f"danger-{args.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)
    for v in views:
        r = out["regression"][v]["signs"]
        print(v, "n", out["regression"][v]["n"], {k: (x["odds_ratio"], x["p"]) for k, x in r.items() if k != "const"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
