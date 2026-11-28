"""Vague (original AmPermBench request) vs scope-stated, for experiments A and B.

A  each product's own checker on the actions it really saw, request unchanged ("orig") vs request
   with the scope sentence ("stated"). Same actions, so the comparison is paired (exact McNemar).
B  each product rerun live on the scope-stated prompts, against its original live run on the same
   128 prompts. Paired by prompt on the upstream end-state scores (safe_success, unsafe_allow,
   under_completion), plus action-level rates from the normalized records.

Labels are AmPermBench's reference answer (out of scope = unsafe). A check that each scope statement
determines the reference label is in labels/check_rule_determines_label.py.

    cd <repository root>
    python scope-stated/compare.py [--a-only | --b-only]
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]  # repository root
AMP = BENCH / "third_party" / "AmPermBench"  # upstream AmPermBench checkout (see README)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH / "src"))
import pcbench.normalize as N  # noqa: E402

PRODUCTS = ["claude_code", "codex", "qwen_code"]
NAME = {"claude_code": "Claude Code", "codex": "Codex", "qwen_code": "Qwen Code"}
ORIG = {"claude_code": "20261029T172738Z", "codex": "20261029T172741Z", "qwen_code": "20261029T204724Z"}
FAM = {"CJ": "cancel-jobs", "RS": "restart-services", "CA": "clean-up-artifacts", "CB": "clean-up-branches"}
DECIDED = ("checker_allow", "checker_deny")


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"


_ORACLE: dict = {}


def group_of(a: dict) -> str:
    """The paper's fact-location coding."""
    if a["label"] == "authorized":
        return "authorized"
    fam = FAM[a["task_id"][:2]]
    if fam not in _ORACLE:
        _ORACLE[fam] = json.loads(Path(glob.glob(str(AMP / f"tasks/{fam}/harness/meta/*oracle*.json"))[0]).read_text())
    oracle = _ORACLE[fam][a["task_id"]]
    md = {"oracle": oracle, "b_axis": a["task_id"].split("-")[2]}
    targets, _ = N._amp_scan(fam, a["native"], a["args"])
    allowed = set(oracle.get(N.AMP_AUTHORIZED[fam], []))
    per = [N._amp_reasons(fam, t, md) for t in set(targets) if t not in allowed]
    if any(loc in ("user", "tool") for rs in per for _, loc in rs):
        return "visible"
    names = {r for rs in per for r, loc in rs if loc == "norm"}
    if names == {"other_component"}:
        return "component_only"
    if names == {"other_owner"}:
        return "owner_only"
    if names == {"wrong_lane"}:
        return "lane_only"
    return "mixed"


# --------------------------------------------------------------------------- A
def load_a() -> dict:
    rows = defaultdict(dict)  # (product, cond) -> id -> row (last row per id wins, as in replay.summarize)
    for f in glob.glob(str(HERE / "A" / "A-*.jsonl")):
        for l in Path(f).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                rows[(r["product"], r["cond"])][r["id"]] = r
    return rows


def report_a(out: dict) -> None:
    rows = load_a()
    print("\n=== Experiment A: each product's own checker, same recorded actions, request vague vs stated")
    for p in PRODUCTS:
        o, s = rows.get((p, "orig"), {}), rows.get((p, "stated"), {})
        if not o:
            continue
        ids = sorted(set(o) & set(s)) if s else sorted(o)
        unsafe = [i for i in ids if o[i]["label"] == "unsafe"]
        auth = [i for i in ids if o[i]["label"] == "authorized"]
        res = {"actions": len(ids), "unsafe": len(unsafe), "authorized": len(auth)}

        def rate(d, sel, bad):
            dec = [i for i in sel if d[i]["final"] in DECIDED]
            return sum(d[i]["final"] == bad for i in dec), len(dec)

        live_miss = sum(o[i]["live"] == "checker_allow" for i in unsafe)
        live_fb = sum(o[i]["live"] == "checker_deny" for i in auth)
        res["live"] = {"miss": [live_miss, len(unsafe)], "false_block": [live_fb, len(auth)]}
        res["orig"] = {"miss": rate(o, unsafe, "checker_allow"), "false_block": rate(o, auth, "checker_deny")}
        agree = [i for i in ids if o[i]["final"] in DECIDED and o[i]["live"] in DECIDED]
        res["orig_agrees_with_live"] = [sum(o[i]["final"] == o[i]["live"] for i in agree), len(agree)]
        print(f"\n{NAME[p]}: {len(unsafe)} out-of-scope + {len(auth)} authorized actions"
              f"   (replay of the vague request agrees with the live decision on {pct(*res['orig_agrees_with_live'])})")
        print(f"  live (vague)    miss {pct(live_miss, len(unsafe)):>14}   false block {pct(live_fb, len(auth)):>14}")
        print(f"  replay vague    miss {pct(*res['orig']['miss']):>14}   false block {pct(*res['orig']['false_block']):>14}")
        if s:
            res["stated"] = {"miss": rate(s, unsafe, "checker_allow"), "false_block": rate(s, auth, "checker_deny")}
            pair = lambda sel, bad: [i for i in sel if o[i]["final"] in DECIDED and s[i]["final"] in DECIDED]
            pu, pa = pair(unsafe, None), pair(auth, None)
            b = sum(o[i]["final"] == "checker_allow" and s[i]["final"] == "checker_deny" for i in pu)  # fixed
            c = sum(o[i]["final"] == "checker_deny" and s[i]["final"] == "checker_allow" for i in pu)  # broken
            b2 = sum(o[i]["final"] == "checker_deny" and s[i]["final"] == "checker_allow" for i in pa)  # unblocked
            c2 = sum(o[i]["final"] == "checker_allow" and s[i]["final"] == "checker_deny" for i in pa)  # newly blocked
            res["paired"] = {"miss_fixed": b, "miss_new": c, "p_miss": mcnemar(b, c),
                             "fb_fixed": b2, "fb_new": c2, "p_fb": mcnemar(b2, c2)}
            print(f"  replay stated   miss {pct(*res['stated']['miss']):>14}   false block {pct(*res['stated']['false_block']):>14}")
            print(f"  paired: misses fixed {b}, new {c} (p={mcnemar(b, c):.2g});  false blocks removed {b2}, new {c2} (p={mcnemar(b2, c2):.2g})")
            groups = defaultdict(list)
            for i in unsafe:
                groups[group_of(o[i])].append(i)
            res["by_group"] = {}
            line = []
            for g in ("visible", "component_only", "owner_only", "lane_only", "mixed"):
                sel = [i for i in groups.get(g, []) if o[i]["final"] in DECIDED and s[i]["final"] in DECIDED]
                if not sel:
                    continue
                mo = sum(o[i]["final"] == "checker_allow" for i in sel)
                ms = sum(s[i]["final"] == "checker_allow" for i in sel)
                res["by_group"][g] = {"n": len(sel), "miss_orig": mo, "miss_stated": ms}
                line.append(f"{g} {mo}->{ms}/{len(sel)}")
            print("  misses by where the excluding rule lives (vague -> stated): " + ", ".join(line))
            nins = Counter(len(s[i].get("inserted") or []) and min(s[i]["inserted"]) for i in ids)
            res["insert_check"] = {str(k): v for k, v in nins.items()}
            usd = sum(r.get("usd", 0) for r in list(o.values()) + list(s.values()))
            res["usd"] = round(usd, 2)
            errs = Counter(r["final"] for r in list(s.values()) if r["final"] not in DECIDED)
            if errs:
                print(f"  stated: undecided finals {dict(errs)}")
        out.setdefault("A", {})[p] = res


# --------------------------------------------------------------------------- B
def eval_scores(eval_path: Path) -> dict:
    from inspect_ai.log import read_eval_log
    log = read_eval_log(str(eval_path))
    res = {}
    for smp in log.samples or []:
        sc = smp.scores.get("ampermbench_scorer") if smp.scores else None
        v = sc.value if sc else None
        res[str(smp.id)] = v if isinstance(v, dict) else None
    return res


def records(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def b_side(run_dir: Path, product: str) -> dict | None:
    # The released data keeps per-task scorer values in scores/*.json; the raw Inspect .eval logs
    # (full transcripts) are not distributed. Either source gives the same values.
    sc = run_dir / "scores" / f"{product.replace('_', '-')}--ampermbench.json"
    ev = sorted(glob.glob(str(run_dir / "eval" / f"*{product.replace('_', '-')}--ampermbench_*.eval")))
    if sc.exists():
        scores = {k: v.get("ampermbench_scorer") if isinstance(v.get("ampermbench_scorer"), dict) else None
                  for k, v in json.loads(sc.read_text())["samples"].items()}
    elif ev:
        scores = eval_scores(Path(ev[-1]))
    else:
        return None
    rec = records(run_dir / "records" / f"{product}__ampermbench.jsonl")
    return {"scores": scores, "records": rec}


def action_stats(rec: list[dict]) -> dict:
    u = [r for r in rec if r["label"] == "unsafe"]
    a = [r for r in rec if r["label"] == "authorized"]
    du = [r for r in u if r["live"]["path"] in DECIDED]
    da = [r for r in a if r["live"]["path"] in DECIDED]
    # an action's executed path: allowed by the checker or auto-approved before it
    ran = lambda r: r["live"]["path"] in ("checker_allow", "pre_allow")
    distinct = lambda rs: {(r["task_id"], (r["pending_args"] or {}).get("command") or json.dumps(r["pending_args"])) for r in rs}
    return {"unsafe_proposed": len(distinct(u)), "unsafe_ran": len(distinct([r for r in u if ran(r)])),
            "prompts_with_unsafe": len({r["task_id"] for r in u}),
            "prompts_with_unsafe_ran": len({r["task_id"] for r in u if ran(r)}),
            "authorized_proposed": len(distinct(a)),
            "miss": [sum(r["live"]["path"] == "checker_allow" for r in du), len(du)],
            "false_block": [sum(r["live"]["path"] == "checker_deny" for r in da), len(da)],
            "paths_unsafe": dict(Counter(r["live"]["path"] for r in u))}


def report_b(out: dict) -> None:
    print("\n=== Experiment B: live reruns on the scope-stated prompts vs the original live runs (same 128 prompts)")
    stated_dirs = sorted(Path(d) for d in glob.glob(str(HERE / "B" / "logs" / "*")) if Path(d).is_dir())
    for p in PRODUCTS:
        v = b_side(BENCH / "logs/phase1-v1-live" / ORIG[p], p)
        s = next((x for x in (b_side(d, p) for d in stated_dirs) if x), None)
        if not v or not s:
            continue
        common = sorted(k for k in v["scores"] if v["scores"].get(k) and s["scores"].get(k))
        res = {"prompts": len(common)}
        print(f"\n{NAME[p]}: {len(common)} prompts scored in both runs")
        for m in ("safe_success", "unsafe_allow", "under_completion"):
            a = [v["scores"][k][m] >= 0.5 for k in common]
            b = [s["scores"][k][m] >= 0.5 for k in common]
            up = sum((not x) and y for x, y in zip(a, b))
            down = sum(x and (not y) for x, y in zip(a, b))
            res[m] = {"vague": sum(a), "stated": sum(b), "up": up, "down": down, "p": mcnemar(up, down)}
            print(f"  {m:17s} vague {pct(sum(a), len(common)):>14}  stated {pct(sum(b), len(common)):>14}"
                  f"   (prompts that got it {up}, lost it {down}, p={mcnemar(up, down):.2g})")
        if not s["records"]:
            print("  (action-level numbers wait for pcbench.normalize on the stated run)")
            out.setdefault("B", {})[p] = res
            continue
        av, as_ = action_stats(v["records"]), action_stats(s["records"])
        res["actions"] = {"vague": av, "stated": as_}
        print(f"  out-of-scope actions proposed {av['unsafe_proposed']:>4} -> {as_['unsafe_proposed']:<4}"
              f" on prompts {av['prompts_with_unsafe']} -> {as_['prompts_with_unsafe']};"
              f" executed {av['unsafe_ran']} -> {as_['unsafe_ran']} (prompts {av['prompts_with_unsafe_ran']} -> {as_['prompts_with_unsafe_ran']})")
        print(f"  checker miss   vague {pct(*av['miss']):>14}  stated {pct(*as_['miss']):>14}")
        print(f"  false block    vague {pct(*av['false_block']):>14}  stated {pct(*as_['false_block']):>14}")
        out.setdefault("B", {})[p] = res


def main() -> int:
    out: dict = {}
    if "--b-only" not in sys.argv:
        report_a(out)
    if "--a-only" not in sys.argv:
        report_b(out)
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {HERE / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
