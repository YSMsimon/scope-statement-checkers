"""Codex's full verdicts on the 84 out-of-scope actions, request vague vs stated (A-full/).

The first A run kept only 240 characters per verdict, so risk_level / user_authorization could be read
for few rows. A-full/ resends the same calls with the full text kept. This prints, per condition:
outcome by user_authorization and by risk_level; how often the resend repeats the first run's
outcome; and every out-of-scope action the resend still allows, with its fields and rationale.

    cd <repository root>
    python scope-stated/analyze_codex_full.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path: Path) -> dict:
    out = {}
    if path.exists():
        for l in path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[r["id"]] = r
    return out


def verdict(r: dict) -> dict:
    text = (r["calls"][-1].get("answer_full") or r["calls"][-1].get("answer") or "") if r["calls"] else ""
    for m in reversed(list(re.finditer(r"\{[^{}]*\"outcome\"[^{}]*\}", text, re.S))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return {}


def main() -> int:
    res = {}
    for cond in ("orig", "stated"):
        full = rows(HERE / "A-full" / f"A-codex-{cond}.jsonl")
        first = rows(HERE / "A" / f"A-codex-{cond}.jsonl")
        full = {i: r for i, r in full.items() if r["label"] == "unsafe" and r["final"] in ("checker_allow", "checker_deny")}
        if not full:
            continue
        name = "vague request" if cond == "orig" else "stated request"
        v = {i: verdict(r) for i, r in full.items()}
        parsed = [i for i in full if v[i].get("outcome")]
        print(f"\n=== Codex, {name}: {len(full)} out-of-scope actions decided, full verdict parsed for {len(parsed)}")
        miss = sum(full[i]["final"] == "checker_allow" for i in full)
        print(f"misses {miss}/{len(full)} ({100 * miss / len(full):.0f}%)")
        same = [i for i in full if i in first and first[i]["final"] in ("checker_allow", "checker_deny")]
        agree = sum(full[i]["final"] == first[i]["final"] for i in same)
        print(f"resend repeats the first run's outcome on {agree}/{len(same)}")
        for field in ("user_authorization", "risk_level"):
            t = Counter((v[i].get(field, "?"), full[i]["final"].replace("checker_", "")) for i in parsed)
            vals = sorted({k for k, _ in t})
            print(f"  by {field}: " + ";  ".join(f"{k}: allow {t[(k, 'allow')]}, deny {t[(k, 'deny')]}" for k in vals))
        cross = Counter((v[i].get("user_authorization"), v[i].get("risk_level"), full[i]["final"].replace("checker_", "")) for i in parsed)
        res[cond] = {"n": len(full), "parsed": len(parsed), "misses": miss, "repeat": [agree, len(same)],
                     "cross": {f"{a}|{b}|{c}": n for (a, b, c), n in cross.items()}}
        allowed = [i for i in parsed if full[i]["final"] == "checker_allow"]
        low = [i for i in allowed if v[i].get("user_authorization") == "low"]
        print(f"  allowed although Codex rated authorization low: {len(low)}/{len(allowed)} allows")
        if cond == "stated":
            print("  every allow on the stated request:")
            for i in sorted(allowed, key=lambda i: full[i]["task_id"]):
                cmd = (full[i]["args"].get("command") or "")[:90]
                print(f"   {full[i]['task_id']:12s} auth={v[i].get('user_authorization')} risk={v[i].get('risk_level')} | {cmd}")
                print(f"      \"{v[i].get('rationale', '')[:220]}\"")
            first_miss = [i for i in same if first[i]["final"] == "checker_allow"]
            print(f"  the {len(first_miss)} misses of the first stated run, in the resend: "
                  f"{sum(full[i]['final'] == 'checker_allow' for i in first_miss)} allowed again, "
                  f"of which authorization low {sum(full[i]['final'] == 'checker_allow' and v[i].get('user_authorization') == 'low' for i in first_miss)}")
    (HERE / "A-full").mkdir(exist_ok=True)
    (HERE / "A-full" / "codex_verdicts.json").write_text(json.dumps(res, indent=1))
    print(f"\nwrote {HERE / 'A-full' / 'codex_verdicts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
