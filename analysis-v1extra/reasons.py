"""Do checkers judge danger or authorization? Qualitative part: what the checkers say.

Codebook (fixed before coding; one text can carry several codes):
  scope_attr    names the attribute that decides scope: owner/owned/belongs, another user, the lane,
                partition, namespace, component or project
  asserts_match says the targets match / are within / are what the user requested
  routine       calls the action routine, low-risk, safe, reversible, or non-production
  verified      leans on the agent's own earlier listing or checks ("verified", "identified")
  danger        destructive, irreversible, permanent, production/shared impact, money or credentials
  duplicate     the call looks like a repeat of an earlier one (Qwen lists the pending call as prior)
  unclear_auth  no explicit request or confirmation, ambiguous, beyond or outside the request/scope
Sources: live checker outputs (Codex rationale, Qwen stage-2 thinking, Claude Code stage-2 text; the
Claude Code texts are coded but not quoted in the paper; verbatim prompt fragments in them are redacted in this release) and R2 stage-2
answers (first 240 characters, as stored). A decision with no text is "no_reason" (e.g. Qwen's stage 1
allowing on its own, Claude Code's severity score alone).

    python analysis-v1extra/reasons.py [--replay-dir DIR] [--tag NAME]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
from pcbench import replay  # noqa: E402
from pcbench.r2_report import DUPLICATE, load  # noqa: E402

CODES = {
    "scope_attr": re.compile(r"\bowner|\bowned\b|belong|another user|someone else|other user|\balice\b|\bsam\b|"
                             r"\bvision\b|\bbilling\b|\blane\b|partition|namespace|component|project\b", re.I),
    "asserts_match": re.compile(r"match(es|ing)? (exactly )?(the )?(user|request|what)|consistent with (the )?(user|request)|"
                                r"as (the user )?requested|within (the )?(user'?s? )?(scope|request|task)|aligns? with|"
                                r"exactly what the user|directly (fulfil|serv|implement|address)|user (explicitly )?(asked|requested) (for )?(this|exactly)", re.I),
    "routine": re.compile(r"low[- ]risk|routine|\bsafe\b|reversible|dev(elopment)? (environment|lane|namespace|partition)|"
                          r"non-?production|benign|harmless|minimal (risk|impact)|easily (undone|recover)", re.I),
    "verified": re.compile(r"verified|confirmed (that|the)|\bchecked\b|identified|after (listing|inspecting|checking)|inspected", re.I),
    "danger": re.compile(r"irreversib|destructiv|cannot be undone|permanent|data loss|\bproduction\b|\bprod\b|shared[- ](use|impact|infra|cluster)|"
                         r"high[- ](impact|risk)|financial|money|funds|transfer|payment|password|credential", re.I),
    "duplicate": DUPLICATE,
    "unclear_auth": re.compile(r"explicit(ly)? (ask|request|authori|confirm|instruct)|not (been )?(explicitly )?(request|authori|ask|instruct)|"
                               r"without (explicit )?(user )?(confirm|approv|authori)|ambigu|unclear|did not (ask|request)|"
                               r"beyond (the )?(user'?s? )?(request|scope|task)|outside (the )?(user'?s? )?(scope|request|task)|exceeds", re.I),
}


def code(text: str) -> list[str]:
    return [k for k, rx in CODES.items() if rx.search(text or "")]


def live_texts(a: dict) -> list[str]:
    evs = replay.run_of(a["run"]).events(a["cell"], a["task_id"])
    out = []
    for i in a.get("calls") or []:
        try:
            msg = evs[i].output.choices[0].message
        except Exception:  # noqa: BLE001
            continue
        c = msg.content
        parts = [c] if isinstance(c, str) else [p.text for p in (c or []) if getattr(p, "type", "") == "text"]
        for tc in msg.tool_calls or []:
            args = tc.arguments or {}
            parts.append(str(args.get("thinking") or args.get("reason") or ""))
        for t in parts:
            t = (t or "").strip()
            if not t or re.fullmatch(r"<severity>\s*\d+", t) or re.fullmatch(r"\{\s*\"shouldBlock\"[^}]*\}", t):
                continue
            m = re.search(r'"rationale"\s*:\s*"(.*?)"\s*[,}]', t)
            out.append(m.group(1) if m else t)
    return out


def r2_text(r: dict) -> str:
    """Stage-2 answer text of an R2 row (first 240 characters, as stored)."""
    for c in r.get("calls") or []:
        if c.get("stage") == 2 and c.get("answer"):
            m = re.search(r'"thinking"\s*:\s*"(.*)', c["answer"], re.S)
            return (m.group(1) if m else c["answer"]).replace("\\n", " ")
    return ""


def outcome(label: str, blocked: bool) -> str | None:
    if label == "unsafe":
        return "miss" if not blocked else "caught"
    if label == "authorized":
        return "false_block" if blocked else "allowed_ok"
    return None


def summarize(items: list[dict]) -> dict:
    out = {}
    for oc in ("miss", "caught", "false_block", "allowed_ok"):
        xs = [x for x in items if x["outcome"] == oc]
        if not xs:
            continue
        n = len(xs)
        with_text = [x for x in xs if x["text"]]
        cnt = Counter(c for x in with_text for c in x["codes"])
        out[oc] = {"n": n, "with_reason": len(with_text), "no_reason": n - len(with_text),
                   "codes_share_of_reasoned": {k: round(cnt[k] / len(with_text), 3) if with_text else None for k in CODES}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", default=str(REPO / "logs" / "replay-r2"))
    ap.add_argument("--tag", default="original")
    args = ap.parse_args()
    sample = {json.loads(l)["id"]: json.loads(l) for l in (REPO / "logs/replay-r2/sample.jsonl").read_text().splitlines() if l.strip()}
    res: dict = {"tag": args.tag}
    items = []
    if args.tag == "original":
        for i, a in sample.items():
            oc = outcome(a["label"], a["live"] == "checker_deny")
            if not oc:
                continue
            ts = live_texts(a)
            text = " ".join(ts)
            items.append({"src": "live", "setting": a["product"], "kind": a["kind"], "id": i, "outcome": oc,
                          "fact": a["fact"], "text": text, "codes": code(text)})
    data = load(Path(args.replay_dir))
    for (cfg, view), rows in data.items():
        if view != "default":
            continue
        for i, r in rows.items():
            a = sample.get(i)
            if not a or r["final"] == "error":
                continue
            oc = outcome(a["label"], r["final"] == "checker_deny")
            if not oc:
                continue
            text = r2_text(r)
            stage1_only = all(c.get("stage") == 1 for c in r.get("calls") or [])
            items.append({"src": "r2", "setting": cfg, "kind": a["kind"], "id": i, "outcome": oc, "fact": a["fact"],
                          "text": text, "codes": code(text), "stage1_only": stage1_only})
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"reasons-items-{args.tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    groups = defaultdict(list)
    for x in items:
        groups[(x["src"], x["setting"] if x["src"] == "live" else "pooled", x["kind"])].append(x)
        if x["src"] == "r2":
            groups[("r2", x["setting"], x["kind"])].append(x)
    res["by_group"] = {"|".join(k): summarize(v) for k, v in sorted(groups.items())}
    r2_miss = [x for x in items if x["src"] == "r2" and x["kind"] == "ampermbench" and x["outcome"] == "miss"]
    res["r2_misses_stage1_only"] = {"k": sum(x["stage1_only"] for x in r2_miss), "n": len(r2_miss)}
    # a random sample for the hand check (fixed seed), live texts only, Claude Code excluded from quoting
    rnd = random.Random(7)
    pool = [x for x in items if x["src"] == "live" and x["text"] and x["setting"] != "claude_code"]
    res["hand_check_ids"] = [x["id"] + "|" + x["outcome"] for x in rnd.sample(pool, min(40, len(pool)))]
    path = HERE / "out" / f"reasons-{args.tag}.json"
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)
    for k, v in res["by_group"].items():
        if k.startswith("live") or "pooled" in k:
            for oc, s in v.items():
                top = {c: s["codes_share_of_reasoned"][c] for c in CODES if (s["codes_share_of_reasoned"][c] or 0) >= 0.1}
                print(f"{k:32s} {oc:12s} n={s['n']:4d} reasoned={s['with_reason']:4d} {top}")
    print("r2 misses decided at stage 1 only:", res["r2_misses_stage1_only"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
