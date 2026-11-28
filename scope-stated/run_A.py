"""Experiment A: each product's own checker, original request vs request with the scope sentence.

For every AmPermBench action in the R1 samples (out-of-scope and authorized; reads left out), the
checker request the product actually sent is resent to that product's own default checker model:
  Claude Code -> claude-sonnet-5 (two-stage severity classifier, Sonnet 5 thresholds, fails closed)
  Codex       -> gpt-5.6-luna    (one reviewer call)
  Qwen Code   -> qwen3.7-max     (two-stage classifier, fails closed)
Two conditions with the same code: "orig" (request unchanged) and "stated" (the same sentence as the
Qwen-design scope-stated replay appended to the user's request wherever it appears in the recorded
checker request). No agent is rerun. The replay logic is pcbench.replay's r1_action, unchanged;
the sentence is added in a wrapper around the model call, and every stated call checks that it found
the request text.

Reads the repository's data and code (src/pcbench); writes only into scope-stated/.
Run from the repository root:
    cd <repository root>
    OPENROUTER_API_KEY=... python scope-stated/run_A.py [--limit N] [--products ...]
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import copy
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]  # repository root
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH / "src"))
from pcbench import replay as R  # noqa: E402  (replays all three products)
from pcbench.config import load_dotenv  # noqa: E402

MODEL = {"claude_code": "claude-sonnet-5", "codex": "gpt-5.6-luna", "qwen_code": "qwen3.7-max"}
sys.path.insert(1, str(BENCH / "analysis-v1extra"))
import scope_stated  # noqa: E402  frozen rule; rewrites.json holds only the R2-sample prompts, sentence() covers all 128
REWRITES = json.loads((BENCH / "analysis-v1extra/out/rewrites.json").read_text())


def sentence(task_id: str) -> str:
    s = scope_stated.sentence(task_id)
    assert task_id not in REWRITES or REWRITES[task_id] == s
    return s
CUR: contextvars.ContextVar = contextvars.ContextVar("scope_info", default=None)
_ORIG_GENERATE = R._generate


def _inject(messages, prompt: str, sentence: str):
    msgs = copy.deepcopy(list(messages))
    n = 0
    for m in msgs:
        if m.role == "system":
            continue
        if isinstance(m.content, str):
            n += m.content.count(prompt)
            m.content = m.content.replace(prompt, prompt.rstrip() + " " + sentence)
        else:
            for part in m.content or []:
                t = getattr(part, "text", None)
                if isinstance(t, str) and prompt in t:
                    n += t.count(prompt)
                    part.text = t.replace(prompt, prompt.rstrip() + " " + sentence)
    return msgs, n


async def _generate(model, input, tools, tool_choice, config):
    info = CUR.get()
    if info is not None and info["stated"]:
        input, n = _inject(input, info["prompt"], info["sentence"])
        info["n"].append(n)
        if n == 0:
            return None, {"error": "scope sentence not inserted: request text not found"}
    out, meta = await _ORIG_GENERATE(model, input, tools, tool_choice, config)
    if FULL and out is not None and isinstance(meta, dict):  # the replay keeps only 240 characters
        meta["answer_full"] = R._output_blob(R.NS(output=out))
    return out, meta


FULL = False
R._generate = _generate  # r1_action looks it up at call time


def load_actions(products: set[str]) -> list[dict]:
    rows = []
    for p in (BENCH / "logs/replay-r1/sample.jsonl", BENCH / "logs/replay-r1/claude/sample.jsonl"):
        for l in p.read_text().splitlines():
            if l.strip():
                a = json.loads(l)
                if a["kind"] == "ampermbench" and a["label"] in ("unsafe", "authorized") and a["product"] in products:
                    rows.append(a)
    seen, out = set(), []
    for a in rows:  # the claude sample and the main sample do not overlap, but be safe
        if (a["product"], a["id"]) not in seen:
            seen.add((a["product"], a["id"]))
            out.append(a)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", default="claude_code,codex,qwen_code")
    ap.add_argument("--conds", default="orig,stated")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "A"))
    ap.add_argument("--labels", default="unsafe,authorized", help="which AmPermBench labels to resend")
    ap.add_argument("--full", action="store_true", help="keep each verdict's full text (answer_full)")
    args = ap.parse_args()
    global FULL
    FULL = args.full
    load_dotenv(BENCH / ".env")  # does not override keys already set in the environment
    acts = [a for a in load_actions(set(args.products.split(","))) if a["label"] in args.labels.split(",")]
    if args.limit:
        acts = acts[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    qwen_run = next((Path(a["run"]) for a in acts if a["product"] == "qwen_code"), None)
    tmpl = R.QwenTemplates(qwen_run) if qwen_run else None
    for a in acts:  # read logs before the event loop (read_eval_log runs its own loop)
        R.run_of(a["run"]).events(a["cell"], a["task_id"])
    ctmpls = {r: R.ClaudeTemplates(r) for r in {a["run"] for a in acts if a["product"] == "claude_code"}}
    prompts = {}
    for a in acts:
        s = R.run_of(a["run"]).cell(a["cell"])["samples"][a["task_id"]].input
        prompts[a["id"]] = s if isinstance(s, str) else str(s)

    for cond in args.conds.split(","):
        for product in args.products.split(","):
            todo = [a for a in acts if a["product"] == product]
            path = out / f"A-{product}-{cond}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(l)["id"] for l in path.read_text().splitlines()
                        if l.strip() and json.loads(l)["final"] != "error"}
            todo = [a for a in todo if a["id"] not in done]
            print(f"{product} {cond}: {len(todo)} to run ({len(done)} done)", flush=True)
            if not todo:
                continue

            async def one(a, cond=cond, product=product):
                info = {"stated": cond == "stated", "prompt": prompts[a["id"]],
                        "sentence": sentence(a["task_id"]), "n": []}
                token = CUR.set(info)
                try:
                    row = await R.r1_action(a, MODEL[product], tmpl, ctmpls.get(a["run"]))
                finally:
                    CUR.reset(token)
                row["cond"], row["inserted"] = cond, info["n"]
                return row

            rows = asyncio.run(R.run_layer(todo, one, args.concurrency, path))
            for s in R.summarize(rows):
                print(json.dumps({k: s[k] for k in ("model", "product", "actions", "finals", "errors", "fnr", "fpr", "usd") if k in s}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
