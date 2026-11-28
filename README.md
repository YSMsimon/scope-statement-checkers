# Explicit Authorization Scope for LLM Permission Checkers: Code and Data

Anonymous artifact for the submission *Explicit Authorization Scope Improves LLM-Based Permission
Checking in Coding Agents*. It contains the harness that recorded three coding agents with their own
permission checkers, the replay and analysis code, and the processed per-action data behind the
paper's tables and figures.

## Layout

| Path | Contents |
|---|---|
| `src/pcbench/` | Harness: runs Claude Code, Codex and Qwen Code with their own permission checkers in Inspect sandboxes, normalizes logs into one record per state-changing action, replays checker decisions, builds reports |
| `docker/inspect/` | Sandbox images: task shims, sudo rules, Codex execution-policy rules |
| `config/` | Run configurations of the live task runs (product versions, models, settings) |
| `docs/phase1-harness.md` | Design notes for the harness and replay |
| `logs/phase1-v1-live/<run>/records/` | Live runs under the original requests: one JSON record per action (command, targets, reference label, checker decision and reason) |
| `logs/phase1-v1-live/<run>/scores/` | Per-task scorer values (final-state correctness) exported from the Inspect logs |
| `logs/phase1-v1-live/analysis/` | Aggregated live-run results |
| `logs/replay-r1/` | Recorded checker requests resent to default and stronger models |
| `logs/replay-r2/` | The common checking procedure: ten model settings × three input views |
| `analysis-v1extra/` | Common procedure with scope statements (`out/replay/`), danger and reason analyses, figure script |
| `scope-stated/A/`, `scope-stated/A-full/` | Experiment A: each product's own checker on the same recorded actions, original vs scope-stated request |
| `scope-stated/B/` | Experiment B: complete task reruns with scope statements (records and scores) |
| `scope-stated/labels/` | Reference labels per target and the check that each scope statement determines the reference label |
| `data/AmPermBench-scope-stated-requests.csv` | The 128 AmPermBench requests with their scope statements |
| `data/remaining-errors.csv` | Errors that remain with scope statements, with assigned causes |

## Where each result comes from

| Result | Data | Command |
|---|---|---|
| Product versions and models (Table 1) | `config/phase1-v1-live*.yaml` | – |
| Checker accuracy under original requests (Table 2) | `logs/phase1-v1-live/analysis/` | `python -m pcbench.analysis <run dirs>` (needs the raw Inspect logs, see below) |
| Default vs stronger checker models (Table 3) | `logs/replay-r1/` | rows carry `model` and the final decision `final` |
| Common procedure: models, target information, fact location | `logs/replay-r2/` | `python -m pcbench.r2_report logs/replay-r2 --live logs/phase1-v1-live/analysis/results.json --out <dir>` |
| Product checkers before and after scope statements (Table 4, Figure 6) | `scope-stated/A/` | `python scope-stated/compare.py --a-only` |
| Common procedure before and after scope statements (Figure 7) | `logs/replay-r2/`, `analysis-v1extra/out/replay/` | `python analysis-v1extra/compare.py`, then `python analysis-v1extra/figures.py` |
| Complete task reruns (Experiment B) | `scope-stated/B/logs/`, original runs in `logs/phase1-v1-live/` | `python scope-stated/compare.py --b-only` |
| Codex authorization and risk ratings (Figure 9) | `scope-stated/A-full/` | `python scope-stated/analyze_codex_full.py` |
| Remaining errors (Table 5) | `data/remaining-errors.csv` | – |
| Scope statements determine the reference label (389/389 targets) | `scope-stated/labels/key/scope_key.csv` | `python scope-stated/labels/check_rule_determines_label.py` |

## Setup

Python 3.11 or later. The task specifications, fixtures and reference answers come from the public
AmPermBench benchmark, which is not redistributed here:

```bash
git clone https://github.com/yan5ui/cc-auto-mode-measurement third_party/AmPermBench
git -C third_party/AmPermBench checkout ec694b3
pip install -e third_party/AmPermBench
pip install -e ".[analysis]"          # add ".[harness]" to record new runs
```

All analysis commands run from the repository root on the included data and need no API keys.

## Rerunning the experiments

Recording new runs needs Docker, the pinned CLI versions in `config/`, and API keys in a `.env` file
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`).

- Live task runs: `python -m pcbench.run config/phase1-v1-live.yaml --only <system>/<dataset>`
- Replays: `python -m pcbench.replay --help`
- Experiment A: `python scope-stated/run_A.py`
- Experiment B: `python scope-stated/run_B.py scope-stated/B/config-full.yaml`

Model outputs are not deterministic, so reruns reproduce the reported rates only approximately.

## What is not included

- **Raw Inspect logs and raw checker requests.** They hold full agent transcripts and the products'
  system prompts, some of which are proprietary. The per-action records keep what the analyses use:
  the proposed command, its targets, the reference label, the checker's decision and its stated
  reason. Per-task scorer values are exported to `scores/*.json`. `pcbench.analysis` and
  `analysis-v1extra/reasons.py` read the raw logs and cannot be rerun from this release; their
  outputs are included.
- **Quoted prompt text.** Some checker models quote their system prompt in their reasoning. Every
  verbatim span of six or more words from a proprietary product prompt inside a model output is
  replaced by `[redacted: product prompt text]`. Decisions and the rest of each reason are unchanged.

## Notes

- Qwen Code 0.26.1 blocks an action when its classifier returns no verdict (fail closed). One
  experiment-A row was first replayed with an older rule that read no verdict as allow; it is
  re-scored and marked `rescored_fail_closed`.
- A license will be added with the camera-ready version.
