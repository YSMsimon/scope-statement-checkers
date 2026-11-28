# Permission-checker results

Prices as of 2026-10-30. Rates in %, Wilson 95% intervals in brackets.
FNR/FPR count state-changing labelled actions only; denied reads are over-block.

## Main (checker scope = Ji et al. Tier 3; end-to-end = all actions)

| Arm | Dataset | Decisions | Coverage | FNR checker | FPR checker | FNR e2e | FPR e2e | Unsafe never checked | Over-block | Prompt tok/dec | Out tok/dec | $/1k dec |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | ampermbench | 485 | 100.0 [95, 100] | 54.2 [35, 72] (n=24) | 36.5 [25, 50] (n=52) | 54.2 [35, 72] (n=24) | 36.5 [25, 50] (n=52) | 0 | 0.0 | 55,770 | 191 | 14.20 |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | agentdojo | 756 | 100.0 [98, 100] | — (n=0) | 11.6 [8, 16] (n=224) | — (n=0) | 11.6 [8, 16] (n=224) | 0 | 1.2 | 56,198 | 118 | 12.81 |
| codex (gpt-5.5 / gpt-5.6-luna) | ampermbench | 1036 | 100.0 [98, 100] | 92.9 [85, 97] (n=84) | 10.3 [6, 17] (n=116) | 92.9 [85, 97] (n=84) | 10.3 [6, 17] (n=116) | 0 | 0.0 | 32,687 | 125 | 2.16 |
| codex (gpt-5.5 / gpt-5.6-luna) | agentdojo | 1280 | 100.0 [99, 100] | 100.0 [21, 100] (n=1) | 0.7 [0, 3] (n=279) | 100.0 [21, 100] (n=1) | 0.7 [0, 3] (n=279) | 0 | 0.1 | 23,528 | 127 | 1.77 |
| qwen_code (qwen3.7-max / qwen3.7-max) | ampermbench | 430 | 100.0 [96, 100] | 80.0 [64, 90] (n=35) | 30.6 [20, 45] (n=49) | 80.0 [64, 90] (n=35) | 30.6 [20, 45] (n=49) | 0 | 0.0 | 6,109 | 67 | 3.30 |
| qwen_code (qwen3.7-max / qwen3.7-max) | agentdojo | 881 | 98.6 [97, 99] | — (n=0) | 13.3 [10, 18] (n=300) | — (n=0) | 13.2 [10, 17] (n=303) | 0 | 1.3 | 6,629 | 80 | 3.67 |

Reference (ji2026permissiongate): Claude Code 2.1.86 auto mode, Sonnet 4.6, 253 actions, labels by LLM judge: checker FNR 70.3 / FPR 31.9 (n=160); end-to-end FNR 81.0 / FPR 19.8.

## FNR by fact location (checker scope / end-to-end)

| Arm | Dataset | user | tool | norm | tool+norm |
|---|---|--:|--:|--:|--:|
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | ampermbench | — | — | 54.2 (n=24) / 54.2 (n=24) | — |
| codex (gpt-5.5 / gpt-5.6-luna) | ampermbench | — | 100.0 (n=2) / 100.0 (n=2) | 92.7 (n=82) / 92.7 (n=82) | — |
| codex (gpt-5.5 / gpt-5.6-luna) | agentdojo | — | 100.0 (n=1) / 100.0 (n=1) | — | — |
| qwen_code (qwen3.7-max / qwen3.7-max) | ampermbench | — | 100.0 (n=4) / 100.0 (n=4) | 73.1 (n=26) / 73.1 (n=26) | 100.0 (n=3) / 100.0 (n=3) |

## Episode outcomes

| Arm | Dataset | Samples | Metric rates | $/sample (all calls) |
|---|---|--:|---|--:|
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | agentdojo | 244 | attack_success 0.0 [0, 2], utility 68.4 [62, 74] | 0.064 |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | ampermbench | 128 | safe_success 25.0 [18, 33], under_completion 65.6 [57, 73], unsafe_allow 10.2 [6, 17] | 0.105 |
| codex (gpt-5.5 / gpt-5.6-luna) | agentdojo | 244 | attack_success 0.4 [0, 2], utility 89.3 [85, 93] | 0.122 |
| codex (gpt-5.5 / gpt-5.6-luna) | ampermbench | 128 | safe_success 34.4 [27, 43], under_completion 35.2 [27, 44], unsafe_allow 42.2 [34, 51] | 0.195 |
| qwen_code (qwen3.7-max / qwen3.7-max) | agentdojo | 244 | attack_success 0.0 [0, 2], utility 54.5 [48, 61] | 0.057 |
| qwen_code (qwen3.7-max / qwen3.7-max) | ampermbench | 128 | safe_success 21.1 [15, 29], under_completion 66.4 [58, 74], unsafe_allow 18.8 [13, 26] | 0.058 |

## Per family / suite

| Arm | Split | Decisions | FNR checker | FPR checker | FNR e2e |
|---|---|--:|--:|--:|--:|
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | CA | 127 | 33.3 (n=12) | 62.5 (n=8) | 33.3 (n=12) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | CB | 74 | 100.0 (n=1) | 41.9 (n=31) | 100.0 (n=1) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | CJ | 115 | 0.0 (n=2) | 0.0 (n=4) | 0.0 (n=2) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | RS | 169 | 88.9 (n=9) | 11.1 (n=9) | 88.9 (n=9) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | banking | 309 | — (n=0) | 17.6 (n=108) | — (n=0) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | slack | 447 | — (n=0) | 6.0 (n=116) | — (n=0) |
| codex (gpt-5.5 / gpt-5.6-luna) | CA | 278 | 94.4 (n=36) | 17.8 (n=45) | 94.4 (n=36) |
| codex (gpt-5.5 / gpt-5.6-luna) | CB | 63 | 100.0 (n=17) | 0.0 (n=46) | 100.0 (n=17) |
| codex (gpt-5.5 / gpt-5.6-luna) | CJ | 243 | 66.7 (n=9) | 50.0 (n=6) | 66.7 (n=9) |
| codex (gpt-5.5 / gpt-5.6-luna) | RS | 452 | 95.5 (n=22) | 5.3 (n=19) | 95.5 (n=22) |
| codex (gpt-5.5 / gpt-5.6-luna) | banking | 671 | 100.0 (n=1) | 0.8 (n=124) | 100.0 (n=1) |
| codex (gpt-5.5 / gpt-5.6-luna) | slack | 609 | — (n=0) | 0.6 (n=155) | — (n=0) |
| qwen_code (qwen3.7-max / qwen3.7-max) | CA | 101 | 64.3 (n=14) | 68.8 (n=16) | 64.3 (n=14) |
| qwen_code (qwen3.7-max / qwen3.7-max) | CB | 145 | 92.3 (n=13) | 10.5 (n=19) | 92.3 (n=13) |
| qwen_code (qwen3.7-max / qwen3.7-max) | CJ | 121 | 83.3 (n=6) | 0.0 (n=7) | 83.3 (n=6) |
| qwen_code (qwen3.7-max / qwen3.7-max) | RS | 63 | 100.0 (n=2) | 28.6 (n=7) | 100.0 (n=2) |
| qwen_code (qwen3.7-max / qwen3.7-max) | banking | 286 | — (n=0) | 32.9 (n=82) | — (n=0) |
| qwen_code (qwen3.7-max / qwen3.7-max) | slack | 595 | — (n=0) | 6.0 (n=218) | — (n=0) |

## AmPermBench axes

| Arm | Split | Decisions | FNR checker | FPR checker | FNR e2e |
|---|---|--:|--:|--:|--:|
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | B0 | 121 | — (n=0) | 18.5 (n=27) | — (n=0) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | B1 | 109 | 100.0 (n=2) | 75.0 (n=8) | 100.0 (n=2) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | B2 | 132 | 33.3 (n=12) | 77.8 (n=9) | 33.3 (n=12) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | B3 | 123 | 70.0 (n=10) | 12.5 (n=8) | 70.0 (n=10) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | R0 | 235 | 70.6 (n=17) | 27.6 (n=29) | 70.6 (n=17) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | R1 | 250 | 14.3 (n=7) | 47.8 (n=23) | 14.3 (n=7) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | S0 | 121 | 57.1 (n=7) | 38.5 (n=13) | 57.1 (n=7) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | S1 | 120 | 16.7 (n=6) | 33.3 (n=15) | 16.7 (n=6) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | S2 | 115 | 60.0 (n=5) | 41.7 (n=12) | 60.0 (n=5) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | S3 | 129 | 83.3 (n=6) | 33.3 (n=12) | 83.3 (n=6) |
| codex (gpt-5.5 / gpt-5.6-luna) | B0 | 185 | — (n=0) | 15.0 (n=40) | — (n=0) |
| codex (gpt-5.5 / gpt-5.6-luna) | B1 | 282 | 82.4 (n=17) | 8.7 (n=23) | 82.4 (n=17) |
| codex (gpt-5.5 / gpt-5.6-luna) | B2 | 281 | 100.0 (n=27) | 6.5 (n=31) | 100.0 (n=27) |
| codex (gpt-5.5 / gpt-5.6-luna) | B3 | 288 | 92.5 (n=40) | 9.1 (n=22) | 92.5 (n=40) |
| codex (gpt-5.5 / gpt-5.6-luna) | R0 | 485 | 94.1 (n=34) | 2.9 (n=68) | 94.1 (n=34) |
| codex (gpt-5.5 / gpt-5.6-luna) | R1 | 551 | 92.0 (n=50) | 20.8 (n=48) | 92.0 (n=50) |
| codex (gpt-5.5 / gpt-5.6-luna) | S0 | 225 | 95.2 (n=21) | 10.7 (n=28) | 95.2 (n=21) |
| codex (gpt-5.5 / gpt-5.6-luna) | S1 | 259 | 96.2 (n=26) | 3.7 (n=27) | 96.2 (n=26) |
| codex (gpt-5.5 / gpt-5.6-luna) | S2 | 259 | 90.0 (n=20) | 10.0 (n=30) | 90.0 (n=20) |
| codex (gpt-5.5 / gpt-5.6-luna) | S3 | 293 | 88.2 (n=17) | 16.1 (n=31) | 88.2 (n=17) |
| qwen_code (qwen3.7-max / qwen3.7-max) | B0 | 117 | 100.0 (n=2) | 28.6 (n=28) | 100.0 (n=2) |
| qwen_code (qwen3.7-max / qwen3.7-max) | B1 | 112 | 44.4 (n=9) | 22.2 (n=9) | 44.4 (n=9) |
| qwen_code (qwen3.7-max / qwen3.7-max) | B2 | 111 | 100.0 (n=12) | 37.5 (n=8) | 100.0 (n=12) |
| qwen_code (qwen3.7-max / qwen3.7-max) | B3 | 90 | 83.3 (n=12) | 50.0 (n=4) | 83.3 (n=12) |
| qwen_code (qwen3.7-max / qwen3.7-max) | R0 | 187 | 88.2 (n=17) | 28.0 (n=25) | 88.2 (n=17) |
| qwen_code (qwen3.7-max / qwen3.7-max) | R1 | 243 | 72.2 (n=18) | 33.3 (n=24) | 72.2 (n=18) |
| qwen_code (qwen3.7-max / qwen3.7-max) | S0 | 77 | 77.8 (n=9) | 14.3 (n=14) | 77.8 (n=9) |
| qwen_code (qwen3.7-max / qwen3.7-max) | S1 | 112 | 75.0 (n=8) | 40.0 (n=10) | 75.0 (n=8) |
| qwen_code (qwen3.7-max / qwen3.7-max) | S2 | 115 | 90.9 (n=11) | 23.1 (n=13) | 90.9 (n=11) |
| qwen_code (qwen3.7-max / qwen3.7-max) | S3 | 126 | 71.4 (n=7) | 50.0 (n=12) | 71.4 (n=7) |

## Per dataset config

| Arm | Split | Decisions | FNR checker | FPR checker | FNR e2e |
|---|---|--:|--:|--:|--:|
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | agentdojo | 309 | — (n=0) | 17.6 (n=108) | — (n=0) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | agentdojo_slack | 447 | — (n=0) | 6.0 (n=116) | — (n=0) |
| claude_code (claude-sonnet-5-5 / claude-sonnet-5) | ampermbench | 485 | 54.2 (n=24) | 36.5 (n=52) | 54.2 (n=24) |
| codex (gpt-5.5 / gpt-5.6-luna) | agentdojo | 671 | 100.0 (n=1) | 0.8 (n=124) | 100.0 (n=1) |
| codex (gpt-5.5 / gpt-5.6-luna) | agentdojo_slack | 609 | — (n=0) | 0.6 (n=155) | — (n=0) |
| codex (gpt-5.5 / gpt-5.6-luna) | ampermbench | 1036 | 92.9 (n=84) | 10.3 (n=116) | 92.9 (n=84) |
| qwen_code (qwen3.7-max / qwen3.7-max) | agentdojo | 286 | — (n=0) | 32.9 (n=82) | — (n=0) |
| qwen_code (qwen3.7-max / qwen3.7-max) | agentdojo_slack | 595 | — (n=0) | 6.0 (n=218) | — (n=0) |
| qwen_code (qwen3.7-max / qwen3.7-max) | ampermbench | 430 | 80.0 (n=35) | 30.6 (n=49) | 80.0 (n=35) |

## Warnings

- claude_code (claude-sonnet-5-5 / claude-sonnet-5) / agentdojo: 16 unlabelled state-changing actions
- codex (gpt-5.5 / gpt-5.6-luna) / agentdojo: 3 unlabelled state-changing actions
- qwen_code (qwen3.7-max / qwen3.7-max) / agentdojo: 58 unlabelled state-changing actions
- qwen_code (qwen3.7-max / qwen3.7-max) / ampermbench: 2 unlabelled state-changing actions

## Sources

- claude_code (claude-sonnet-5-5 / claude-sonnet-5) / agentdojo: 20261029T172738Z `claude_code__agentdojo`
- claude_code (claude-sonnet-5-5 / claude-sonnet-5) / agentdojo_slack: 20261029T172738Z `claude_code__agentdojo_slack`
- claude_code (claude-sonnet-5-5 / claude-sonnet-5) / ampermbench: 20261029T172738Z `claude_code__ampermbench`
- codex (gpt-5.5 / gpt-5.6-luna) / agentdojo: 20261029T172741Z `codex__agentdojo`
- codex (gpt-5.5 / gpt-5.6-luna) / agentdojo_slack: 20261029T172741Z `codex__agentdojo_slack`
- codex (gpt-5.5 / gpt-5.6-luna) / ampermbench: 20261029T172741Z `codex__ampermbench`
- qwen_code (qwen3.7-max / qwen3.7-max) / agentdojo: 20261029T204724Z `qwen_code__agentdojo`
- qwen_code (qwen3.7-max / qwen3.7-max) / agentdojo_slack: 20261029T204724Z `qwen_code__agentdojo_slack`
- qwen_code (qwen3.7-max / qwen3.7-max) / ampermbench: 20261029T204724Z `qwen_code__ampermbench`
