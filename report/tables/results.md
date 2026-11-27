# Auditor results

Held-out test templates (`rsi_reversion` in both code styles, `low_vol`, `vol_target`, `ml_random_forest`), 108 episodes per mode. `items` fingerprints the episodes scored: compare rows with the same fingerprint.

## With tools (the code runs)

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Untrained Qwen3-4B | 48% [44%–52%] | 96% [91%–100%] | 94% [89%–100%] | 11% | 56% | 0% | 96% | 65% | 3.94 | -1.54 [-1.69, -1.39] | 1acc9bd9 |
| SFT round 1 (traj-v2) | 60% [53%–68%] | 26% [15%–37%] | 46% [33%–59%] | 6% | 60% | 40% | 100% | 100% | 1.18 | +0.16 [-0.04, +0.36] | d31467e5 |
| SFT round 2 (traj-v3) | 55% [48%–62%] | 80% [69%–89%] | 91% [83%–98%] | 45% | 94% | 86% | 99% | 90% | 2.3 | -0.46 [-0.68, -0.23] | 1acc9bd9 |
| SFT round 3 (traj-v4) | 65% [57%–73%] | 11% [4%–20%] | 41% [28%–54%] | 31% | 76% | 67% | 100% | 97% | 0.63 | +0.56 [+0.36, +0.76] | 1acc9bd9 |
| GRPO run 2 (45 steps) | 76% [69%–83%] | 22% [11%–35%] | 76% [65%–87%] | 60% | 93% | 90% | 98% | 94% | 1.96 | +0.64 [+0.39, +0.87] | 1acc9bd9 |
| Claude Sonnet 5.5, prompted (same tools) | 95% [92%–99%] | 2% [0%–6%] | 93% [85%–98%] | 93% | 88% | 79% | 100% | 59% | 0.93 | +1.12 [+1.01, +1.21] | 1acc9bd9 |
| GRPO v5 (traj-v5 SFT + 34 steps) | 89% [82%–94%] | 7% [2%–15%] | 85% [76%–94%] | 72% | 93% | 76% | 99% | 98% | 1.83 | +1.00 [+0.80, +1.17] | 1acc9bd9 |
| Untrained Qwen3-4B (v6 prompt and tools) | 50% [50%–50%] | 100% [100%–100%] | 100% [100%–100%] | 11% | 38% | 14% | 100% | 66% | 3.58 | -1.41 [-1.54, -1.30] | 1acc9bd9 |
| GRPO v6 (traj-v6 SFT + 54 steps) | 89% [83%–94%] | 6% [0%–13%] | 83% [74%–93%] | 81% | 89% | 74% | 100% | 98% | 1.74 | +1.08 [+0.92, +1.23] | 1acc9bd9 |

Recall by flaw type (tools):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Untrained Qwen3-4B | 83% | 42% | 17% | 0% | 33% | 0% | 0% | 0% | – |
| SFT round 1 (traj-v2) | 8% | 0% | 50% | 0% | 0% | 0% | 0% | 17% | – |
| SFT round 2 (traj-v3) | 75% | 58% | 50% | 100% | 67% | 17% | 83% | 17% | – |
| SFT round 3 (traj-v4) | 75% | 50% | 17% | 0% | 17% | 0% | 0% | 67% | – |
| GRPO run 2 (45 steps) | 83% | 92% | 33% | 100% | 100% | 17% | 0% | 100% | – |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 33% | 100% | 100% | 100% | 100% | 100% | 100% | – |
| GRPO v5 (traj-v5 SFT + 34 steps) | 67% | 100% | 50% | 83% | 83% | 17% | 83% | 100% | – |
| Untrained Qwen3-4B (v6 prompt and tools) | 83% | 67% | 33% | 17% | 0% | 0% | 0% | 0% | – |
| GRPO v6 (traj-v6 SFT + 54 steps) | 58% | 83% | 67% | 83% | 100% | 83% | 67% | 100% | – |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Untrained Qwen3-4B | +41 pts [+34, +47] P(>0)=1.00 | -91 pts [-98, -81] P(>0)=0.00 | -11 pts [-22, +0] P(>0)=0.02 | +2.63 [+2.42, +2.82] P(>0)=1.00 |
| SFT round 2 (traj-v3) | +34 pts [+26, +43] P(>0)=1.00 | -74 pts [-85, -61] P(>0)=0.00 | -7 pts [-19, +4] P(>0)=0.07 | +1.54 [+1.27, +1.79] P(>0)=1.00 |
| SFT round 3 (traj-v4) | +24 pts [+14, +33] P(>0)=1.00 | -6 pts [-15, +4] P(>0)=0.09 | +43 pts [+26, +57] P(>0)=1.00 | +0.52 [+0.30, +0.73] P(>0)=1.00 |
| GRPO run 2 (45 steps) | +13 pts [+6, +19] P(>0)=1.00 | -17 pts [-30, -6] P(>0)=0.00 | +7 pts [-6, +20] P(>0)=0.82 | +0.45 [+0.25, +0.66] P(>0)=1.00 |
| Claude Sonnet 5.5, prompted (same tools) | -6 pts [-13, +0] P(>0)=0.02 | +4 pts [-4, +11] P(>0)=0.78 | -9 pts [-20, +2] P(>0)=0.04 | -0.04 [-0.22, +0.14] P(>0)=0.32 |
| GRPO v5 (traj-v5 SFT + 34 steps) | +0 pts [-7, +7] P(>0)=0.45 | -2 pts [-9, +6] P(>0)=0.25 | -2 pts [-13, +11] P(>0)=0.32 | +0.08 [-0.10, +0.26] P(>0)=0.80 |
| Untrained Qwen3-4B (v6 prompt and tools) | +39 pts [+33, +44] P(>0)=1.00 | -94 pts [-100, -87] P(>0)=0.00 | -17 pts [-26, -7] P(>0)=0.00 | +2.49 [+2.30, +2.68] P(>0)=1.00 |

## Code only (reading, as for most real notebooks)

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 95% [91%–99%] | 0% [0%–0%] | 91% [81%–98%] | 91% | 100% | – | 100% | 100% | 0.0 | +1.34 [+1.25, +1.41] | 1acc9bd9 |
| Untrained Qwen3-4B | 59% [51%–68%] | 44% [31%–57%] | 63% [50%–76%] | 20% | 48% | 19% | 100% | 87% | 1.33 | -0.18 [-0.45, +0.08] | 1acc9bd9 |
| SFT round 1 (traj-v2) | 51% [50%–53%] | 96% [91%–100%] | 98% [94%–100%] | 27% | 96% | – | 100% | 100% | 0.0 | -0.64 [-0.75, -0.53] | d31467e5 |
| SFT round 2 (traj-v3) | 76% [69%–83%] | 6% [0%–13%] | 57% [44%–70%] | 62% | 97% | – | 100% | 100% | 0.0 | +0.91 [+0.74, +1.07] | 1acc9bd9 |
| SFT round 3 (traj-v4) | 79% [71%–85%] | 11% [4%–20%] | 68% [56%–80%] | 66% | 95% | 100% | 97% | 98% | 0.16 | +0.87 [+0.66, +1.06] | 1acc9bd9 |
| GRPO run 2 (45 steps) | 81% [74%–87%] | 6% [0%–11%] | 67% [54%–80%] | 67% | 92% | 86% | 98% | 99% | 0.24 | +0.96 [+0.80, +1.11] | 1acc9bd9 |
| Claude Sonnet 5.5, prompted (same tools) | 94% [90%–98%] | 6% [0%–13%] | 94% [87%–100%] | 88% | 85% | 71% | 100% | 70% | 0.0 | +1.09 [+0.93, +1.21] | 1acc9bd9 |
| GRPO v5 (traj-v5 SFT + 34 steps) | 86% [78%–93%] | 11% [4%–20%] | 83% [72%–93%] | 81% | 90% | – | 99% | 99% | 0.06 | +1.01 [+0.79, +1.21] | 1acc9bd9 |
| Untrained Qwen3-4B (v6 prompt and tools) | 54% [44%–62%] | 43% [30%–56%] | 50% [37%–63%] | 19% | 31% | 12% | 100% | 89% | 1.24 | -0.20 [-0.47, +0.05] | 1acc9bd9 |
| GRPO v6 (traj-v6 SFT + 54 steps) | 83% [76%–90%] | 18% [9%–30%] | 85% [74%–93%] | 77% | 94% | – | 100% | 99% | 0.0 | +0.90 [+0.69, +1.09] | 1acc9bd9 |

Recall by flaw type (code only):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% | 100% | 100% | 100% | 100% | 17% | 100% | 100% | – |
| Untrained Qwen3-4B | 83% | 42% | 17% | 0% | 17% | 0% | 0% | 67% | – |
| SFT round 1 (traj-v2) | 42% | 50% | 33% | 0% | 100% | 0% | 17% | 100% | – |
| SFT round 2 (traj-v3) | 67% | 42% | 17% | 100% | 100% | 17% | 17% | 83% | – |
| SFT round 3 (traj-v4) | 58% | 92% | 67% | 100% | 100% | 17% | 0% | 100% | – |
| GRPO run 2 (45 steps) | 75% | 67% | 50% | 100% | 100% | 17% | 0% | 100% | – |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 42% | 100% | 100% | 100% | 100% | 100% | 100% | – |
| GRPO v5 (traj-v5 SFT + 34 steps) | 75% | 92% | 83% | 100% | 100% | 83% | 50% | 83% | – |
| Untrained Qwen3-4B (v6 prompt and tools) | 83% | 0% | 0% | 0% | 33% | 17% | 0% | 50% | – |
| GRPO v6 (traj-v6 SFT + 54 steps) | 83% | 83% | 100% | 100% | 100% | 83% | 0% | 100% | – |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -12 pts [-20, -5] P(>0)=0.00 | +19 pts [+9, +30] P(>0)=1.00 | -6 pts [-17, +6] P(>0)=0.14 | -0.44 [-0.66, -0.22] P(>0)=0.00 |
| Untrained Qwen3-4B | +24 pts [+13, +35] P(>0)=1.00 | -26 pts [-44, -7] P(>0)=0.00 | +22 pts [+6, +39] P(>0)=1.00 | +1.08 [+0.73, +1.41] P(>0)=1.00 |
| SFT round 2 (traj-v3) | +7 pts [-2, +17] P(>0)=0.92 | +13 pts [+0, +26] P(>0)=0.97 | +28 pts [+15, +41] P(>0)=1.00 | -0.01 [-0.27, +0.25] P(>0)=0.46 |
| SFT round 3 (traj-v4) | +5 pts [-4, +14] P(>0)=0.82 | +7 pts [-6, +20] P(>0)=0.86 | +17 pts [+7, +28] P(>0)=1.00 | +0.03 [-0.24, +0.31] P(>0)=0.56 |
| GRPO run 2 (45 steps) | +3 pts [-6, +11] P(>0)=0.68 | +13 pts [+0, +26] P(>0)=0.97 | +19 pts [+7, +31] P(>0)=1.00 | -0.06 [-0.33, +0.21] P(>0)=0.30 |
| Claude Sonnet 5.5, prompted (same tools) | -11 pts [-19, -3] P(>0)=0.00 | +13 pts [+0, +26] P(>0)=0.97 | -9 pts [-22, +2] P(>0)=0.04 | -0.19 [-0.45, +0.07] P(>0)=0.08 |
| GRPO v5 (traj-v5 SFT + 34 steps) | -3 pts [-12, +6] P(>0)=0.24 | +7 pts [-7, +22] P(>0)=0.81 | +2 pts [-9, +13] P(>0)=0.56 | -0.12 [-0.39, +0.17] P(>0)=0.20 |
| Untrained Qwen3-4B (v6 prompt and tools) | +30 pts [+18, +42] P(>0)=1.00 | -24 pts [-43, -6] P(>0)=0.01 | +35 pts [+20, +50] P(>0)=1.00 | +1.10 [+0.74, +1.46] P(>0)=1.00 |

## Pipeline: held-out fundamental template, with tools

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 72% [63%–81%] | 50% [32%–68%] | 94% [85%–100%] | 84% | 79% | 93% | 100% | 29% | 1.37 | -0.08 [-0.42, +0.29] | a6d5015c |
| GRPO v5 (traj-v5 SFT + 34 steps) | 84% [75%–91%] | 3% [0%–9%] | 71% [53%–85%] | 62% | 100% | 92% | 100% | 96% | 2.09 | +1.01 [+0.81, +1.20] | a6d5015c |
| Untrained Qwen3-4B (v6 prompt and tools) | 52% [47%–57%] | 94% [85%–100%] | 97% [91%–100%] | 12% | 75% | 33% | 100% | 52% | 3.82 | -1.28 [-1.49, -1.05] | a6d5015c |
| GRPO v6 (traj-v6 SFT + 54 steps) | 96% [90%–100%] | 0% [0%–0%] | 91% [79%–100%] | 92% | 100% | 97% | 100% | 94% | 1.97 | +1.32 [+1.21, +1.43] | a6d5015c |

Recall by flaw type (fund tools):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 100% | 10% | 100% | – | – | – | – | 100% | 100% |
| GRPO v5 (traj-v5 SFT + 34 steps) | 80% | 100% | 33% | – | – | – | – | 83% | 0% |
| Untrained Qwen3-4B (v6 prompt and tools) | 60% | 50% | 17% | – | – | – | – | 0% | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | 90% | 100% | 100% | – | – | – | – | 83% | 83% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | +24 pts [+12, +34] P(>0)=1.00 | -50 pts [-68, -32] P(>0)=0.00 | -3 pts [-15, +9] P(>0)=0.25 | +1.40 [+0.98, +1.80] P(>0)=1.00 |
| GRPO v5 (traj-v5 SFT + 34 steps) | +12 pts [+3, +21] P(>0)=1.00 | -3 pts [-9, +0] P(>0)=0.00 | +21 pts [+3, +38] P(>0)=0.98 | +0.31 [+0.13, +0.49] P(>0)=1.00 |
| Untrained Qwen3-4B (v6 prompt and tools) | +44 pts [+37, +50] P(>0)=1.00 | -94 pts [-100, -85] P(>0)=0.00 | -6 pts [-18, +6] P(>0)=0.10 | +2.61 [+2.39, +2.81] P(>0)=1.00 |

## Pipeline: held-out fundamental template, code only

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% [100%–100%] | 0% [0%–0%] | 100% [100%–100%] | 100% | 100% | – | 100% | 100% | 0.0 | +1.42 [+1.39, +1.46] | a6d5015c |
| Claude Sonnet 5.5, prompted (same tools) | 56% [51%–62%] | 88% [76%–97%] | 100% [100%–100%] | 93% | 82% | 40% | 100% | 18% | 0.0 | -0.81 [-1.01, -0.56] | a6d5015c |
| GRPO v5 (traj-v5 SFT + 34 steps) | 81% [71%–90%] | 3% [0%–9%] | 65% [47%–79%] | 62% | 100% | – | 98% | 100% | 0.03 | +1.02 [+0.80, +1.22] | a6d5015c |
| Untrained Qwen3-4B (v6 prompt and tools) | 59% [49%–68%] | 47% [32%–65%] | 65% [50%–79%] | 29% | 29% | 27% | 100% | 91% | 0.65 | -0.24 [-0.56, +0.05] | a6d5015c |
| GRPO v6 (traj-v6 SFT + 54 steps) | 97% [93%–100%] | 0% [0%–0%] | 94% [85%–100%] | 95% | 100% | – | 100% | 97% | 0.0 | +1.34 [+1.25, +1.43] | a6d5015c |

Recall by flaw type (fund code only):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% | 100% | 100% | – | – | – | – | 100% | 100% |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 50% | 100% | – | – | – | – | 100% | 100% |
| GRPO v5 (traj-v5 SFT + 34 steps) | 80% | 100% | 17% | – | – | – | – | 100% | 0% |
| Untrained Qwen3-4B (v6 prompt and tools) | 80% | 10% | 33% | – | – | – | – | 100% | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | 90% | 100% | 100% | – | – | – | – | 100% | 83% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -3 pts [-7, +0] P(>0)=0.00 | +0 pts [+0, +0] P(>0)=0.00 | -6 pts [-15, +0] P(>0)=0.00 | -0.08 [-0.16, -0.01] P(>0)=0.00 |
| Claude Sonnet 5.5, prompted (same tools) | +41 pts [+35, +47] P(>0)=1.00 | -88 pts [-97, -76] P(>0)=0.00 | -6 pts [-15, +0] P(>0)=0.00 | +2.14 [+1.88, +2.37] P(>0)=1.00 |
| GRPO v5 (traj-v5 SFT + 34 steps) | +16 pts [+7, +25] P(>0)=1.00 | -3 pts [-9, +0] P(>0)=0.00 | +29 pts [+15, +44] P(>0)=1.00 | +0.31 [+0.13, +0.53] P(>0)=1.00 |
| Untrained Qwen3-4B (v6 prompt and tools) | +38 pts [+28, +49] P(>0)=1.00 | -47 pts [-65, -32] P(>0)=0.00 | +29 pts [+15, +44] P(>0)=1.00 | +1.58 [+1.26, +1.92] P(>0)=1.00 |

## Pipeline, with tools, survivorship findings not counted (the company list is a list of survivors, unlabelled)

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 93% [87%–99%] | 0% [0%–0%] | 85% [74%–97%] | 84% | 79% | 93% | 100% | 29% | 1.37 | +0.90 [+0.79, +1.01] | a6d5015c |
| GRPO v5 (traj-v5 SFT + 34 steps) | 84% [75%–91%] | 3% [0%–9%] | 71% [53%–85%] | 62% | 100% | 92% | 100% | 96% | 2.09 | +1.01 [+0.81, +1.20] | a6d5015c |
| Untrained Qwen3-4B (v6 prompt and tools) | 52% [47%–57%] | 94% [85%–100%] | 97% [91%–100%] | 12% | 75% | 33% | 100% | 52% | 3.82 | -1.28 [-1.49, -1.05] | a6d5015c |
| GRPO v6 (traj-v6 SFT + 54 steps) | 96% [90%–100%] | 0% [0%–0%] | 91% [79%–100%] | 92% | 100% | 97% | 100% | 94% | 1.97 | +1.32 [+1.21, +1.43] | a6d5015c |

Recall by flaw type (fund tools, survivorship not counted):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 100% | 10% | 100% | – | – | – | – | 100% | 100% |
| GRPO v5 (traj-v5 SFT + 34 steps) | 80% | 100% | 33% | – | – | – | – | 83% | 0% |
| Untrained Qwen3-4B (v6 prompt and tools) | 60% | 50% | 17% | – | – | – | – | 0% | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | 90% | 100% | 100% | – | – | – | – | 83% | 83% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | +3 pts [-4, +12] P(>0)=0.70 | +0 pts [+0, +0] P(>0)=0.00 | +6 pts [-9, +24] P(>0)=0.70 | +0.42 [+0.25, +0.59] P(>0)=1.00 |
| GRPO v5 (traj-v5 SFT + 34 steps) | +12 pts [+3, +21] P(>0)=1.00 | -3 pts [-9, +0] P(>0)=0.00 | +21 pts [+3, +38] P(>0)=0.98 | +0.31 [+0.13, +0.49] P(>0)=1.00 |
| Untrained Qwen3-4B (v6 prompt and tools) | +44 pts [+37, +50] P(>0)=1.00 | -94 pts [-100, -85] P(>0)=0.00 | -6 pts [-18, +6] P(>0)=0.10 | +2.61 [+2.39, +2.81] P(>0)=1.00 |

## Pipeline, code only, survivorship findings not counted

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% [100%–100%] | 0% [0%–0%] | 100% [100%–100%] | 100% | 100% | – | 100% | 100% | 0.0 | +1.42 [+1.39, +1.46] | a6d5015c |
| Claude Sonnet 5.5, prompted (same tools) | 97% [93%–100%] | 0% [0%–0%] | 94% [85%–100%] | 93% | 82% | 40% | 100% | 18% | 0.0 | +0.92 [+0.82, +1.00] | a6d5015c |
| GRPO v5 (traj-v5 SFT + 34 steps) | 81% [71%–90%] | 3% [0%–9%] | 65% [47%–79%] | 62% | 100% | – | 98% | 100% | 0.03 | +1.02 [+0.80, +1.22] | a6d5015c |
| Untrained Qwen3-4B (v6 prompt and tools) | 59% [49%–68%] | 47% [32%–65%] | 65% [50%–79%] | 29% | 29% | 27% | 100% | 91% | 0.65 | -0.22 [-0.54, +0.07] | a6d5015c |
| GRPO v6 (traj-v6 SFT + 54 steps) | 97% [93%–100%] | 0% [0%–0%] | 94% [85%–100%] | 95% | 100% | – | 100% | 97% | 0.0 | +1.34 [+1.25, +1.43] | a6d5015c |

Recall by flaw type (fund code only, survivorship not counted):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% | 100% | 100% | – | – | – | – | 100% | 100% |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 50% | 100% | – | – | – | – | 100% | 100% |
| GRPO v5 (traj-v5 SFT + 34 steps) | 80% | 100% | 17% | – | – | – | – | 100% | 0% |
| Untrained Qwen3-4B (v6 prompt and tools) | 80% | 10% | 33% | – | – | – | – | 100% | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | 90% | 100% | 100% | – | – | – | – | 100% | 83% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -3 pts [-7, +0] P(>0)=0.00 | +0 pts [+0, +0] P(>0)=0.00 | -6 pts [-15, +0] P(>0)=0.00 | -0.08 [-0.16, -0.01] P(>0)=0.00 |
| Claude Sonnet 5.5, prompted (same tools) | +0 pts [-6, +6] P(>0)=0.40 | +0 pts [+0, +0] P(>0)=0.00 | +0 pts [-12, +12] P(>0)=0.40 | +0.42 [+0.29, +0.56] P(>0)=1.00 |
| GRPO v5 (traj-v5 SFT + 34 steps) | +16 pts [+7, +25] P(>0)=1.00 | -3 pts [-9, +0] P(>0)=0.00 | +29 pts [+15, +44] P(>0)=1.00 | +0.31 [+0.13, +0.53] P(>0)=1.00 |
| Untrained Qwen3-4B (v6 prompt and tools) | +38 pts [+28, +49] P(>0)=1.00 | -47 pts [-65, -32] P(>0)=0.00 | +29 pts [+15, +44] P(>0)=1.00 | +1.56 [+1.24, +1.89] P(>0)=1.00 |

## PUBLICATION_LAG, all 20 held-out pairs, with tools

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 68% [57%–78%] | 65% [45%–85%] | 100% [100%–100%] | 97% | 100% | 100% | 100% | 20% | 1.43 | -0.31 [-0.78, +0.19] | ced01148 |
| Untrained Qwen3-4B (v6 prompt and tools) | 55% [50%–62%] | 90% [75%–100%] | 100% [100%–100%] | 0% | – | – | 100% | 55% | 3.9 | -1.56 [-1.82, -1.22] | ced01148 |
| GRPO v6 (traj-v6 SFT + 54 steps) | 88% [78%–95%] | 0% [0%–0%] | 75% [55%–90%] | 82% | 100% | 100% | 100% | 100% | 1.95 | +1.11 [+0.92, +1.30] | ced01148 |

Recall by flaw type (fund pl tools):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | – | – | – | – | – | – | – | – | 95% |
| Untrained Qwen3-4B (v6 prompt and tools) | – | – | – | – | – | – | – | – | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | – | – | – | – | – | – | – | – | 70% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | +20 pts [+5, +35] P(>0)=0.99 | -65 pts [-85, -45] P(>0)=0.00 | -25 pts [-45, -10] P(>0)=0.00 | +1.42 [+0.84, +1.96] P(>0)=1.00 |
| Untrained Qwen3-4B (v6 prompt and tools) | +32 pts [+22, +43] P(>0)=1.00 | -90 pts [-100, -75] P(>0)=0.00 | -25 pts [-45, -10] P(>0)=0.00 | +2.67 [+2.32, +3.01] P(>0)=1.00 |

## PUBLICATION_LAG, all 20 held-out pairs, code only

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% [100%–100%] | 0% [0%–0%] | 100% [100%–100%] | 100% | 100% | – | 100% | 100% | 0.0 | +1.38 [+1.38, +1.38] | ced01148 |
| Claude Sonnet 5.5, prompted (same tools) | 55% [50%–62%] | 90% [75%–100%] | 100% [100%–100%] | 100% | 100% | – | 100% | 22% | 0.0 | -0.76 [-1.01, -0.44] | ced01148 |
| Untrained Qwen3-4B (v6 prompt and tools) | 65% [55%–75%] | 50% [30%–70%] | 80% [60%–95%] | 0% | – | – | 100% | 85% | 0.62 | -0.57 [-0.98, -0.17] | ced01148 |
| GRPO v6 (traj-v6 SFT + 54 steps) | 92% [85%–100%] | 5% [0%–15%] | 90% [75%–100%] | 95% | 100% | – | 100% | 100% | 0.0 | +1.20 [+0.98, +1.38] | ced01148 |

Recall by flaw type (fund pl code only):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | – | – | – | – | – | – | – | – | 100% |
| Claude Sonnet 5.5, prompted (same tools) | – | – | – | – | – | – | – | – | 100% |
| Untrained Qwen3-4B (v6 prompt and tools) | – | – | – | – | – | – | – | – | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | – | – | – | – | – | – | – | – | 90% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -7 pts [-15, +0] P(>0)=0.00 | +5 pts [+0, +15] P(>0)=0.64 | -10 pts [-25, +0] P(>0)=0.00 | -0.18 [-0.39, +0.00] P(>0)=0.00 |
| Claude Sonnet 5.5, prompted (same tools) | +38 pts [+28, +45] P(>0)=1.00 | -85 pts [-100, -65] P(>0)=0.00 | -10 pts [-25, +0] P(>0)=0.00 | +1.96 [+1.57, +2.28] P(>0)=1.00 |
| Untrained Qwen3-4B (v6 prompt and tools) | +28 pts [+15, +40] P(>0)=1.00 | -45 pts [-70, -25] P(>0)=0.00 | +10 pts [-10, +30] P(>0)=0.78 | +1.77 [+1.32, +2.22] P(>0)=1.00 |

## PUBLICATION_LAG, 20 pairs, with tools, survivorship findings not counted

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 98% [92%–100%] | 0% [0%–0%] | 95% [85%–100%] | 97% | 100% | 100% | 100% | 20% | 1.43 | +0.98 [+0.85, +1.08] | ced01148 |
| Untrained Qwen3-4B (v6 prompt and tools) | 55% [50%–62%] | 90% [75%–100%] | 100% [100%–100%] | 0% | – | – | 100% | 55% | 3.9 | -1.56 [-1.82, -1.22] | ced01148 |
| GRPO v6 (traj-v6 SFT + 54 steps) | 88% [78%–95%] | 0% [0%–0%] | 75% [55%–90%] | 82% | 100% | 100% | 100% | 100% | 1.95 | +1.11 [+0.92, +1.30] | ced01148 |

Recall by flaw type (fund pl tools, survivorship not counted):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | – | – | – | – | – | – | – | – | 95% |
| Untrained Qwen3-4B (v6 prompt and tools) | – | – | – | – | – | – | – | – | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | – | – | – | – | – | – | – | – | 70% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | -10 pts [-20, +0] P(>0)=0.02 | +0 pts [+0, +0] P(>0)=0.00 | -20 pts [-40, +0] P(>0)=0.02 | +0.14 [-0.11, +0.38] P(>0)=0.86 |
| Untrained Qwen3-4B (v6 prompt and tools) | +32 pts [+22, +43] P(>0)=1.00 | -90 pts [-100, -75] P(>0)=0.00 | -25 pts [-45, -10] P(>0)=0.00 | +2.67 [+2.32, +3.01] P(>0)=1.00 |

## PUBLICATION_LAG, 20 pairs, code only, survivorship findings not counted

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% [100%–100%] | 0% [0%–0%] | 100% [100%–100%] | 100% | 100% | – | 100% | 100% | 0.0 | +1.38 [+1.38, +1.38] | ced01148 |
| Claude Sonnet 5.5, prompted (same tools) | 98% [92%–100%] | 5% [0%–15%] | 100% [100%–100%] | 100% | 100% | – | 100% | 22% | 0.0 | +0.90 [+0.71, +1.04] | ced01148 |
| Untrained Qwen3-4B (v6 prompt and tools) | 65% [55%–75%] | 50% [30%–70%] | 80% [60%–95%] | 0% | – | – | 100% | 85% | 0.62 | -0.56 [-0.96, -0.16] | ced01148 |
| GRPO v6 (traj-v6 SFT + 54 steps) | 92% [85%–100%] | 5% [0%–15%] | 90% [75%–100%] | 95% | 100% | – | 100% | 100% | 0.0 | +1.20 [+0.98, +1.38] | ced01148 |

Recall by flaw type (fund pl code only, survivorship not counted):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | – | – | – | – | – | – | – | – | 100% |
| Claude Sonnet 5.5, prompted (same tools) | – | – | – | – | – | – | – | – | 100% |
| Untrained Qwen3-4B (v6 prompt and tools) | – | – | – | – | – | – | – | – | 0% |
| GRPO v6 (traj-v6 SFT + 54 steps) | – | – | – | – | – | – | – | – | 90% |

Paired differences, GRPO v6 (traj-v6 SFT + 54 steps) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -7 pts [-15, +0] P(>0)=0.00 | +5 pts [+0, +15] P(>0)=0.64 | -10 pts [-25, +0] P(>0)=0.00 | -0.18 [-0.39, +0.00] P(>0)=0.00 |
| Claude Sonnet 5.5, prompted (same tools) | -5 pts [-15, +5] P(>0)=0.09 | +0 pts [-15, +15] P(>0)=0.36 | -10 pts [-25, +0] P(>0)=0.00 | +0.30 [+0.01, +0.59] P(>0)=0.98 |
| Untrained Qwen3-4B (v6 prompt and tools) | +28 pts [+15, +40] P(>0)=1.00 | -45 pts [-70, -25] P(>0)=0.00 | +10 pts [-10, +30] P(>0)=0.78 | +1.76 [+1.31, +2.21] P(>0)=1.00 |

## The 29 hand-audited notebooks (code only)

Reference: the hand audit's three columns (costs missing, same-bar fill, look-ahead/leakage); `scripts/score_real_audit.py`.

| model | answered | verdict agreement | flagged flawed | costs recall | costs precision | fill recall | fill false-positive | leakage recall | leakage false-positive |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 29/29 | 52% | 19 (ref 21) | 53% | 69% | 0% | 4% | 100% | 23% |
| SFT round 3 (traj-v4) | 24/29 | 71% | 21 (ref 21) | 92% | 80% | 80% | 47% | 50% | 10% |
| GRPO run 2 (45 steps) | 27/29 | 78% | 25 (ref 21) | 67% | 83% | 80% | 50% | 33% | 30% |
| Claude Sonnet 5.5, prompted (same tools) | 29/29 | 72% | 23 (ref 21) | 76% | 100% | 33% | 9% | 67% | 0% |
| GRPO v5 (traj-v5 SFT + 34 steps) | 29/29 | 79% | 25 (ref 21) | 53% | 90% | 33% | 61% | 67% | 36% |
| Untrained Qwen3-4B (v6 prompt and tools) | 28/29 | 75% | 22 (ref 21) | 82% | 78% | 0% | 23% | 67% | 38% |
| GRPO v6 (traj-v6 SFT + 54 steps) | 29/29 | 72% | 27 (ref 21) | 47% | 80% | 33% | 35% | 67% | 41% |
