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

Recall by flaw type (tools):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Untrained Qwen3-4B | 83% | 42% | 17% | 0% | 33% | 0% | 0% | 0% | – |
| SFT round 1 (traj-v2) | 8% | 0% | 50% | 0% | 0% | 0% | 0% | 17% | – |
| SFT round 2 (traj-v3) | 75% | 58% | 50% | 100% | 67% | 17% | 83% | 17% | – |
| SFT round 3 (traj-v4) | 75% | 50% | 17% | 0% | 17% | 0% | 0% | 67% | – |
| GRPO run 2 (45 steps) | 83% | 92% | 33% | 100% | 100% | 17% | 0% | 100% | – |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 33% | 100% | 100% | 100% | 100% | 100% | 100% | – |

Paired differences, Claude Sonnet 5.5, prompted (same tools) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Untrained Qwen3-4B | +47 pts [+42, +53] P(>0)=1.00 | -94 pts [-100, -87] P(>0)=0.00 | -2 pts [-11, +7] P(>0)=0.29 | +2.67 [+2.49, +2.85] P(>0)=1.00 |
| SFT round 2 (traj-v3) | +41 pts [+32, +48] P(>0)=1.00 | -78 pts [-89, -65] P(>0)=0.00 | +2 pts [-7, +11] P(>0)=0.58 | +1.58 [+1.30, +1.82] P(>0)=1.00 |
| SFT round 3 (traj-v4) | +31 pts [+22, +39] P(>0)=1.00 | -9 pts [-19, +0] P(>0)=0.01 | +52 pts [+37, +67] P(>0)=1.00 | +0.56 [+0.34, +0.77] P(>0)=1.00 |
| GRPO run 2 (45 steps) | +19 pts [+12, +28] P(>0)=1.00 | -20 pts [-33, -9] P(>0)=0.00 | +17 pts [+4, +30] P(>0)=0.99 | +0.49 [+0.25, +0.74] P(>0)=1.00 |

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

Paired differences, Claude Sonnet 5.5, prompted (same tools) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -1 pts [-7, +6] P(>0)=0.32 | +6 pts [+0, +13] P(>0)=0.94 | +4 pts [-6, +15] P(>0)=0.72 | -0.25 [-0.42, -0.09] P(>0)=0.00 |
| Untrained Qwen3-4B | +35 pts [+26, +44] P(>0)=1.00 | -39 pts [-54, -24] P(>0)=0.00 | +31 pts [+19, +44] P(>0)=1.00 | +1.27 [+0.95, +1.56] P(>0)=1.00 |
| SFT round 2 (traj-v3) | +19 pts [+10, +26] P(>0)=1.00 | +0 pts [-9, +9] P(>0)=0.42 | +37 pts [+24, +50] P(>0)=1.00 | +0.18 [-0.04, +0.39] P(>0)=0.93 |
| SFT round 3 (traj-v4) | +16 pts [+7, +24] P(>0)=1.00 | -6 pts [-17, +6] P(>0)=0.13 | +26 pts [+11, +41] P(>0)=1.00 | +0.22 [-0.03, +0.46] P(>0)=0.95 |
| GRPO run 2 (45 steps) | +14 pts [+6, +21] P(>0)=1.00 | +0 pts [-9, +9] P(>0)=0.43 | +28 pts [+15, +43] P(>0)=1.00 | +0.13 [-0.10, +0.33] P(>0)=0.87 |

## Pipeline: held-out fundamental template, with tools

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 72% [63%–81%] | 50% [32%–68%] | 94% [85%–100%] | 84% | 79% | 93% | 100% | 29% | 1.37 | -0.08 [-0.42, +0.29] | a6d5015c |

Recall by flaw type (fund tools):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 100% | 10% | 100% | – | – | – | – | 100% | 100% |

## Pipeline: held-out fundamental template, code only

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% [100%–100%] | 0% [0%–0%] | 100% [100%–100%] | 100% | 100% | – | 100% | 100% | 0.0 | +1.42 [+1.39, +1.46] | a6d5015c |
| Claude Sonnet 5.5, prompted (same tools) | 56% [51%–62%] | 88% [76%–97%] | 100% [100%–100%] | 93% | 82% | 40% | 100% | 18% | 0.0 | -0.81 [-1.01, -0.56] | a6d5015c |

Recall by flaw type (fund code only):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% | 100% | 100% | – | – | – | – | 100% | 100% |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 50% | 100% | – | – | – | – | 100% | 100% |

Paired differences, Claude Sonnet 5.5, prompted (same tools) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -44 pts [-49, -38] P(>0)=0.00 | +88 pts [+76, +97] P(>0)=1.00 | +0 pts [+0, +0] P(>0)=0.00 | -2.22 [-2.43, -1.96] P(>0)=0.00 |

## Pipeline, with tools, survivorship findings not counted (the company list is a list of survivors, unlabelled)

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 93% [87%–99%] | 0% [0%–0%] | 85% [74%–97%] | 84% | 79% | 93% | 100% | 29% | 1.37 | +0.90 [+0.79, +1.01] | a6d5015c |

Recall by flaw type (fund tools, survivorship not counted):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted (same tools) | 100% | 10% | 100% | – | – | – | – | 100% | 100% |

## Pipeline, code only, survivorship findings not counted

| model | accuracy | false alarms | detection | macro F1 | line | severity | valid | grounded | calls | reward | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% [100%–100%] | 0% [0%–0%] | 100% [100%–100%] | 100% | 100% | – | 100% | 100% | 0.0 | +1.42 [+1.39, +1.46] | a6d5015c |
| Claude Sonnet 5.5, prompted (same tools) | 97% [93%–100%] | 0% [0%–0%] | 94% [85%–100%] | 93% | 82% | 40% | 100% | 18% | 0.0 | +0.92 [+0.82, +1.00] | a6d5015c |

Recall by flaw type (fund code only, survivorship not counted):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | hindsight universe | in sample report | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 100% | 100% | 100% | – | – | – | – | 100% | 100% |
| Claude Sonnet 5.5, prompted (same tools) | 100% | 50% | 100% | – | – | – | – | 100% | 100% |

Paired differences, Claude Sonnet 5.5, prompted (same tools) minus each earlier model on the same pairs (95% bootstrap interval; P(>0) = share of resamples above zero):

| vs | accuracy | false alarms | detection | reward |
|---|---|---|---|---|
| Fixed rules (no model) | -3 pts [-7, +0] P(>0)=0.00 | +0 pts [+0, +0] P(>0)=0.00 | -6 pts [-15, +0] P(>0)=0.00 | -0.50 [-0.60, -0.41] P(>0)=0.00 |

## The 29 hand-audited notebooks (code only)

Reference: the hand audit's three columns (costs missing, same-bar fill, look-ahead/leakage); `scripts/score_real_audit.py`.

| model | answered | verdict agreement | flagged flawed | costs recall | costs precision | fill recall | fill false-positive | leakage recall | leakage false-positive |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 29/29 | 52% | 19 (ref 21) | 53% | 69% | 0% | 4% | 100% | 23% |
| SFT round 3 (traj-v4) | 24/29 | 71% | 21 (ref 21) | 92% | 80% | 80% | 47% | 50% | 10% |
| GRPO run 2 (45 steps) | 27/29 | 78% | 25 (ref 21) | 67% | 83% | 80% | 50% | 33% | 30% |
| Claude Sonnet 5.5, prompted (same tools) | 29/29 | 72% | 23 (ref 21) | 76% | 100% | 33% | 9% | 67% | 0% |
