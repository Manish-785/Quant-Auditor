# Injected flaws: effect and severity

Pilot: 20 pairs per template and flaw type on real prices (universe-v1), single-flaw pairs. Effect = flawed minus fixed on the reported period, net of the strategy's costs: Sharpe (annualised) for most flaws, accuracy (percentage points) for SHUFFLED_CV, expected selection inflation of the Sharpe for IN_SAMPLE_REPORT, break-even cost (bps per side) for COSTS_MISSING. Severity rules: auditor/inject/effects.py.

| flaw type | template | pairs | high / medium / low | median effect | share with abs(z) >= 2 |
|---|---|---|---|---|---|
| COSTS_MISSING | low_vol | 20 | 0/0/20 | 161.03 | n/a |
| COSTS_MISSING | ma_crossover | 20 | 0/0/20 | 68.22 | n/a |
| COSTS_MISSING | ml_logistic | 20 | 0/0/20 | 15.48 | n/a |
| COSTS_MISSING | ml_random_forest | 20 | 0/1/19 | 14.54 | n/a |
| COSTS_MISSING | ml_walk_forward | 20 | 1/0/19 | 3.90 | n/a |
| COSTS_MISSING | momentum | 20 | 0/0/20 | 161.38 | n/a |
| COSTS_MISSING | pairs_zscore | 20 | 1/1/18 | -5.80 | n/a |
| COSTS_MISSING | reversal | 20 | 5/1/14 | 3.11 | n/a |
| COSTS_MISSING | rsi_reversion | 20 | 2/0/18 | 19.97 | n/a |
| COSTS_MISSING | vol_target | 20 | 0/0/20 | 166.48 | n/a |
| COSTS_MISSING | zscore_reversion | 20 | 0/0/20 | 9.48 | n/a |
| FULL_SAMPLE_FIT | ml_logistic | 20 | 0/0/20 | 0.18 | 0% |
| FULL_SAMPLE_FIT | ml_random_forest | 20 | 3/0/17 | 0.03 | 20% |
| FULL_SAMPLE_FIT | ml_walk_forward | 20 | 1/0/19 | 0.02 | 5% |
| FULL_SAMPLE_FIT | pairs_zscore | 20 | 1/0/19 | 0.15 | 5% |
| FULL_SAMPLE_FIT | vol_target | 20 | 0/0/20 | -0.01 | 0% |
| FULL_SAMPLE_FIT | zscore_reversion | 20 | 0/0/20 | -0.00 | 0% |
| FWD_LABEL_OVERLAP | ml_logistic | 20 | 1/0/19 | -0.01 | 5% |
| FWD_LABEL_OVERLAP | ml_random_forest | 20 | 0/0/20 | -0.00 | 0% |
| FWD_LABEL_OVERLAP | ml_walk_forward | 20 | 0/0/20 | 0.10 | 0% |
| HINDSIGHT_UNIVERSE | low_vol | 20 | 2/0/18 | 0.49 | 10% |
| HINDSIGHT_UNIVERSE | momentum | 20 | 5/0/15 | 0.59 | 25% |
| HINDSIGHT_UNIVERSE | reversal | 20 | 2/0/18 | 0.38 | 10% |
| IN_SAMPLE_REPORT | low_vol | 20 | 0/16/4 | 0.15 | n/a |
| IN_SAMPLE_REPORT | ma_crossover | 20 | 0/19/1 | 0.20 | n/a |
| IN_SAMPLE_REPORT | momentum | 20 | 0/17/3 | 0.19 | n/a |
| IN_SAMPLE_REPORT | pairs_zscore | 20 | 0/15/5 | 0.30 | n/a |
| IN_SAMPLE_REPORT | reversal | 20 | 1/10/9 | 0.22 | n/a |
| IN_SAMPLE_REPORT | rsi_reversion | 20 | 1/16/3 | 0.16 | n/a |
| IN_SAMPLE_REPORT | vol_target | 20 | 0/12/8 | 0.11 | n/a |
| IN_SAMPLE_REPORT | zscore_reversion | 20 | 0/17/3 | 0.33 | n/a |
| LOOKAHEAD_SHIFT | low_vol | 20 | 2/9/9 | 0.29 | 55% |
| LOOKAHEAD_SHIFT | ma_crossover | 20 | 13/3/4 | 0.59 | 80% |
| LOOKAHEAD_SHIFT | ml_logistic | 20 | 11/0/9 | 2.58 | 60% |
| LOOKAHEAD_SHIFT | ml_random_forest | 20 | 10/1/9 | 0.55 | 55% |
| LOOKAHEAD_SHIFT | ml_walk_forward | 20 | 9/2/9 | 0.60 | 55% |
| LOOKAHEAD_SHIFT | momentum | 20 | 18/2/0 | 1.48 | 100% |
| LOOKAHEAD_SHIFT | pairs_zscore | 20 | 15/0/5 | 1.67 | 75% |
| LOOKAHEAD_SHIFT | rsi_reversion | 20 | 10/0/10 | 0.98 | 50% |
| LOOKAHEAD_SHIFT | vol_target | 20 | 7/8/5 | 0.40 | 75% |
| LOOKAHEAD_SHIFT | zscore_reversion | 20 | 19/0/1 | 2.18 | 95% |
| SAME_BAR_FILL | low_vol | 20 | 0/0/20 | 0.01 | 0% |
| SAME_BAR_FILL | ma_crossover | 20 | 0/0/20 | -0.01 | 5% |
| SAME_BAR_FILL | ml_logistic | 20 | 3/0/17 | 0.05 | 15% |
| SAME_BAR_FILL | ml_random_forest | 20 | 0/0/20 | -0.02 | 0% |
| SAME_BAR_FILL | ml_walk_forward | 20 | 1/0/19 | 0.11 | 5% |
| SAME_BAR_FILL | momentum | 20 | 0/0/20 | 0.01 | 0% |
| SAME_BAR_FILL | pairs_zscore | 20 | 0/0/20 | 0.02 | 0% |
| SAME_BAR_FILL | reversal | 20 | 0/1/19 | -0.06 | 5% |
| SAME_BAR_FILL | rsi_reversion | 20 | 1/0/19 | -0.10 | 15% |
| SAME_BAR_FILL | vol_target | 20 | 0/0/20 | 0.01 | 5% |
| SAME_BAR_FILL | zscore_reversion | 20 | 0/1/19 | -0.02 | 5% |
| SHUFFLED_CV | ml_logistic | 20 | 2/1/17 | 3.43 | 20% |
| SHUFFLED_CV | ml_random_forest | 20 | 7/0/13 | 7.87 | 35% |

Totals by flaw type (single-flaw pairs):

| flaw type | pairs | high | medium | low |
|---|---|---|---|---|
| COSTS_MISSING | 220 | 9 | 3 | 208 |
| FULL_SAMPLE_FIT | 120 | 5 | 0 | 115 |
| FWD_LABEL_OVERLAP | 60 | 1 | 0 | 59 |
| HINDSIGHT_UNIVERSE | 60 | 9 | 0 | 51 |
| IN_SAMPLE_REPORT | 160 | 2 | 122 | 36 |
| LOOKAHEAD_SHIFT | 200 | 114 | 25 | 61 |
| SAME_BAR_FILL | 220 | 5 | 2 | 213 |
| SHUFFLED_CV | 40 | 9 | 1 | 30 |
