# Cost-model sensitivity

COSTS_MISSING severity (the design notes 5.2) recomputed with the spread estimate x0.5 and x2; fees (fees-v2026.10: SEC Section 31, FINRA TAF, IBKR Pro Fixed) added unscaled. Clean template instances and 1-day reversal strategies on real prices, $100,000 account, 10 instances each.

| strategy | n | median break-even (bps) | median spread range (bps/side) | median fees (bps/side) | high/medium/low at x1 | label changes at x0.5 or x2 |
|---|---|---|---|---|---|---|
| low_vol | 10 | 144.0 | 0.27-0.86 | 1.22 | 0/0/10 | 0% |
| ma_crossover | 10 | 117.6 | 0.21-0.64 | 0.77 | 0/0/10 | 0% |
| ml_logistic | 10 | 13.5 | 0.05-0.46 | 0.69 | 0/0/10 | 0% |
| ml_random_forest | 10 | 8.3 | 0.05-0.46 | 0.69 | 0/0/10 | 0% |
| ml_walk_forward | 10 | 19.9 | 0.09-0.47 | 0.74 | 0/0/10 | 0% |
| momentum | 10 | 129.6 | 0.34-1.03 | 1.45 | 0/0/10 | 0% |
| pairs_zscore | 10 | 13.0 | 0.39-0.93 | 3.60 | 2/0/8 | 0% |
| reversal | 10 | 2.7 | 0.37-1.04 | 1.45 | 3/0/7 | 30% |
| reversal_1d | 10 | 1.2 | 0.22-0.80 | 0.88 | 6/2/2 | 30% |
| rsi_reversion | 10 | 32.4 | 0.21-0.55 | 0.95 | 0/0/10 | 0% |
| vol_target | 10 | 175.5 | 0.15-0.43 | 2.56 | 0/0/10 | 0% |
| zscore_reversion | 10 | 33.4 | 0.11-0.49 | 0.70 | 0/0/10 | 0% |

Overall: 5% of 120 strategies change label.
