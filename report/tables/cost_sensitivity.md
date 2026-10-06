# Cost-model sensitivity

COSTS_MISSING severity (context.md 5.2) recomputed with the spread estimate x0.5 and x2; fees (fees-v2026.10: SEC Section 31, FINRA TAF, IBKR Pro Fixed) added unscaled. Clean template instances and 1-day reversal strategies on real prices, $100,000 account, 10 instances each.

| strategy | n | median break-even (bps) | median spread range (bps/side) | median fees (bps/side) | high/medium/low at x1 | label changes at x0.5 or x2 |
|---|---|---|---|---|---|---|
| low_vol | 10 | 196.1 | 0.25-0.91 | 1.31 | 0/0/10 | 0% |
| ma_crossover | 10 | 106.6 | 0.21-0.64 | 0.77 | 1/0/9 | 0% |
| ml_logistic | 10 | 10.4 | 0.05-0.45 | 0.69 | 3/0/7 | 0% |
| ml_random_forest | 10 | 0.4 | 0.06-0.45 | 0.69 | 6/0/4 | 0% |
| momentum | 10 | 167.4 | 0.28-0.99 | 1.50 | 0/0/10 | 0% |
| pairs_zscore | 10 | 12.3 | 0.38-0.94 | 4.22 | 5/0/5 | 0% |
| reversal_1d | 10 | 1.2 | 0.22-0.80 | 0.88 | 6/2/2 | 30% |
| rsi_reversion | 10 | 22.8 | 0.21-0.55 | 0.95 | 1/0/9 | 0% |
| vol_target | 10 | 171.8 | 0.15-0.44 | 3.05 | 0/0/10 | 0% |

Overall: 3% of 90 strategies change label.
