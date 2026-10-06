# Cost-model sensitivity

COSTS_MISSING severity (context.md 5.2) recomputed with every cost x0.5 and x2. Spread model v1 only (no fees yet). Clean template instances and 1-day reversal strategies on real prices, 10 instances each.

| strategy | n | median break-even (bps) | median cost range (bps/side) | high/medium/low at x1 | label changes at x0.5 or x2 |
|---|---|---|---|---|---|
| low_vol | 10 | 196.1 | 0.25-0.91 | 0/0/10 | 0% |
| ma_crossover | 10 | 106.6 | 0.21-0.64 | 1/0/9 | 0% |
| ml_logistic | 10 | 10.4 | 0.05-0.45 | 3/0/7 | 0% |
| ml_random_forest | 10 | 0.4 | 0.06-0.45 | 4/1/5 | 20% |
| momentum | 10 | 167.4 | 0.28-0.99 | 0/0/10 | 0% |
| pairs_zscore | 10 | 12.3 | 0.38-0.94 | 4/0/6 | 10% |
| reversal_1d | 10 | 1.2 | 0.22-0.80 | 0/4/6 | 60% |
| rsi_reversion | 10 | 22.8 | 0.21-0.55 | 1/0/9 | 0% |
| vol_target | 10 | 171.8 | 0.15-0.44 | 0/0/10 | 0% |

Overall: 10% of 90 strategies change label.
