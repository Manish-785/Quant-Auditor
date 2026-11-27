# Pipeline experiment: extraction errors -> backtest results

29 companies (the extractor never trained on them), annual quality_roe / profitability, 2013-2025, 20 settings each. Differences are against the same setting on the gold table (an error-free extractor). Injected rates apply to the facts the strategies read.

| condition | runs | mean Sharpe | mean dSharpe | mean abs dSharpe [95% CI] | abs dSharpe > 0.1 | holdings distance |
|---|---|---|---|---|---|---|
| gold | 40 | 0.636 | 0.0 | 0.0 [0.0, 0.0] | 0% | 0.0 |
| extractor | 40 | 0.567 | -0.069 | 0.069 [0.047, 0.09] | 45% | 0.049 |
| xbrl | 40 | 0.559 | -0.077 | 0.094 [0.071, 0.116] | 38% | 0.308 |
| inj/mix/0.01 | 120 | 0.629 | -0.007 | 0.013 [0.011, 0.017] | 0% | 0.021 |
| inj/mix/0.02 | 120 | 0.633 | -0.003 | 0.017 [0.014, 0.02] | 0% | 0.029 |
| inj/mix/0.05 | 120 | 0.624 | -0.012 | 0.038 [0.034, 0.043] | 1% | 0.078 |
| inj/mix/0.1 | 120 | 0.626 | -0.01 | 0.072 [0.062, 0.082] | 22% | 0.148 |
| inj/mix/0.2 | 120 | 0.58 | -0.056 | 0.07 [0.061, 0.081] | 25% | 0.229 |
| inj/mix/0.5 | 120 | 0.502 | -0.134 | 0.144 [0.122, 0.17] | 47% | 0.431 |
| inj/scale/0.1 | 120 | 0.593 | -0.043 | 0.075 [0.065, 0.088] | 31% | 0.238 |
| inj/sign/0.1 | 120 | 0.634 | -0.001 | 0.079 [0.069, 0.09] | 32% | 0.234 |
| inj/value/0.1 | 120 | 0.633 | -0.003 | 0.037 [0.033, 0.042] | 2% | 0.071 |
| inj/missing/0.1 | 120 | 0.645 | 0.009 | 0.03 [0.027, 0.033] | 0% | 0.074 |

Fact-level differences from gold (concepts the strategies read):

```
{
 "extractor": {
  "gold_facts": 2376,
  "missing": 17,
  "extra": 78,
  "matched": 2359,
  "wrong_value": 40,
  "wrong_sign_only": 0,
  "scale_off_1000": 0,
  "error_rate": 0.024
 },
 "xbrl": {
  "gold_facts": 2376,
  "missing": 18,
  "extra": 502,
  "matched": 2358,
  "wrong_value": 5,
  "wrong_sign_only": 0,
  "scale_off_1000": 0,
  "error_rate": 0.0097
 }
}
```
