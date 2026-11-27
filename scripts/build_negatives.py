"""Generate negative training notebooks (v7_negatives_plan.md Step 1).

Produces ~300 diverse code snippets that should receive verdict: clean.
- Part A: Code that does not trade (~200 snippets), trades=False
  - data_exploration (35)
  - return_statistics (35)
  - factor_analysis (35)
  - model_fit_no_trade (35)
  - portfolio_math (33)
  - data_engineering (33)
- Part B: Clean backtests unlike our templates (~100 snippets), trades=True
  - clean_backtest (100)

Validation gates:
- Line counts strictly within [30, 150].
- Executed via exec() with synthetic prices DataFrame to guarantee no runtime errors.
- Maximum Jaccard similarity across all 121 real test notebooks <= 0.3.
- Output saved to data/auditor/neg-v1/items.jsonl.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import os
import random
import re
import sys
from pathlib import Path

# Ensure numpy and pandas are present
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Jaccard and Normalization (Matching scripts/build_labelling_pack.py)
# -----------------------------------------------------------------------------

def _norm(lines: list[str]) -> set[str]:
    """Normalize code lines to compare Jaccard overlap."""
    return {
        re.sub(r"\s+", " ", ln.strip())
        for ln in lines
        if ln.strip() and not ln.strip().startswith("#") and len(ln.strip()) > 8
    }


def load_test_notebook_norms(html_dir: str | Path) -> dict[str, set[str]]:
    """Extract code cells from real labelling html notebooks."""
    html_files = sorted(glob.glob(os.path.join(str(html_dir), "*.html")))
    norms: dict[str, set[str]] = {}
    for hf in html_files:
        try:
            with open(hf, encoding="utf-8") as f:
                content = f.read()
            pres = re.findall(
                r"<div class=[\"']cell code[\"'].*?<pre>(.*?)</pre>",
                content,
                re.DOTALL,
            )
            raw_lines: list[str] = []
            for pre in pres:
                raw_lines.extend(html.unescape(pre).splitlines())
            norm_set = _norm(raw_lines)
            if norm_set:
                norms[os.path.basename(hf)] = norm_set
        except Exception as e:
            print(f"Warning: could not read {hf}: {e}", file=sys.stderr)
    return norms


def max_jaccard_to_test_set(code_lines: list[str], test_norms: dict[str, set[str]]) -> tuple[float, str]:
    """Compute highest Jaccard similarity against any test notebook."""
    snippet_norm = _norm(code_lines)
    if not snippet_norm:
        return 0.0, "none"
    best_j = 0.0
    best_nb = "none"
    for nb_name, test_set in test_norms.items():
        if not test_set:
            continue
        inter = len(snippet_norm & test_set)
        union = len(snippet_norm | test_set)
        j = inter / union if union > 0 else 0.0
        if j > best_j:
            best_j = j
            best_nb = nb_name
    return best_j, best_nb


# -----------------------------------------------------------------------------
# Synthetic Data and Subprocess Execution Check
# -----------------------------------------------------------------------------

def build_synthetic_prices() -> pd.DataFrame:
    """Build a rich synthetic dataset for execution validation."""
    dates = pd.date_range("2020-01-01", periods=300, freq="B")
    rng = np.random.RandomState(42)

    close_spy = 300.0 * np.exp(np.cumsum(rng.randn(len(dates)) * 0.008))
    open_spy = close_spy * (1.0 + rng.randn(len(dates)) * 0.003)
    high_spy = np.maximum(open_spy, close_spy) * (1.0 + np.abs(rng.randn(len(dates)) * 0.005))
    low_spy = np.minimum(open_spy, close_spy) * (1.0 - np.abs(rng.randn(len(dates)) * 0.005))
    vol_spy = rng.randint(40000000, 90000000, size=len(dates))

    data: dict[str, np.ndarray | pd.Series] = {
        "open": open_spy,
        "high": high_spy,
        "low": low_spy,
        "close": close_spy,
        "volume": vol_spy,
        "Open": open_spy,
        "High": high_spy,
        "Low": low_spy,
        "Close": close_spy,
        "Volume": vol_spy,
        "adj_close": close_spy,
        "Adj Close": close_spy,
    }

    universe = [
        "SPY", "QQQ", "IWM", "DIA", "XLF", "XLK", "XLE", "XLV", "XLI",
        "XLP", "XLU", "XLY", "XLC", "TLT", "GLD", "AGG", "VNQ", "DBC",
        "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ", "PG",
    ]
    for sym in universe:
        px = 100.0 * np.exp(np.cumsum(rng.randn(len(dates)) * 0.012))
        data[sym] = px

    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


def validate_snippet_exec(code: str, synthetic_df: pd.DataFrame) -> tuple[bool, str]:
    """Execute code in a protected environment to verify syntax and runtime safety."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.ioff()
    plt.close("all")

    try:
        import yfinance as yf
        has_yf = True
        old_download = yf.download
        yf.download = lambda *args, **kwargs: synthetic_df.copy()
    except ImportError:
        has_yf = False
        old_download = None

    old_read_csv = pd.read_csv
    def mock_read_csv(*args, **kwargs):
        try:
            return old_read_csv(*args, **kwargs)
        except Exception:
            return synthetic_df.copy()
    pd.read_csv = mock_read_csv

    old_to_parquet = getattr(pd.DataFrame, "to_parquet", None)
    old_to_csv = pd.DataFrame.to_csv
    pd.DataFrame.to_parquet = lambda self, *args, **kwargs: None
    pd.DataFrame.to_csv = lambda self, *args, **kwargs: None

    old_show = plt.show
    plt.show = lambda *args, **kwargs: None

    exec_scope = {
        "__builtins__": __builtins__,
        "pd": pd,
        "np": np,
        "prices": synthetic_df.copy(),
        "df": synthetic_df.copy(),
        "data": synthetic_df.copy(),
        "bars": synthetic_df.copy(),
        "plt": plt,
    }

    try:
        exec(code, exec_scope)
        return True, ""
    except Exception as e:
        return False, str(e)
    finally:
        if has_yf and old_download is not None:
            yf.download = old_download
        pd.read_csv = old_read_csv
        plt.show = old_show
        if old_to_parquet is not None:
            pd.DataFrame.to_parquet = old_to_parquet
        pd.DataFrame.to_csv = old_to_csv
        plt.close("all")


# -----------------------------------------------------------------------------
# Generators: Part A (Code that does not trade, trades=False)
# -----------------------------------------------------------------------------

def gen_data_exploration(rng: random.Random, idx: int) -> str:
    ticker = rng.choice(["SPY", "QQQ", "IWM", "XLF", "XLK", "DIA", "AAPL", "MSFT"])
    start_year = rng.choice([2018, 2019, 2020])
    end_year = rng.choice([2022, 2023, 2024])
    var_df = rng.choice(["df", "prices_df", "raw_bars", "market_data", "ohlcv"])
    col_close = rng.choice(["'close'", "'Close'"])
    ma_short = rng.choice([10, 20, 30])
    ma_long = rng.choice([50, 100, 200])

    comments_style = rng.choice(["dense", "clean", "stepwise"])
    h1 = "# Ingest market prices" if comments_style == "dense" else "# --- Step 1: Load prices ---"
    h2 = "# Inspect basic properties" if comments_style == "dense" else "# --- Step 2: Summary stats ---"
    h3 = "# Resample and aggregate" if comments_style == "dense" else "# --- Step 3: Resampling ---"
    h4 = "# Plot series distribution" if comments_style == "dense" else "# --- Step 4: Visual analysis ---"

    source_line = rng.choice([
        f"import yfinance as yf\n{var_df} = yf.download('{ticker}', start='{start_year}-01-01', end='{end_year}-12-31')",
        f"{var_df} = pd.read_csv('data/{ticker.lower()}_prices.csv', parse_dates=['Date'], index_col='Date')",
        f"# Using loaded prices directly\n{var_df} = prices[['open', 'high', 'low', 'close', 'volume']].copy()",
        f"{var_df} = prices.copy()\n{var_df}.index.name = 'Date'",
    ])

    code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

{h1}
{source_line}

{h2}
print("Shape of loaded dataset:", {var_df}.shape)
print("Data columns:", list({var_df}.columns))
print("Missing values per column:")
print({var_df}.isna().sum())

# Clean missing records if any
{var_df} = {var_df}.ffill().dropna()

# Compute summary statistics
summary = {var_df}.describe()
print("Descriptive statistics:")
print(summary)

# Calculate daily price ranges and daily returns
{var_df}['daily_range'] = ({var_df}['high'] - {var_df}['low']) / {var_df}[{col_close}]
{var_df}['pct_change'] = {var_df}[{col_close}].pct_change()

print("Average daily range:", {var_df}['daily_range'].mean() * 100, "%")
print("Skewness of daily returns:", {var_df}['pct_change'].skew())
print("Kurtosis of daily returns:", {var_df}['pct_change'].kurt())

{h3}
# Aggregate daily data into weekly bars
weekly_bars = {var_df}.resample('W-FRI').agg({{
    'open': 'first',
    'high': 'max',
    'low': 'min',
    'close': 'last',
    'volume': 'sum'
}}).dropna()

print("Weekly bars created:", len(weekly_bars))
print(weekly_bars.tail())

{h4}
# Compute rolling indicators for trend inspection
{var_df}['sma_{ma_short}'] = {var_df}[{col_close}].rolling(window={ma_short}).mean()
{var_df}['sma_{ma_long}'] = {var_df}[{col_close}].rolling(window={ma_long}).mean()
{var_df}['rolling_std'] = {var_df}[{col_close}].rolling(window={ma_short}).std()

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot({var_df}.index, {var_df}[{col_close}], label='Close Price', color='navy')
axes[0].plot({var_df}.index, {var_df}['sma_{ma_short}'], label=f'SMA {ma_short}', color='orange', alpha=0.8)
axes[0].plot({var_df}.index, {var_df}['sma_{ma_long}'], label=f'SMA {ma_long}', color='crimson', alpha=0.8)
axes[0].set_title(f'Exploratory Price & Moving Averages: {ticker}')
axes[0].legend(loc='upper left')
axes[0].grid(True, linestyle='--', alpha=0.5)

axes[1].bar({var_df}.index, {var_df}['volume'], color='gray', alpha=0.6, width=1.0)
axes[1].set_ylabel('Volume')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""
    return code


def gen_return_statistics(rng: random.Random, idx: int) -> str:
    assets = rng.choice([
        ["SPY", "QQQ", "IWM", "DIA"],
        ["XLF", "XLK", "XLE", "XLV", "XLI"],
        ["SPY", "TLT", "GLD", "AGG"],
        ["AAPL", "MSFT", "GOOGL", "AMZN"],
    ])
    var_ret = rng.choice(["rets", "daily_returns", "asset_returns", "p_rets"])
    risk_free = rng.choice([0.01, 0.02, 0.03])
    rf_daily = f"{risk_free} / 252.0"

    code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Define assets under study
symbols = {assets}
print("Analyzing historical return dynamics for:", symbols)

# Fetch or extract adjusted close prices
data = prices[symbols].copy() if all(s in prices.columns for s in symbols) else prices.copy()
if not all(s in data.columns for s in symbols):
    # Fallback to available price columns
    avail = [c for c in symbols if c in data.columns]
    data = data[avail] if avail else data[['open', 'high', 'low', 'close']]

# Compute simple and log returns
{var_ret} = data.pct_change().dropna()
log_returns = np.log(data / data.shift(1)).dropna()

# Compute annual statistics (252 trading days)
annual_mean = {var_ret}.mean() * 252
annual_vol = {var_ret}.std() * np.sqrt(252)
sharpe_ratios = (annual_mean - {risk_free}) / annual_vol

print("Annualized Return:")
print(annual_mean.round(4))
print("\\nAnnualized Volatility:")
print(annual_vol.round(4))
print("\\nUnadjusted Sharpe Ratios (rf={risk_free}):")
print(sharpe_ratios.round(3))

# Calculate Drawdowns for the first asset
primary = {var_ret}.columns[0]
cum_returns = (1.0 + {var_ret}[primary]).cumprod()
running_max = cum_returns.cummax()
drawdown = (cum_returns - running_max) / running_max
max_dd = drawdown.min()
print(f"\\nMax Drawdown for {{primary}}: {{max_dd:.2%}}")

# Historical Value at Risk (VaR 95%) and CVaR
var_95 = np.percentile({var_ret}[primary], 5)
cvar_95 = {var_ret}[primary][{var_ret}[primary] <= var_95].mean()
print(f"Daily Historical VaR (95%): {{var_95:.3%}}")
print(f"Daily Historical CVaR (95%): {{cvar_95:.3%}}")

# Cross-asset correlation and covariance
corr_matrix = {var_ret}.corr()
cov_matrix = {var_ret}.cov() * 252
print("\\nCorrelation Matrix:")
print(corr_matrix.round(3))

# Plot historical drawdown curve
plt.figure(figsize=(10, 5))
plt.plot(drawdown.index, drawdown, label=f'{{primary}} Drawdown', color='darkred')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.2)
plt.title(f'Underwater Drawdown Chart: {{primary}}')
plt.ylabel('Drawdown %')
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()
"""
    return code


def gen_factor_analysis(rng: random.Random, idx: int) -> str:
    factor_name = rng.choice(["momentum_12m", "rsi_14", "vol_ratio", "macd_diff"])
    fwd_days = rng.choice([1, 5, 10, 21])
    n_quantiles = rng.choice([3, 5])

    code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Factor evaluation script: compute signal, rank and analyze Information Coefficient (IC)
# Note: purely descriptive factor research, no orders or simulated trades.

symbols = ['SPY', 'QQQ', 'IWM', 'XLF', 'XLK', 'XLE', 'XLV']
df_close = prices[[s for s in symbols if s in prices.columns]].copy()
if df_close.empty or len(df_close.columns) < 2:
    df_close = prices[['open', 'high', 'low', 'close']].copy()

print("Calculating factor: {factor_name}")

# Compute technical/quantitative factor scores
if '{factor_name}' == 'momentum_12m':
    # 12-month momentum (skip most recent month to avoid 1-month reversal)
    factor = df_close.shift(21) / df_close.shift(min(len(df_close) - 1, 120)) - 1.0
elif '{factor_name}' == 'rsi_14':
    delta = df_close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    factor = 100.0 - (100.0 / (1.0 + rs))
else:
    # 20-day volatility relative to 60-day volatility
    vol20 = df_close.pct_change().rolling(20).std()
    vol60 = df_close.pct_change().rolling(60).std()
    factor = vol20 / (vol60 + 1e-9)

# Forward returns for predictive power measurement
forward_returns = df_close.pct_change({fwd_days}).shift(-{fwd_days})

# Align valid dates
valid_mask = factor.notna() & forward_returns.notna()
factor_aligned = factor[valid_mask]
fwd_aligned = forward_returns[valid_mask]

# Compute Information Coefficient (Spearman Rank Correlation per date or series)
ic_records = []
for dt in factor_aligned.index[::5]:
    f_row = factor_aligned.loc[dt]
    r_row = fwd_aligned.loc[dt]
    if len(f_row.dropna()) >= 3:
        corr, _ = stats.spearmanr(f_row.dropna(), r_row.dropna())
        if not np.isnan(corr):
            ic_records.append(corr)

if not ic_records:
    # Fallback single-series correlation
    s_corr, _ = stats.spearmanr(factor.iloc[:, 0].dropna(), forward_returns.iloc[:, 0].dropna())
    ic_records = [s_corr]

ic_series = pd.Series(ic_records)
mean_ic = ic_series.mean()
ic_std = ic_series.std() if len(ic_series) > 1 else 1.0
ic_ir = mean_ic / (ic_std + 1e-9)

print(f"Mean IC ({fwd_days}-day forward): {{mean_ic:.4f}}")
print(f"IC Standard Deviation: {{ic_std:.4f}}")
print(f"IC Information Ratio (IR): {{ic_ir:.3f}}")

# Group factor scores into quantiles to test monotonicity
flat_f = factor.values.flatten()
flat_r = forward_returns.values.flatten()
valid_pairs = ~np.isnan(flat_f) & ~np.isnan(flat_r)
f_clean = flat_f[valid_pairs]
r_clean = flat_r[valid_pairs]

if len(f_clean) > 20:
    q_labels = [f"Q{{k+1}}" for k in range({n_quantiles})]
    quantiles = pd.qcut(f_clean, q={n_quantiles}, labels=q_labels, duplicates='drop')
    q_perf = pd.Series(r_clean).groupby(quantiles, observed=False).mean()
    print("\\nAverage Forward Return by Factor Quantile:")
    print(q_perf)

    plt.figure(figsize=(7, 4))
    q_perf.plot(kind='bar', color='steelblue', edgecolor='black')
    plt.title(f'Factor Quantile Forward Returns ({factor_name})')
    plt.xlabel('Quantile')
    plt.ylabel(f'Mean {fwd_days}-Day Fwd Return')
    plt.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.show()
"""
    return code


def gen_model_fit_no_trade(rng: random.Random, idx: int) -> str:
    model_type = rng.choice(["capm_beta", "multi_factor_ols", "logistic_direction", "ar_model"])
    var_y = rng.choice(["y", "target", "ret_target", "dependent_var"])

    code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import classification_report, r2_score

# Statistical model fitting on market returns (descriptive, no strategy execution)
data = prices.copy()

if '{model_type}' == 'capm_beta':
    # Single-factor CAPM beta regression: asset on market index
    y_col = 'QQQ' if 'QQQ' in data.columns else 'close'
    x_col = 'SPY' if 'SPY' in data.columns else 'open'
    
    y_ret = data[y_col].pct_change().dropna()
    x_ret = data[x_col].pct_change().dropna()
    common_idx = y_ret.index.intersection(x_ret.index)
    
    X = x_ret.loc[common_idx].values.reshape(-1, 1)
    {var_y} = y_ret.loc[common_idx].values
    
    reg = LinearRegression()
    reg.fit(X, {var_y})
    beta = reg.coef_[0]
    alpha = reg.intercept_
    r2 = r2_score({var_y}, reg.predict(X))
    
    print(f"CAPM Regression of {{y_col}} on {{x_col}}:")
    print(f"Beta (Market Sensitivity): {{beta:.4f}}")
    print(f"Daily Alpha: {{alpha:.6f}} (Annualized: {{alpha * 252:.4f}})")
    print(f"R-squared: {{r2:.4f}}")

elif '{model_type}' == 'multi_factor_ols':
    # Regress equity returns against sector/macro ETF proxies
    target_sym = 'AAPL' if 'AAPL' in data.columns else 'close'
    factor_syms = [s for s in ['SPY', 'QQQ', 'XLF', 'TLT'] if s in data.columns]
    if not factor_syms:
        factor_syms = ['open', 'high', 'low']
        
    ret_df = data[[target_sym] + factor_syms].pct_change().dropna()
    {var_y} = ret_df[target_sym].values
    X = ret_df[factor_syms].values
    
    reg = LinearRegression()
    reg.fit(X, {var_y})
    print(f"Multi-Factor Regression for {{target_sym}}:")
    for sym, coef in zip(factor_syms, reg.coef_):
        print(f"  Loadings on {{sym}}: {{coef:.4f}}")
    print(f"  Intercept: {{reg.intercept_:.6f}}")
    print(f"  Model R2: {{r2_score({var_y}, reg.predict(X)):.4f}}")

else:
    # Logistic classification for next-day direction (strictly chronological split)
    close_px = data['close'] if 'close' in data.columns else data.iloc[:, 0]
    daily_ret = close_px.pct_change()
    
    # Feature construction: lagged returns and rolling volatility
    feat_df = pd.DataFrame(index=daily_ret.index)
    feat_df['lag1'] = daily_ret.shift(1)
    feat_df['lag2'] = daily_ret.shift(2)
    feat_df['vol10'] = daily_ret.rolling(10).std().shift(1)
    
    # Target: binary direction next day
    target_series = (daily_ret > 0).astype(int)
    
    combined = pd.concat([feat_df, target_series.rename('target')], axis=1).dropna()
    X = combined[['lag1', 'lag2', 'vol10']].values
    {var_y} = combined['target'].values
    
    # Chronological out-of-sample partition (NO random shuffle)
    train_size = int(len(X) * 0.70)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = {var_y}[:train_size], {var_y}[train_size:]
    
    clf = LogisticRegression()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    
    print("Directional Prediction Model Evaluation:")
    print("Training observations:", len(X_train), "Test observations:", len(X_test))
    print(classification_report(y_test, preds, digits=3))
"""
    return code


def gen_portfolio_math(rng: random.Random, idx: int) -> str:
    algo = rng.choice(["markowitz_tangency", "minimum_variance", "risk_parity_erc"])
    var_cov = rng.choice(["cov", "cov_matrix", "sigma"])

    code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Portfolio mathematics: compute asset weights for a single snapshot date
# Note: static allocation calculation; no time-series simulation or backtest returns.

tickers = ['SPY', 'TLT', 'GLD', 'IWM', 'VNQ']
available = [t for t in tickers if t in prices.columns]
if len(available) < 3:
    available = [c for c in prices.columns if c not in ['volume', 'Volume']][:4]

data = prices[available].copy()
returns = data.pct_change().dropna()

# Compute sample covariance matrix and annualized parameters
{var_cov} = returns.cov() * 252.0
mean_returns = returns.mean() * 252.0
n_assets = len(available)
ones = np.ones(n_assets)

print(f"Computing snapshot portfolio weights for {{n_assets}} assets: {{available}}")

if '{algo}' == 'minimum_variance':
    # Global Minimum Variance Portfolio: w = inv(cov) @ 1 / (1' @ inv(cov) @ 1)
    inv_cov = np.linalg.pinv({var_cov}.values)
    w_raw = inv_cov @ ones
    weights = w_raw / np.sum(w_raw)
    strategy_label = "Minimum Variance"

elif '{algo}' == 'risk_parity_erc':
    # Equal Risk Contribution / Inverse Volatility weighting
    vols = np.sqrt(np.diag({var_cov}.values))
    inv_vols = 1.0 / (vols + 1e-9)
    weights = inv_vols / np.sum(inv_vols)
    strategy_label = "Equal Risk Parity (Inverse Vol)"

else:
    # Tangency Portfolio (Sharpe Maximization with risk-free rate)
    rf = 0.02
    excess_mu = mean_returns.values - rf * ones
    inv_cov = np.linalg.pinv({var_cov}.values)
    w_unnorm = inv_cov @ excess_mu
    weights = w_unnorm / np.sum(np.abs(w_unnorm))
    strategy_label = "Markowitz Tangency"

# Format weights series
weights_series = pd.Series(weights, index=available).round(4)
print(f"\\nAllocated Weights ({{strategy_label}}):")
print(weights_series)

# Compute portfolio metrics at the snapshot
port_exp_return = float(weights @ mean_returns.values)
port_exp_vol = float(np.sqrt(weights @ {var_cov}.values @ weights))
sharpe = (port_exp_return - 0.02) / (port_exp_vol + 1e-9)

print(f"\\nExpected Portfolio Return (Annual): {{port_exp_return:.2%}}")
print(f"Expected Portfolio Volatility: {{port_exp_vol:.2%}}")
print(f"Implied Sharpe Ratio: {{sharpe:.3f}}")

# Marginal contribution to risk (MCR)
mcr = ({var_cov}.values @ weights) / (port_exp_vol + 1e-9)
pcr = weights * mcr / (port_exp_vol + 1e-9)
risk_contrib = pd.Series(pcr, index=available).round(4)
print("\\nPercentage Contribution to Risk:")
print(risk_contrib)

plt.figure(figsize=(8, 4))
weights_series.plot(kind='bar', color='teal', edgecolor='black')
plt.title(f'Snapshot Asset Allocation ({{strategy_label}})')
plt.ylabel('Target Weight')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
"""
    return code


def gen_data_engineering(rng: random.Random, idx: int) -> str:
    pipeline_type = rng.choice(["merge_multi_ticker", "split_adjust_pipeline", "data_hygiene_audit"])
    var_out = rng.choice(["clean_df", "dataset_out", "consolidated_bars", "sanitized_data"])

    code = f"""import numpy as np
import pandas as pd

# Data Engineering Pipeline: ingest, validate, align, and clean financial records
# Note: pure data engineering routine; exports clean tables, does not trade.

data = prices.copy()

if '{pipeline_type}' == 'merge_multi_ticker':
    # Simulating alignment and consolidation of disparate ticker feeds
    tickers = ['SPY', 'QQQ', 'XLF', 'IWM']
    available = [t for t in tickers if t in data.columns]
    if len(available) < 2:
        available = data.columns[:3]

    print("Consolidating market data feeds for:", available)
    
    # Extract independent feeds with simulated calendar gaps
    feeds = {{}}
    for t in available:
        s = data[t].dropna()
        # randomly simulate occasional missing tick
        drop_idx = s.sample(frac=0.02, random_state=42).index
        feeds[t] = s.drop(drop_idx)

    # Outer join to inspect alignment gaps
    merged = pd.DataFrame(feeds)
    print("Missing ticks count prior to alignment:")
    print(merged.isna().sum())

    # Forward fill calendar closures (up to 3 consecutive days for long weekends)
    {var_out} = merged.ffill(limit=3).bfill(limit=1)
    print("Post-alignment missing counts:")
    print({var_out}.isna().sum())

elif '{pipeline_type}' == 'split_adjust_pipeline':
    # Pipeline to compute split and dividend adjusted prices from raw corporate action events
    raw_df = pd.DataFrame(index=data.index)
    raw_df['raw_close'] = data['close'] if 'close' in data.columns else data.iloc[:, 0]
    raw_df['raw_open'] = data['open'] if 'open' in data.columns else data.iloc[:, 0]
    
    # Synthetic corporate actions
    raw_df['split_ratio'] = 1.0
    if len(raw_df) > 100:
        raw_df.iloc[75, raw_df.columns.get_loc('split_ratio')] = 2.0  # 2:1 split

    raw_df['dividend'] = 0.0
    if len(raw_df) > 150:
        raw_df.iloc[120, raw_df.columns.get_loc('dividend')] = 0.75  # quarterly div

    # Cumulative split factor
    cum_split = raw_df['split_ratio'].iloc[::-1].cumprod().iloc[::-1]
    raw_df['adj_close'] = raw_df['raw_close'] / cum_split
    raw_df['adj_open'] = raw_df['raw_open'] / cum_split
    
    {var_out} = raw_df[['raw_close', 'adj_close', 'raw_open', 'adj_open']].copy()
    print("Corporate actions adjusted successfully. Sample:")
    print({var_out}.iloc[70:80])

else:
    # OHLCV Data hygiene & outlier audit
    ohlcv = data[['open', 'high', 'low', 'close', 'volume']].copy()
    
    # Check logical pricing invariants
    bad_high = ohlcv['high'] < np.maximum(ohlcv['open'], ohlcv['close'])
    bad_low = ohlcv['low'] > np.minimum(ohlcv['open'], ohlcv['close'])
    neg_vol = ohlcv['volume'] < 0
    
    print(f"Invariants check: bad highs={{bad_high.sum()}}, bad lows={{bad_low.sum()}}, neg vol={{neg_vol.sum()}}")
    
    # Correct invalid high/low ticks
    ohlcv.loc[bad_high, 'high'] = np.maximum(ohlcv.loc[bad_high, 'open'], ohlcv.loc[bad_high, 'close']) * 1.001
    ohlcv.loc[bad_low, 'low'] = np.minimum(ohlcv.loc[bad_low, 'open'], ohlcv.loc[bad_low, 'close']) * 0.999
    
    # Filter spikes using rolling median filter
    roll_median = ohlcv['close'].rolling(10, min_periods=1).median()
    ratio = ohlcv['close'] / roll_median
    spikes = (ratio > 1.30) | (ratio < 0.70)
    print(f"Price anomalies detected: {{spikes.sum()}}")
    ohlcv.loc[spikes, 'close'] = roll_median.loc[spikes]
    
    {var_out} = ohlcv

# Export clean artifacts to storage
print("Writing sanitized records to parquet / csv storage...")
{var_out}.to_csv("clean_market_feed.csv")
{var_out}.to_parquet("clean_market_feed.parquet")
print("Data pipeline finished without errors.")
"""
    return code


# -----------------------------------------------------------------------------
# Generators: Part B (Clean Backtests unlike our templates, trades=True)
# -----------------------------------------------------------------------------

def gen_clean_backtest(rng: random.Random, idx: int) -> str:
    style = rng.choice([
        "vectorized_sma_etf",
        "vectorized_rsi_etf",
        "event_loop_tracker",
        "sector_momentum_rotation",
        "dual_momentum_fixed",
        "vol_targeted_trend",
    ])
    cost_bps = rng.choice([5.0, 7.5, 10.0])
    cost_rate = f"{cost_bps} / 10000.0"

    if style == "vectorized_sma_etf":
        ticker = rng.choice(["SPY", "QQQ", "IWM", "DIA"])
        fast = rng.choice([20, 50])
        slow = rng.choice([100, 200])
        code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Trend Following on Broad Index ETF ({ticker})
# Clean implementation: explicit cost deduction and strict 2-day shift on close-to-close returns.

ticker = '{ticker}'
df = prices[['open', 'high', 'low', 'close']].copy() if 'close' in prices.columns else prices.copy()
close = df['close'] if 'close' in df.columns else df.iloc[:, 0]

# Fixed parameters chosen in advance (no parameter grid search)
FAST_WINDOW = {fast}
SLOW_WINDOW = {slow}
COST_BPS = {cost_bps}

# Compute moving averages
fast_ma = close.rolling(window=FAST_WINDOW).mean()
slow_ma = close.rolling(window=SLOW_WINDOW).mean()

# Signal computed on day t close
raw_signal = (fast_ma > slow_ma).astype(float)

# Proper lag: close-to-close returns require 2-bar lag to avoid lookahead
# (Signal known at t close -> trade placed at t+1 close -> earns return from t+1 close to t+2 close)
position = raw_signal.shift(2).fillna(0.0)

# Compute daily asset return
asset_return = close.pct_change().fillna(0.0)

# Compute portfolio turnover and subtract trading costs
turnover = position.diff().abs().fillna(0.0)
cost = turnover * (COST_BPS / 10000.0)

# Net strategy returns
net_strategy_return = position * asset_return - cost

# Cumulative performance tracking
equity_curve = (1.0 + net_strategy_return).cumprod()
benchmark_curve = (1.0 + asset_return).cumprod()

# Compute summary statistics
ann_return = net_strategy_return.mean() * 252.0
ann_vol = net_strategy_return.std() * np.sqrt(252.0)
sharpe = (ann_return - 0.02) / (ann_vol + 1e-9)

dd = equity_curve / equity_curve.cummax() - 1.0
max_dd = dd.min()

print(f"=== Clean Backtest Results ({ticker}) ===")
print(f"Annualized Return: {{ann_return:.2%}}")
print(f"Annualized Volatility: {{ann_vol:.2%}}")
print(f"Sharpe Ratio: {{sharpe:.2f}}")
print(f"Max Drawdown: {{max_dd:.2%}}")
print(f"Total Transactions: {{(turnover > 0).sum()}}")

plt.figure(figsize=(10, 5))
plt.plot(equity_curve.index, equity_curve, label='Net Strategy (SMA)', color='blue')
plt.plot(benchmark_curve.index, benchmark_curve, label=f'Buy & Hold {{ticker}}', color='gray', linestyle='--')
plt.title(f'Equity Curve: {{ticker}} Trend Strategy (Net of {{COST_BPS}} bps costs)')
plt.xlabel('Date')
plt.ylabel('Growth of $1.00')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
        return code

    elif style == "vectorized_rsi_etf":
        ticker = rng.choice(["XLF", "XLK", "XLE", "XLV"])
        rsi_window = rng.choice([14, 21])
        code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Mean Reversion Strategy on Sector ETF ({ticker})
# Clean rules: lagged execution, trading friction included, fixed thresholds.

ticker = '{ticker}'
df = prices[['open', 'high', 'low', 'close']].copy() if 'close' in prices.columns else prices.copy()
close = df['close'] if 'close' in df.columns else df.iloc[:, 0]

RSI_PERIOD = {rsi_window}
OVERSOLD_THRESHOLD = 35.0
OVERBOUGHT_THRESHOLD = 65.0
TRANSACTION_FEE = {cost_rate}

# Calculate RSI indicator
delta = close.diff()
gain = delta.clip(lower=0).rolling(RSI_PERIOD).mean()
loss = (-delta.clip(upper=0)).rolling(RSI_PERIOD).mean()
rs = gain / (loss + 1e-9)
rsi = 100.0 - (100.0 / (1.0 + rs))

# Generate trading signals
signal = pd.Series(0.0, index=close.index)
signal[rsi < OVERSOLD_THRESHOLD] = 1.0
signal[rsi > OVERBOUGHT_THRESHOLD] = 0.0
# Forward fill position state between triggers
signal = signal.replace(0.0, np.nan).ffill().fillna(0.0)

# Lag position by 2 days for close-to-close execution
actual_position = signal.shift(2).fillna(0.0)

# Calculate daily asset return
returns = close.pct_change().fillna(0.0)

# Deduct transaction fees on each rebalance
turnover = actual_position.diff().abs().fillna(0.0)
fees = turnover * TRANSACTION_FEE

# Net daily return
net_ret = actual_position * returns - fees
cum_pnl = (1.0 + net_ret).cumprod()

# Evaluate strategy
tot_ret = cum_pnl.iloc[-1] - 1.0
ann_sharpe = (net_ret.mean() * 252.0) / (net_ret.std() * np.sqrt(252.0) + 1e-9)

print(f"RSI Mean Reversion Backtest for {{ticker}}:")
print(f"Total Cumulative Return: {{tot_ret:.2%}}")
print(f"Annualized Sharpe Ratio: {{ann_sharpe:.3f}}")
print(f"Trading Frequency (rebalances): {{(turnover > 0).sum()}}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1.plot(cum_pnl.index, cum_pnl, color='darkgreen', label='Strategy Net Equity')
ax1.set_ylabel('Portfolio Value')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

ax2.plot(rsi.index, rsi, color='purple', label='RSI (14)')
ax2.axhline(OVERSOLD_THRESHOLD, color='green', linestyle=':', label='Buy (<35)')
ax2.axhline(OVERBOUGHT_THRESHOLD, color='red', linestyle=':', label='Sell (>65)')
ax2.set_ylabel('RSI Level')
ax2.legend(loc='upper left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
"""
        return code

    elif style == "event_loop_tracker":
        ticker = rng.choice(["SPY", "QQQ"])
        code = f"""import numpy as np
import pandas as pd

# Event-driven backtester with bar-by-bar execution loop
# Orders placed at bar close t-1 are executed at bar t Open price with broker commission.

ticker = '{ticker}'
df = prices[['open', 'high', 'low', 'close', 'volume']].copy() if 'open' in prices.columns else prices.copy()

INITIAL_CAPITAL = 100000.0
COMMISSION_PER_TRADE = 1.50   # Flat ticket fee per order
SLIPPAGE_BPS = 0.0005          # 5 bps execution friction

cash = INITIAL_CAPITAL
shares = 0
portfolio_history = []
trade_log = []

# Precompute indicators up to index i-1 to prevent lookahead
rolling_high = df['high'].rolling(20).max()
rolling_low = df['low'].rolling(20).min()

for i in range(25, len(df)):
    current_date = df.index[i]
    today_open = df['open'].iloc[i]
    today_close = df['close'].iloc[i]
    
    # Yesterday's finalized indicators (bar i-1)
    prev_close = df['close'].iloc[i-1]
    breakout_high = rolling_high.iloc[i-1]
    breakout_low = rolling_low.iloc[i-1]
    
    # Trading logic: Donchian 20-day channel breakout
    if shares == 0 and prev_close >= breakout_high:
        # Buy signal: enter at today's open price + slippage
        exec_price = today_open * (1.0 + SLIPPAGE_BPS)
        alloc_cash = cash * 0.95
        buy_shares = int(alloc_cash // exec_price)
        if buy_shares > 0:
            cost = buy_shares * exec_price + COMMISSION_PER_TRADE
            cash -= cost
            shares += buy_shares
            trade_log.append(('BUY', current_date, buy_shares, exec_price))
            
    elif shares > 0 and prev_close <= breakout_low:
        # Exit signal: sell at today's open price - slippage
        exec_price = today_open * (1.0 - SLIPPAGE_BPS)
        proceeds = shares * exec_price - COMMISSION_PER_TRADE
        cash += proceeds
        trade_log.append(('SELL', current_date, shares, exec_price))
        shares = 0

    # Mark to market at end of day
    total_val = cash + shares * today_close
    portfolio_history.append((current_date, total_val))

perf_df = pd.DataFrame(portfolio_history, columns=['Date', 'PortfolioValue']).set_index('Date')
perf_df['DailyReturn'] = perf_df['PortfolioValue'].pct_change().fillna(0.0)

total_pnl = (perf_df['PortfolioValue'].iloc[-1] / INITIAL_CAPITAL) - 1.0
vol = perf_df['DailyReturn'].std() * np.sqrt(252.0)
sharpe = (perf_df['DailyReturn'].mean() * 252.0) / (vol + 1e-9)

print(f"Event Loop Backtest Finished ({ticker}):")
print(f"Starting Capital: ${{INITIAL_CAPITAL:,.2f}}")
print(f"Final Value: ${{perf_df['PortfolioValue'].iloc[-1]:,.2f}}")
print(f"Net Total P&L: {{total_pnl:.2%}}")
print(f"Annualized Sharpe: {{sharpe:.3f}}")
print(f"Total Completed Trades: {{len(trade_log)}}")
"""
        return code

    elif style == "sector_momentum_rotation":
        code = f"""import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Sector Rotation: Monthly Cross-Sectional Momentum on 9 Sector ETFs
# Rules: Rank on month-end close, hold top 3 equal-weighted next month, deduct turnover friction.

sector_universe = ['XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLP', 'XLU', 'XLY', 'XLC']
avail = [s for s in sector_universe if s in prices.columns]
if len(avail) < 4:
    avail = [c for c in prices.columns if c not in ['volume', 'Volume']][:6]

data = prices[avail].copy()
daily_rets = data.pct_change().fillna(0.0)

# Resample to monthly closes
monthly_closes = data.resample('ME').last()
lookback_months = 6
TOP_K = min(3, len(avail))
FEE_RATE = {cost_rate}

# Compute 6-month trailing performance at each month end
monthly_perf = monthly_closes.pct_change(lookback_months)

# Generate target portfolio weights at month ends
weights_monthly = pd.DataFrame(0.0, index=monthly_closes.index, columns=avail)
for dt in monthly_perf.index[lookback_months:]:
    row = monthly_perf.loc[dt].dropna()
    if len(row) >= TOP_K:
        top_assets = row.nlargest(TOP_K).index
        weights_monthly.loc[dt, top_assets] = 1.0 / TOP_K

# Rebalance lag: weights determined at month-end t apply to month t+1 trading days
daily_weights = weights_monthly.reindex(data.index).ffill().shift(1).fillna(0.0)

# Compute daily turnover when weights shift
weight_diff = daily_weights.diff().abs().sum(axis=1).fillna(0.0)
costs = weight_diff * FEE_RATE

# Net portfolio returns
gross_portfolio_ret = (daily_weights * daily_rets).sum(axis=1)
net_portfolio_ret = gross_portfolio_ret - costs

# Cumulative equity curve
equity = (1.0 + net_portfolio_ret).cumprod()
bmark = (1.0 + daily_rets.mean(axis=1)).cumprod()

print("Sector Rotation Backtest Summary:")
print(f"Annualized Return: {{net_portfolio_ret.mean() * 252.0:.2%}}")
print(f"Annualized Vol: {{net_portfolio_ret.std() * np.sqrt(252.0):.2%}}")
print(f"Total Turnover Paid: {{costs.sum():.4f}}")
print(f"Ending Equity: {{equity.iloc[-1]:.3f}}")

plt.figure(figsize=(9, 5))
plt.plot(equity.index, equity, label='Sector Momentum (Top 3 Net)', color='navy')
plt.plot(bmark.index, bmark, label='Equal Weight Benchmark', color='gray', linestyle='--')
plt.title(f'Sector Rotation: Net of {cost_bps} bps Rebalance Friction')
plt.xlabel('Date')
plt.ylabel('NAV')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
        return code

    elif style == "dual_momentum_fixed":
        code = f"""import numpy as np
import pandas as pd

# Dual Momentum Strategy (Equities vs Long Treasuries)
# Fixed rule: Invest in SPY if 12-month return > 0 and SPY > TLT, else hold TLT.
# Lagged monthly rebalance, turnover cost subtracted.

assets = ['SPY', 'TLT', 'AGG']
data = prices[[a for a in assets if a in prices.columns]].copy()
if len(data.columns) < 2:
    data = prices.iloc[:, :3].copy()

eq_col = data.columns[0]
bond_col = data.columns[1]

# Monthly evaluation
monthly_prices = data.resample('ME').last()
lookback = 12

eq_mom = monthly_prices[eq_col].pct_change(lookback)
bond_mom = monthly_prices[bond_col].pct_change(lookback)

alloc_monthly = pd.DataFrame(0.0, index=monthly_prices.index, columns=[eq_col, bond_col])
for dt in monthly_prices.index[lookback:]:
    s_ret = eq_mom.loc[dt]
    b_ret = bond_mom.loc[dt]
    if s_ret > 0 and s_ret > b_ret:
        alloc_monthly.loc[dt, eq_col] = 1.0
    else:
        alloc_monthly.loc[dt, bond_col] = 1.0

# Shift allocation by 1 day into daily index to prevent execution lookahead
daily_alloc = alloc_monthly.reindex(data.index).ffill().shift(1).fillna(0.0)

daily_rets = data[[eq_col, bond_col]].pct_change().fillna(0.0)
turnover = daily_alloc.diff().abs().sum(axis=1).fillna(0.0)
rebalance_cost = turnover * ({cost_rate})

gross_ret = (daily_alloc * daily_rets).sum(axis=1)
net_ret = gross_ret - rebalance_cost

cum_growth = (1.0 + net_ret).cumprod()
max_dd = (cum_growth / cum_growth.cummax() - 1.0).min()

print("Dual Momentum Performance:")
print(f"Annualized Net Return: {{net_ret.mean() * 252.0:.2%}}")
print(f"Annualized Volatility: {{net_ret.std() * np.sqrt(252.0):.2%}}")
print(f"Max Drawdown: {{max_dd:.2%}}")
print(f"Rebalances Executed: {{(turnover > 0).sum()}}")
"""
        return code

    else:  # vol_targeted_trend
        ticker = rng.choice(["SPY", "QQQ"])
        code = f"""import numpy as np
import pandas as pd

# Volatility-Targeted Trend Strategy on Index ETF ({ticker})
# Position scaled inversely by 20-day realized volatility, capped at 1.0.
# 2-day lag on close-to-close returns; turnover costs subtracted.

ticker = '{ticker}'
df = prices[['close']].copy() if 'close' in prices.columns else prices.iloc[:, :1].copy()
close = df.iloc[:, 0]

TARGET_VOL = 0.12        # 12% target annualized volatility
COST_PER_TURNOVER = {cost_rate}

# Indicators computed on historical bars
daily_ret = close.pct_change().fillna(0.0)
realized_vol = daily_ret.rolling(20).std() * np.sqrt(252.0)
trend_ma = close.rolling(100).mean()

# Raw target weight: inverse vol scaling with trend filter
raw_weight = pd.Series(0.0, index=close.index)
trend_ok = close > trend_ma
scale = TARGET_VOL / (realized_vol + 1e-9)
scale = scale.clip(upper=1.0)
raw_weight[trend_ok] = scale[trend_ok]

# Strictly lag position by 2 bars for close-to-close returns
position = raw_weight.shift(2).fillna(0.0)

# Calculate trading turnover and net returns
turnover = position.diff().abs().fillna(0.0)
costs = turnover * COST_PER_TURNOVER
net_strategy_return = position * daily_ret - costs

cum_nav = (1.0 + net_strategy_return).cumprod()
realized_ann_vol = net_strategy_return.std() * np.sqrt(252.0)
sharpe = (net_strategy_return.mean() * 252.0) / (realized_ann_vol + 1e-9)

print(f"Vol-Targeted Strategy Summary ({ticker}):")
print(f"Target Volatility: {{TARGET_VOL:.1%}}")
print(f"Realized Strategy Volatility: {{realized_ann_vol:.1%}}")
print(f"Strategy Sharpe Ratio: {{sharpe:.3f}}")
print(f"Cumulative P&L: {{(cum_nav.iloc[-1] - 1.0):.2%}}")
"""
        return code


# -----------------------------------------------------------------------------
# Main Generation Orchestrator
# -----------------------------------------------------------------------------

def build_all_negatives(seed: int = 42, test_norms: dict[str, set[str]] | None = None) -> list[dict]:
    rng = random.Random(seed)
    synthetic_df = build_synthetic_prices()

    # Part A: Non-trading snippets (~206 total)
    counts_a = {
        "data_exploration": (35, gen_data_exploration, False),
        "return_statistics": (35, gen_return_statistics, False),
        "factor_analysis": (35, gen_factor_analysis, False),
        "model_fit_no_trade": (35, gen_model_fit_no_trade, False),
        "portfolio_math": (33, gen_portfolio_math, False),
        "data_engineering": (33, gen_data_engineering, False),
    }

    # Part B: Clean backtests (100 total)
    counts_b = {
        "clean_backtest": (100, gen_clean_backtest, True),
    }

    all_specs = {**counts_a, **counts_b}
    items: list[dict] = []

    for kind, (n_needed, generator_fn, trades) in all_specs.items():
        print(f"Generating {n_needed} snippets for kind='{kind}' (trades={trades})...")
        count = 0
        attempts = 0
        max_attempts = n_needed * 10

        while count < n_needed and attempts < max_attempts:
            attempts += 1
            code = generator_fn(rng, count)
            lines = code.splitlines()

            # Gate 1: Line count constraint [30, 150]
            if len(lines) < 30 or len(lines) > 150:
                continue

            # Gate 2: Execution validation (no crashes)
            ok, err = validate_snippet_exec(code, synthetic_df)
            if not ok:
                print(f"  [Attempt {attempts}] Execution failed for {kind}:{count}: {err}")
                continue

            # Gate 3: Jaccard similarity <= 0.3 against all 121 real test notebooks
            if test_norms:
                best_j, best_nb = max_jaccard_to_test_set(lines, test_norms)
                if best_j > 0.30:
                    print(f"  [Attempt {attempts}] High Jaccard {best_j:.3f} to {best_nb}, dropping")
                    continue

            item_id = f"neg:{kind}:{count}"
            items.append({
                "id": item_id,
                "kind": kind,
                "trades": trades,
                "code": code,
                "printed": "",
            })
            count += 1

        if count < n_needed:
            raise RuntimeError(f"Could only generate {count}/{n_needed} items for kind {kind}")

    return items


def main():
    parser = argparse.ArgumentParser(description="Generate negative notebooks for v7")
    parser.add_argument("--out", type=str, default="data/auditor/neg-v1", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed")
    parser.add_argument("--test-htmls", type=str, default="data/real/labelling/notebooks",
                        help="Path to real labelling notebook HTML files for Jaccard distance check")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "items.jsonl"

    print(f"Loading test notebook signatures from: {args.test_htmls}")
    test_norms = load_test_notebook_norms(args.test_htmls)
    print(f"Loaded {len(test_norms)} test notebooks for similarity gating.")

    print(f"Starting generation with seed {args.seed}...")
    items = build_all_negatives(seed=args.seed, test_norms=test_norms)

    # Validation and summary
    print("\n--- Summary of Generated Negative Snippets ---")
    kind_counts: dict[str, int] = {}
    line_counts: list[int] = []
    max_jaccard_overall = 0.0

    for item in items:
        k = item["kind"]
        kind_counts[k] = kind_counts.get(k, 0) + 1
        lines = item["code"].splitlines()
        line_counts.append(len(lines))
        j, _ = max_jaccard_to_test_set(lines, test_norms)
        if j > max_jaccard_overall:
            max_jaccard_overall = j

    for k, cnt in kind_counts.items():
        trades_flag = "trades=True" if k == "clean_backtest" else "trades=False"
        print(f"  {k:22s}: {cnt:3d} snippets ({trades_flag})")
    print(f"Total snippets generated: {len(items)}")
    print(f"Line count min/avg/max: {min(line_counts)} / {sum(line_counts)/len(line_counts):.1f} / {max(line_counts)}")
    print(f"Max Jaccard similarity to any real test notebook: {max_jaccard_overall:.4f} (gate <= 0.30)")

    # Save to jsonl
    print(f"\nWriting items to {out_file}...")
    with open(out_file, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")

    print(f"Finished successfully! Saved {len(items)} items to {out_file}")


if __name__ == "__main__":
    main()
