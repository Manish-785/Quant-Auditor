"""Cost-model sensitivity table (paper): does the COSTS_MISSING severity change when the spread
estimate is halved or doubled? Fees come from official schedules and are added unscaled. Runs
clean template instances, plus fast 1-day reversal strategies (the regime where costs matter),
on real prices.

    python scripts/cost_sensitivity.py [--seeds 10]

Writes report/tables/cost_sensitivity.csv and .md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from auditor.costs.sensitivity import sensitivity_row  # noqa: E402
from auditor.engine import backtest  # noqa: E402
from auditor.templates import TEMPLATES  # noqa: E402
from auditor.templates.base import random_period, slice_prices  # noqa: E402
from auditor.universe import ETF_UNIVERSES, load_universe_prices  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "report" / "tables"


def reversal_strategy(prices: pd.DataFrame, tickers, start, end, k) -> pd.DataFrame:
    """Daily cross-sectional reversal: long the k worst, short the k best of today (decided at
    the close, filled next open by the caller's fill setting)."""
    close = prices["close"].unstack()[list(tickers)].loc[start:end]
    r = close / close.shift(1) - 1
    rank = r.rank(axis=1)
    n = rank.notna().sum(axis=1)
    w = (rank <= k).astype(float) - (rank > n.values[:, None] - k).astype(float)
    return (w / k).where(r.notna(), 0.0).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    prices = load_universe_prices()
    rows = []
    for name, t in TEMPLATES.items():
        for seed in range(args.seeds):
            inst = t.sample(seed)
            r = inst.run(prices, cost_model="none")  # $100,000 account (template default)
            traded = prices[prices.index.get_level_values("ticker").isin(r.weights.columns)]
            rows.append({"strategy": name, "seed": seed, **sensitivity_row(r, traded)})
    rng = np.random.default_rng(0)
    for seed in range(args.seeds):
        uni = sorted(ETF_UNIVERSES)[seed % len(ETF_UNIVERSES)]
        tickers = ETF_UNIVERSES[uni]
        start, end = random_period(rng, 6, "2005-01-01", "2025-12-31")
        w = reversal_strategy(prices, tickers, start, end, k=2)
        px = slice_prices(prices, tickers, start, end)
        r = backtest(w, px, fill="next_open", initial_capital=100_000.0)
        traded = prices[prices.index.get_level_values("ticker").isin(tickers)]
        rows.append(
            {"strategy": f"reversal_1d ({uni})", "seed": seed, **sensitivity_row(r, traded)}
        )
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cost_sensitivity.csv", index=False)

    df["family"] = df["strategy"].str.replace(r" \(.*\)", "", regex=True)
    head = ["strategy", "n", "median break-even (bps)", "median spread range (bps/side)",
            "median fees (bps/side)", "high/medium/low at x1",
            "label changes at x0.5 or x2"]  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for fam, x in df.groupby("family"):
        counts = "/".join(
            str(int((x["severity_x1"] == s).sum())) for s in ("high", "medium", "low")
        )
        cells = [
            fam,
            str(len(x)),
            f"{x.break_even_bps.median():.1f}",
            f"{x.spread_low_bps.median():.2f}-{x.spread_high_bps.median():.2f}",
            f"{x.fee_bps.median():.2f}",
            counts,
            f"{x.flips.mean():.0%}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    md = (
        "# Cost-model sensitivity\n\n"
        "COSTS_MISSING severity (the design notes 5.2) recomputed with the spread estimate x0.5 and "
        "x2; fees (fees-v2026.10: SEC Section 31, FINRA TAF, IBKR Pro Fixed) added unscaled. "
        "Clean template instances and 1-day reversal strategies on real prices, $100,000 "
        f"account, {args.seeds} instances each.\n\n"
        + "\n".join(lines)
        + f"\n\nOverall: {df['flips'].mean():.0%} of {len(df)} strategies change label.\n"
    )
    (OUT / "cost_sensitivity.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
