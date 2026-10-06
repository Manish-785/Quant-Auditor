"""Download daily prices for every ticker in auditor/universe.py (run once, on a machine that
can reach Yahoo Finance). Writes data/cache/prices/universe-v1.parquet + a .json sidecar.

    python scripts/download_prices.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.data import load_prices  # noqa: E402
from auditor.universe import ALL_TICKERS, DATA_END, DATA_START, UNIVERSE_PATH  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    end_exclusive = (pd.Timestamp(DATA_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    prices = load_prices(ALL_TICKERS, DATA_START, end_exclusive, cache_dir=None)
    UNIVERSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(UNIVERSE_PATH)
    meta = {k: v for k, v in prices.attrs.items()}
    UNIVERSE_PATH.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))

    first = prices.reset_index().groupby("ticker")["date"].min()
    late = first[first > pd.Timestamp(DATA_START) + pd.Timedelta(days=30)]
    print(
        f"saved {len(prices):,} rows, {prices.index.get_level_values('ticker').nunique()} "
        f"tickers -> {UNIVERSE_PATH}"
    )
    print(f"missing tickers: {meta.get('missing_tickers')}")
    print(f"dropped rows: {meta.get('dropped_rows')}")
    print("tickers starting late (expected for some hindsight names):")
    print(late.dt.date.to_string() if len(late) else "  none")


if __name__ == "__main__":
    main()
