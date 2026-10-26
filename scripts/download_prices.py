"""Download daily prices (run once, on a machine that can reach Yahoo Finance).

    python scripts/download_prices.py                 # the template universe (auditor/universe.py)
    python scripts/download_prices.py --fundamentals  # the ~250 companies of the fundamentals table
    python scripts/download_prices.py --tickers AAPL MSFT --out data/cache/prices/extra.parquet

Default: every ticker in ``auditor/universe.py`` into ``data/cache/prices/universe-v1.parquet``.
``--fundamentals``: the tickers of ``data/fundamentals/fundamentals_xbrl.csv.gz`` into
``data/cache/prices/fundamentals-v1.parquet`` (``auditor/fundamentals.py``), 2009-2025.
Each file gets a ``.json`` sidecar (source, download time, missing tickers). Tickers are
downloaded in batches of ``--batch`` (Yahoo drops some symbols in very large requests);
a batch is retried once if it comes back with missing symbols.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.data import load_prices  # noqa: E402
from auditor.universe import ALL_TICKERS, DATA_END, DATA_START, UNIVERSE_PATH  # noqa: E402


def _merge(total, part):
    """Add a per-batch count (a number, or a ``{ticker: count}`` dict) to the running total."""
    if isinstance(part, dict):
        total = dict(total) if isinstance(total, dict) else {}
        for k, v in part.items():
            total[k] = total.get(k, 0) + v
        return total
    if isinstance(total, dict):
        return total
    return total + (int(part) if part else 0)


def download(tickers: list[str], start: str, end_exclusive: str, batch: int) -> pd.DataFrame:
    frames, base = [], {}
    meta = {"missing_tickers": [], "dropped_rows": {}, "ohlc_widened": {}}
    for i in range(0, len(tickers), batch):
        part = tickers[i : i + batch]
        prices = load_prices(part, start, end_exclusive, cache_dir=None)
        missing = prices.attrs.get("missing_tickers") or []
        counts = [prices.attrs]
        if missing:  # one retry for the symbols Yahoo dropped
            logging.info("retrying %s", missing)
            again = load_prices(missing, start, end_exclusive, cache_dir=None)
            got = sorted(set(again.index.get_level_values("ticker")))
            if got:
                prices = pd.concat([prices, again])
                counts.append(again.attrs)
            missing = sorted(set(missing) - set(got))
        meta["missing_tickers"] += missing
        for attrs in counts:
            for key in ("dropped_rows", "ohlc_widened"):
                meta[key] = _merge(meta[key], attrs.get(key))
            late = {**base.get("splits_after_end", {}), **(attrs.get("splits_after_end") or {})}
            base.update({k: v for k, v in attrs.items()
                         if k not in meta and k not in ("tickers", "start", "end")})  # fmt: skip
            base["splits_after_end"] = late
        frames.append(prices)
        print(f"[{min(i + batch, len(tickers))}/{len(tickers)}] tickers downloaded", flush=True)
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.attrs = {**base, **meta, "tickers": tickers, "start": start, "end": end_exclusive}
    return out


def main() -> None:
    from auditor.fundamentals import FUND_DATA_START, FUND_PRICES_PATH, fundamentals_tickers

    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--fundamentals", action="store_true",
                       help="the companies of the fundamentals table")  # fmt: skip
    group.add_argument("--tickers", nargs="+", help="these tickers")
    ap.add_argument("--out", help="output parquet (default by mode)")
    ap.add_argument("--start", help="first date (default 2005-01-01; 2009-01-01 with --fundamentals)")
    ap.add_argument("--batch", type=int, default=50)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.fundamentals:
        tickers, out, start = fundamentals_tickers(), FUND_PRICES_PATH, FUND_DATA_START
    elif args.tickers:
        tickers, out, start = sorted({t.upper() for t in args.tickers}), None, DATA_START
        if not args.out:
            ap.error("--tickers needs --out")
    else:
        tickers, out, start = list(ALL_TICKERS), UNIVERSE_PATH, DATA_START
    out = Path(args.out) if args.out else out
    start = args.start or start
    end_exclusive = (pd.Timestamp(DATA_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    prices = download(tickers, start, end_exclusive, args.batch)
    out.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(out)
    meta = dict(prices.attrs)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))

    first = prices.reset_index().groupby("ticker")["date"].min()
    late = first[first > pd.Timestamp(start) + pd.Timedelta(days=30)]
    print(f"saved {len(prices):,} rows, {prices.index.get_level_values('ticker').nunique()} "
          f"of {len(tickers)} tickers -> {out}")  # fmt: skip
    print(f"missing tickers: {meta.get('missing_tickers')}")
    print(f"dropped rows: {meta.get('dropped_rows')}")
    print("tickers starting late:")
    print(late.dt.date.to_string() if len(late) else "  none")


if __name__ == "__main__":
    main()
