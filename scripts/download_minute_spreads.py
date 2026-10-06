"""Daily intraday spread estimates (EDGE on 1-minute bars) for every ticker in
auditor/universe.py, from Alpaca's free historical market data (consolidated SIP feed,
2016 onwards). Run on your own machine; the minute bars are not kept, only the daily estimates.

    # put your keys in .env at the repo root (gitignored; see .env.example), or set
    # APCA_API_KEY_ID / APCA_API_SECRET_KEY as environment variables
    python scripts/download_minute_spreads.py            # all tickers, 2016-01-01 .. 2025-12-31
    python scripts/download_minute_spreads.py SPY KO     # a few tickers
    python scripts/download_minute_spreads.py --workers 8

Several tickers download in parallel (``--workers``, default 6) under one shared limit of 190
requests/minute; a full run is roughly an hour. Alpaca also returns pre/post-market bars, which
are dropped before estimation.

Keys are read from the environment or .env and never printed or written anywhere. Output:
data/cache/spreads/edge_1m/<TICKER>.parquet (one row per trading day), resumable: tickers and
years already done are skipped. Free plan: 200 requests/minute; the full run is ~8k requests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.costs.intraday import daily_edge  # noqa: E402
from auditor.universe import ALL_TICKERS  # noqa: E402

BASE = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
OUT = Path(__file__).resolve().parents[1] / "data" / "cache" / "spreads" / "edge_1m"
FIRST_YEAR, LAST_YEAR = 2016, 2025
REQUESTS_PER_MINUTE = 190  # free plan limit is 200
PRINT_LOCK = threading.Lock()


class RateLimiter:
    """Spaces requests evenly across all threads: at most ``per_minute`` per minute."""

    def __init__(self, per_minute: int):
        self.interval = 60.0 / per_minute
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


LIMITER = RateLimiter(REQUESTS_PER_MINUTE)


def log(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def _get(url: str, headers: dict, tries: int = 5) -> dict:
    for attempt in range(tries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(2**attempt * 5)
                continue
            body = e.read().decode(errors="replace")[:300]
            raise RuntimeError(f"HTTP {e.code} for {url.split('?')[0]}: {body}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < tries - 1:
                time.sleep(2**attempt * 5)
                continue
            raise RuntimeError(f"network error for {url.split('?')[0]}: {e}") from None
    raise RuntimeError("unreachable")


def minute_bars(symbol: str, start: str, end: str, headers: dict) -> pd.DataFrame:
    params = {"timeframe": "1Min", "start": start, "end": end, "limit": 10000,
              "adjustment": "raw", "feed": "sip", "sort": "asc"}  # fmt: skip
    rows, token = [], None
    while True:
        if token:
            params["page_token"] = token
        LIMITER.wait()
        data = _get(BASE.format(symbol=symbol) + "?" + urllib.parse.urlencode(params), headers)
        rows.extend(data.get("bars") or [])
        token = data.get("next_page_token")
        if not token:
            break
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    df = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})
    return df.set_index(pd.to_datetime(df["t"], utc=True))[["open", "high", "low", "close"]]


def load_dotenv(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines; does not override variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(name.strip(), value)


def main() -> None:
    try:  # fail before downloading anything, not after the first year
        import bidask  # noqa: F401
    except ImportError:
        sys.exit('missing package: pip install bidask  (or pip install -e ".[auditor]")')
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        sys.exit("add APCA_API_KEY_ID and APCA_API_SECRET_KEY to .env (see .env.example)")
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    ap = argparse.ArgumentParser(description="Daily 1-minute-bar EDGE spreads from Alpaca")
    ap.add_argument("tickers", nargs="*", help="default: every ticker in auditor/universe.py")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    tickers = list(dict.fromkeys(args.tickers or ALL_TICKERS))  # no duplicates
    OUT.mkdir(parents=True, exist_ok=True)
    failed: dict[str, str] = {}
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(download_ticker, t, headers): t for t in tickers}
        for n, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                fut.result()
                log(f"== {t} done ({n}/{len(tickers)}, {(time.time() - t_start) / 60:.0f} min)")
            except Exception as e:  # keep going; a rerun resumes the missing years
                failed[t] = str(e)[:200]
                log(f"!! {t} failed: {failed[t]}")
    log(f"done -> {OUT}")
    if failed:
        log(f"failed tickers (rerun the script to resume): {sorted(failed)}")


def download_ticker(t: str, headers: dict) -> None:
    path = OUT / f"{t}.parquet"
    merged = pd.read_parquet(path) if path.exists() else None
    years_done = set(merged.index.year) if merged is not None else set()
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        if year in years_done:
            continue
        t0 = time.time()
        bars = minute_bars(t, f"{year}-01-01", f"{year}-12-31T23:59:59Z", headers)
        est = daily_edge(bars) if len(bars) else pd.DataFrame(columns=["edge_1m", "n_bars"])
        if len(est) == 0:
            continue  # e.g. before the ticker listed
        parts = [merged[merged.index.year != year]] if merged is not None else []
        merged = pd.concat([*parts, est]).sort_index()
        tmp = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp)  # write then rename: an interrupted run never corrupts a file
        os.replace(tmp, path)
        med = 1e4 * est["edge_1m"].median()
        log(f"   {t} {year}: {len(bars):,} bars, {len(est)} days, median spread {med:.2f} bps "
            f"({time.time() - t0:.0f}s)")  # fmt: skip


if __name__ == "__main__":
    main()
