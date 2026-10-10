"""Fit spread model v1's VoV scale on 2016-2018 against 1-minute EDGE and write
data/costs/spread_model_v1.json (committed; small). Needs the universe prices (with adj_factor)
and data/cache/spreads/edge_1m/*.parquet.

    python scripts/calibrate_spread_model.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.costs.spread_model import CALIBRATION_PATH, VOV_WINDOW, fit_vov_scale  # noqa: E402
from auditor.costs.spreads import EDGE_1M_DIR, vov_spread  # noqa: E402
from auditor.universe import load_universe_prices  # noqa: E402


def main() -> None:
    prices = load_universe_prices()
    if "adj_factor" not in prices.columns:
        sys.exit("universe prices lack adj_factor; re-run scripts/download_prices.py first")
    vov = {}
    for t, g in prices.groupby(level="ticker"):
        vov[t] = vov_spread(g.droplevel("ticker").astype(float), VOV_WINDOW)
    vov_full = pd.DataFrame(vov)
    from auditor.costs.intraday import early_close_dates

    half_days = early_close_dates()  # dropped, as edge_1m_spread does when it reads the files
    edge = {}
    for path in sorted(EDGE_1M_DIR.glob("*.parquet")):
        daily = pd.read_parquet(path)["edge_1m"]
        daily = daily[~daily.index.duplicated(keep="last")]
        edge[path.stem] = daily.drop(daily.index.intersection(half_days), errors="ignore")
    cal = fit_vov_scale(edge, vov_full)
    cal["created"] = date.today().isoformat()
    cal["inputs"] = {"edge_1m_tickers": len(edge), "vov_window": VOV_WINDOW,
                     "prices": "universe-v1 (adj_factor)"}  # fmt: skip
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=2) + "\n")
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()
