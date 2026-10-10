"""Can real backtest notebooks run in our sandbox, and which tools could audit them?

    python scripts/notebook_feasibility.py --repos CLONES \
        --python default=ENV_A/bin/python,pybroker=ENV_B/bin/python,fastquant=ENV_C/bin/python

``--repos`` holds shallow clones of the repositories our 30 audited notebooks come from
(kernc/backtesting.py, enzoampil/fastquant, polakowo/vectorbt, edtechre/pybroker,
quantopian/zipline, mementum/backtrader, cuemacro/finmarketpy, QuantConnect/Research,
PacktPublishing/Machine-Learning-for-Algorithmic-Trading-Second-Edition,
rolling-panda-san/notebooks, quantopian/research_public). The 30 audited notebooks are the
held-out test set and are **excluded** (matched by name, plus the explicit list below); the
rest form the development set.

For every development notebook that looks like a backtest, a static census records the
library and data source. Notebooks outside the two research platforms (Quantopian,
QuantConnect, which cannot run outside their own cloud) are then run in the sandbox with
the market-data stand-in (``--sample`` platform notebooks are run too, to confirm), with the
notebook's own folder copied in, and the outcome is classified. Writes
``report/tables/notebook_feasibility.csv`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.env.cases import folder_files  # noqa: E402
from auditor.sandbox import run_notebook  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "report" / "tables"
AUDIT = ROOT / "data" / "backtest_notebook_audit.csv"
# audited notebooks whose file names do not match the audit table's names
AUDITED_PATHS = (
    "2020-05-10-backtest_multi_strategy",
    "08_ml4t_workflow/02_vectorized_backtest",
    "08_ml4t_workflow/03_backtesting_with_backtrader",
    "09_time_series_models/07_pairs_trading_backtest",
    "12_gradient_boosting_machines/09_backtesting_with_zipline",
    "Introduction_to_Pairs_Trading",
    "quantopian_zipline/docs/notebooks/tutorial",
)
USES = {
    "quantopian": r"from quantopian|import quantopian|get_pricing\(|local_csv\(",
    "quantconnect": r"QuantBook|from AlgorithmImports|clr\.AddReference|from QuantConnect",
    "zipline": r"import zipline|from zipline|run_algorithm|%%zipline|load_extensions",
    "backtrader": r"import backtrader|from backtrader",
    "backtesting.py": r"from backtesting|import backtesting",
    "vectorbt": r"import vectorbt|from vectorbt",
    "pybroker": r"import pybroker|from pybroker",
    "fastquant": r"from fastquant|import fastquant",
    "finmarketpy": r"finmarketpy|findatapy",
    "yfinance": r"import yfinance|from yfinance|yf\.download|yf\.Ticker|YFinance\(",
    "pandas_datareader": r"pandas_datareader|DataReader\(",
    "quandl": r"quandl",
    "local_file": r"read_csv\(|read_hdf\(|HDFStore|read_parquet\(|read_pickle\(",
    "crypto_api": r"ccxt|binance",
}
BACKTEST = (
    r"backtest|Backtest|cerebro|Cerebro|run_algorithm|Portfolio\.from|pnl|PnL"
    r"|strategy_returns|equity"
)
# most specific first: fastquant is built on backtrader, finmarketpy on findatapy
LIBRARIES = ("fastquant", "pybroker", "vectorbt", "backtesting.py", "finmarketpy", "zipline",
             "backtrader")  # fmt: skip
CANDIDATE = re.compile(r"ret|pnl|equity|position|signal|weight|portfolio|^pf|stats|strat|perf",
                       re.I)  # fmt: skip


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def census(repos: Path) -> pd.DataFrame:
    audited = [_norm(n) for n in pd.read_csv(AUDIT).notebook]
    rows = []
    for nb in sorted(repos.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in nb.parts:
            continue
        try:
            cells = json.loads(nb.read_text(encoding="utf-8")).get("cells", [])
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        src = "\n".join(
            "".join(c["source"]) if isinstance(c.get("source"), list) else c.get("source", "")
            for c in cells
            if c.get("cell_type") == "code"
        )
        rel = nb.relative_to(repos).as_posix()
        name = _norm(nb.stem)
        is_audited = name in audited or any(p in rel for p in AUDITED_PATHS)
        uses = [k for k, p in USES.items() if re.search(p, src)]
        platform = (
            "quantopian"
            if "quantopian" in uses
            else "quantconnect"
            if "quantconnect" in uses
            else ""
        )
        library = next((lib for lib in LIBRARIES if lib in uses), "pandas")
        data = next((d for d in ("yfinance", "pandas_datareader", "quandl", "crypto_api",
                                 "local_file") if d in uses), "library/none")  # fmt: skip
        rows.append(
            {
                "path": rel,
                "repo": rel.split("/")[0],
                "audited": is_audited,
                "backtest_like": bool(re.search(BACKTEST, src)),
                "platform": platform,
                "library": library,
                "data": data,
                "code_lines": src.count("\n") + 1,
            }
        )
    return pd.DataFrame(rows)


PLATFORM_NAMES = ("QuantBook", "local_csv", "get_pricing", "get_backtest", "get_fundamentals",
                  "symbols(", "clr", "QuantConnect")  # fmt: skip
PRIVATE = ("vivace",)


def classify(r) -> str:
    """One outcome per run, most specific first."""
    if r.status == "ok":
        return "runs"
    if r.status == "timeout":
        return "timeout"
    err = r.error or r.note or ""
    if any(p in err for p in PLATFORM_NAMES):
        return "platform only"
    if "Missing parentheses in call to 'print'" in err or "print_function" in err:
        return "Python 2 code"
    if r.data_requests:
        kinds = {q["kind"] for q in r.data_requests}
        return "needs data we can fetch" if kinds == {"symbol"} else "needs other data"
    if "NetworkError" in err or "Connection" in err:
        return "needs other data"
    if err.startswith(("ModuleNotFoundError", "ImportError")):
        if any(p in err for p in PRIVATE):
            return "private helper library"
        if "zipline" in err:
            return "zipline (needs a data bundle)"
        return "missing library"
    if (
        err.startswith(("FileNotFoundError", "OSError"))
        or "No such file" in err
        or ("No object named" in err)
    ):
        return "needs local data files"
    return "version drift / code error"


def run_one(repos: Path, rel: str, python: str, timeout: float) -> dict:
    nb = repos / rel
    files = folder_files(nb)  # the notebook's own folder (data, helper modules)
    t0 = time.time()
    r = run_notebook(nb, python=python, data={}, timeout=timeout, files=files,
                     continue_on_error=False)  # fmt: skip
    candidates = [
        f"{v['name']}:{v['type']}"
        for v in r.variables
        if CANDIDATE.search(v["name"]) and v["type"] in ("Series", "DataFrame", "Portfolio",
                                                         "_Stats", "Cerebro", "TestResult")
    ][:8]  # fmt: skip
    return {
        "path": rel,
        "status": r.status,
        "outcome": classify(r),
        "cells_run": len(r.cells),
        "failed_cell": r.failed_cell,
        "error": (r.error or r.note or "")[:200],
        "data_requests": json.dumps(r.data_requests[:5]),
        "candidates": ", ".join(candidates),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", required=True)
    ap.add_argument(
        "--python",
        default=f"default={sys.executable}",
        help="library=interpreter pairs; libraries pin incompatible versions",
    )
    ap.add_argument("--timeout", type=float, default=240)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--platform-sample", type=int, default=4)
    args = ap.parse_args()
    repos = Path(args.repos)
    df = census(repos)
    dev = df[~df.audited & df.backtest_like].copy()
    runnable = dev[dev.platform == ""]
    platform = dev[dev.platform != ""].groupby("platform").head(args.platform_sample)
    todo = pd.concat([runnable, platform]).path.tolist()
    print(f"{len(df)} notebooks, {int(df.audited.sum())} audited (excluded), "
          f"{len(dev)} backtest-like in the development set, running {len(todo)}")  # fmt: skip
    pythons = dict(kv.split("=", 1) for kv in args.python.split(","))
    lib_of = dict(zip(dev.path, dev.library, strict=True))

    def go(path: str) -> dict:
        py = pythons.get(lib_of[path], pythons["default"])
        return run_one(repos, path, py, args.timeout)

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(go, todo))
    res = dev.merge(pd.DataFrame(results), on="path", how="left")
    res["outcome"] = res["outcome"].fillna(
        res.platform.map(
            {"quantopian": "platform only (not run)", "quantconnect": "platform only (not run)"}
        )  # fmt: skip
    )
    TABLES.mkdir(parents=True, exist_ok=True)
    res.to_csv(TABLES / "notebook_feasibility.csv", index=False)
    table = pd.crosstab(res.library.where(res.platform == "", res.platform), res.outcome,
                        margins=True)  # fmt: skip
    md = ["# Can real notebooks run in the sandbox? (development set)", "",
          f"{len(df)} notebooks in the source repositories; the 30 audited ones are excluded; "
          f"{len(dev)} look like backtests. Run with the data stand-in, timeout "
          f"{args.timeout:.0f} s. Generated by scripts/notebook_feasibility.py.", "",
          table.to_markdown(), ""]  # fmt: skip
    (TABLES / "notebook_feasibility.md").write_text("\n".join(md))
    print(table.to_string())


if __name__ == "__main__":
    main()
