"""Market-data stand-in loaded inside the sandbox (the design notes section 6.4).

Notebooks download their own prices (yfinance, pandas-datareader, quandl). In the sandbox
there is no network, so :func:`install` replaces those loaders with ones that serve daily
bars from a local store (one CSV per symbol, written by :func:`auditor.sandbox.data.build_store`
and ``scripts/fetch_notebook_data.py``). This makes runs reproducible and lets a tool cut
the data at any date (``cut``: rows after it are removed everywhere), which is what the
truncation test needs on arbitrary code.

What the stand-in returns, to match what the notebooks were written against:

* ``yfinance.download``: classic layout (flat columns ``Open High Low Close Adj Close Volume``
  for one symbol unless ``multi_level_index=True`` is passed; (field, symbol) columns for
  several, or (symbol, field) with ``group_by="ticker"``); ``auto_adjust`` as passed (default
  False: ``Adj Close`` kept); naive dates; ``start`` inclusive, ``end`` exclusive. These are
  the defaults of yfinance before 0.2.51, which most public notebooks were written for;
  newer yfinance defaults to ``auto_adjust=True`` and ``multi_level_index=True``, which code
  written for it usually passes or relies on (known gap: not emulated).
* ``yfinance.Ticker(sym).history``: ``Open High Low Close Volume Dividends Stock Splits``,
  adjusted by default, dates in America/New_York as current yfinance does.
* ``pandas_datareader`` ``DataReader(sym, "yahoo", ...)`` / ``get_data_yahoo``: as download.
* bundled sample data of ``backtesting.test`` (GOOG, ...) is cut too.
* anything not in the store (a symbol, intraday bars, another source such as FRED or
  quandl) raises ``MissingData`` and is written to the requests file, so the parent can
  report exactly what to fetch; in a call for several symbols a missing one gets NaN
  columns (as yfinance gives for a failed download) unless all are missing.
* ``fundamentals()``: the point-in-time fundamentals table, without the facts filed after
  the cut (``available_from`` later than it), for the fundamental templates' setup cell.
* every symbol served is written to the same file (``kind: "served"``), so a tool knows
  whether the code read its market data through the stand-in at all.
* ``period`` ("5y", ...) counts back from the end of the store, not from the cut, so a cut
  run sees the same start date as the full run.

Runs inside the notebook's interpreter (any Python >= 3.8 with pandas): standard library and
pandas only.
"""

import json
import os

STORE_COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")
_OPTIONS = {}
# tickers a company has since changed: older notebooks ask for the old name, and Yahoo may
# have given that name to another security (since 2025 "FB" is an unrelated ETF), so the
# old name is served the renamed company's history
RENAMED = {"FB": "META"}


class MissingData(RuntimeError):
    """Data the sandbox does not have (recorded in the requests file)."""


def _log(kind, **info):
    path = _OPTIONS.get("requests_path")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": kind, **info}, default=str) + "\n")


def _record(kind, **info):
    _log(kind, **info)
    raise MissingData(f"sandbox has no {kind}: {info}")


def _load(symbol):
    """The whole stored history of ``symbol`` (not cut), or None."""
    import pandas as pd

    sym = str(symbol).upper()
    sym = RENAMED.get(sym, sym)
    for root in _OPTIONS.get("stores", []):
        path = os.path.join(root, f"{sym}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            df.index.name = "Date"
            _log("served", symbol=sym)
            return df
    return None


def _ts(x):
    """A naive date for comparisons with the store's index (tz-aware inputs: local time)."""
    import pandas as pd

    t = pd.Timestamp(x)
    return t.tz_localize(None) if t.tzinfo is not None else t


def _window(df, start, end, period):
    import pandas as pd

    if start is not None:
        df = df[df.index >= _ts(start)]
    if end is not None:
        df = df[df.index < _ts(end)]
    if start is None and period not in (None, "max") and len(df):
        n = {"d": 1, "mo": 30, "y": 365, "wk": 7}
        for unit, days in sorted(n.items(), key=lambda kv: -len(kv[0])):
            if str(period).endswith(unit) and str(period)[: -len(unit)].isdigit():
                span = pd.Timedelta(days=int(str(period)[: -len(unit)]) * days)
                df = df[df.index > df.index[-1] - span]
                break
    cut = _OPTIONS.get("cut")
    if cut is not None:  # after the window, so a period starts where it did without a cut
        df = df[df.index <= pd.Timestamp(cut)]
    return df


def _frame(symbol, start=None, end=None, period=None, interval="1d", auto_adjust=False):
    if interval not in ("1d", "1D", "d", None):
        _record("bars", symbol=symbol, interval=interval, start=start, end=end)
    raw = _load(symbol)
    if raw is None:
        _record("symbol", symbol=symbol, start=start, end=end)
    df = _window(raw, start, end, period)
    out = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close",
                             "adj_close": "Adj Close", "volume": "Volume"})  # fmt: skip
    if auto_adjust:  # all prices scaled like the adjusted close
        f = out["Adj Close"] / out["Close"]
        for c in ("Open", "High", "Low", "Close"):
            out[c] = out[c] * f
        out = out.drop(columns="Adj Close")
    return out


def _symbols(tickers):
    """Upper-case symbols, duplicates dropped, as yfinance names its columns."""
    if isinstance(tickers, str):
        tickers = tickers.replace(",", " ").split()
    out = []
    for t in tickers:
        t = str(t).strip().upper()
        if t and t not in out:
            out.append(t)
    return out


def yf_download(tickers, start=None, end=None, period=None, interval="1d", auto_adjust=False,
                group_by="column", multi_level_index=None, **kwargs):  # fmt: skip
    import pandas as pd

    syms = _symbols(tickers)
    if len(syms) == 1:
        frames = {syms[0]: _frame(syms[0], start, end, period, interval, bool(auto_adjust))}
        if not multi_level_index:
            return frames[syms[0]]
    else:
        frames, missing = {}, []
        for s in syms:
            try:
                frames[s] = _frame(s, start, end, period, interval, bool(auto_adjust))
            except MissingData:
                missing.append(s)
        if not frames:
            raise MissingData(f"sandbox has none of {syms}")
        if missing:  # yfinance: failed downloads give NaN columns
            like = next(iter(frames.values()))
            for s in missing:
                frames[s] = like.iloc[:, :0].reindex(columns=like.columns)
            frames = {s: frames[s] for s in syms}
    joined = pd.concat(frames, axis=1)  # (symbol, field)
    if group_by != "ticker":
        joined = joined.swaplevel(0, 1, axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    return joined


class YfTicker:
    """``yfinance.Ticker``: prices from the store; corporate actions and metadata empty."""

    def __init__(self, ticker, *args, **kwargs):
        self.ticker = str(ticker)

    @property
    def dividends(self):
        import pandas as pd

        return pd.Series(dtype=float, name="Dividends")

    @property
    def splits(self):
        import pandas as pd

        return pd.Series(dtype=float, name="Stock Splits")

    @property
    def actions(self):
        import pandas as pd

        return pd.DataFrame(columns=["Dividends", "Stock Splits"], dtype=float)

    @property
    def info(self):
        return {"symbol": self.ticker}

    def history(self, period="1mo", interval="1d", start=None, end=None, auto_adjust=True,
                actions=True, **kwargs):  # fmt: skip
        df = _frame(self.ticker, start, end, None if start else period, interval, auto_adjust)
        if actions:
            df = df.assign(**{"Dividends": 0.0, "Stock Splits": 0.0})
        df.index = df.index.tz_localize("America/New_York")
        return df


class YfTickers:
    """``yfinance.Tickers("A B")``: ``.tickers[sym]`` and ``.history(...)``."""

    def __init__(self, tickers, *args, **kwargs):
        self.symbols = _symbols(tickers)
        self.tickers = {s.upper(): YfTicker(s) for s in self.symbols}

    def history(self, period="1mo", interval="1d", start=None, end=None, auto_adjust=True,
                group_by="column", **kwargs):  # fmt: skip
        return yf_download(self.symbols, start=start, end=end,
                           period=None if start else period, interval=interval,
                           auto_adjust=auto_adjust, group_by=group_by)  # fmt: skip


def pdr_yahoo(symbols, start=None, end=None, **kwargs):
    """``get_data_yahoo``: ``end`` inclusive (yfinance's is exclusive)."""
    import pandas as pd

    if end is not None:
        end = _ts(end) + pd.Timedelta(days=1)
    return yf_download(symbols, start=start, end=end)


def pdr_datareader(name, data_source=None, start=None, end=None, **kwargs):
    if data_source not in ("yahoo", "yahoo-actions", None):
        _record("source", source=data_source, name=name, start=start, end=end)
    return pdr_yahoo(name, start=start, end=end)


def fundamentals():
    """The point-in-time fundamentals table (``options["fundamentals"]``, a CSV), as public on
    the cut date: facts whose ``available_from`` is after the cut do not exist yet. Read by the
    hidden setup cell of fundamental templates (``import _qa_datashim``)."""
    import pandas as pd

    path = _OPTIONS.get("fundamentals")
    if not path or not os.path.exists(path):
        _record("source", source="fundamentals", path=path)
    df = pd.read_csv(path, dtype={"cik": str, "accession": str})
    for col in ("period_start", "period_end", "filed_date", "available_from"):
        if col in df:
            df[col] = pd.to_datetime(df[col])
    cut = _OPTIONS.get("cut")
    if cut is not None:
        df = df[df["available_from"] <= pd.Timestamp(cut)].reset_index(drop=True)
    _log("served", symbol="fundamentals")
    return df


def _no_quandl(*args, **kwargs):
    _record("source", source="quandl", args=[str(a) for a in args])


def _patch(module_name, **attrs):
    try:
        module = __import__(module_name, fromlist=["_"])
    except Exception:  # not installed in this environment: nothing to patch
        return
    for name, value in attrs.items():
        setattr(module, name, value)


def install(options):
    """Replace the data loaders (called by the sandbox before the first cell)."""
    _OPTIONS.clear()
    _OPTIONS.update(options)
    _patch("yfinance", download=yf_download, Ticker=YfTicker, Tickers=YfTickers)
    _patch("yfinance.multi", download=yf_download)
    _patch("pandas_datareader", DataReader=pdr_datareader, get_data_yahoo=pdr_yahoo)
    _patch("pandas_datareader.data", DataReader=pdr_datareader, get_data_yahoo=pdr_yahoo)
    _patch("quandl", get=_no_quandl, get_table=_no_quandl)
    cut = options.get("cut")
    if cut is not None:  # bundled sample data
        try:
            import backtesting.test as bt  # noqa: F401
            import pandas as pd

            for name in ("GOOG", "EURUSD", "BTCUSD"):
                df = getattr(bt, name, None)
                if isinstance(df, pd.DataFrame):
                    setattr(bt, name, df[df.index <= pd.Timestamp(cut)])
        except Exception:
            pass
