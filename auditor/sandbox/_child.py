"""Runs inside the sandbox process (started by :mod:`auditor.sandbox`; never imported by it).

``python _child.py job.json``: set resource limits, block network calls, execute the cells in
one namespace from the working directory, and write the result file (atomically, after every
cell, so a run killed by the timeout still reports how far it got). Uses only the standard
library, plus numpy/pandas to encode outputs. Must stay Python 3.10 compatible.
"""

import json
import math
import os
import sys
import time
import traceback
import types

MAX_TRACEBACK = 6000
MAX_VARIABLES = 200
MAX_CELLS = 5_000_000  # values per encoded output


def set_limits(job):
    """Apply the limits; returns the names actually enforced (soft = hard, so the code cannot
    raise them). macOS accepts but does not enforce RLIMIT_AS, so it is not listed there."""
    try:
        import resource
    except ImportError:  # Windows: only the parent's wall-clock timeout applies
        return []
    mb = 1024 * 1024
    wanted = {
        "RLIMIT_AS": job["memory_mb"] * mb,
        "RLIMIT_CPU": job["cpu_seconds"],
        "RLIMIT_FSIZE": job["file_mb"] * mb,
        "RLIMIT_CORE": 0,
    }
    done = []
    for name, value in wanted.items():
        lim = getattr(resource, name, None)
        if lim is None:
            continue
        try:
            _, hard = resource.getrlimit(lim)
            value = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(lim, (value, value))
        except (ValueError, OSError):
            continue
        if not (name == "RLIMIT_AS" and sys.platform == "darwin"):
            done.append(name)
    return done


def block_network():
    """Refuse internet sockets from Python code. Not a boundary: C libraries and child
    processes are not covered (the parent's network namespace and proxy settings are)."""
    import socket

    def deny(*args, **kwargs):
        raise PermissionError("network access is disabled in the sandbox")

    inet = {socket.AF_INET, getattr(socket, "AF_INET6", socket.AF_INET)}
    for method in ("connect", "connect_ex", "sendto"):
        original = getattr(socket.socket, method)

        def guarded(self, *args, _original=original, **kwargs):
            if self.family in inet:
                deny()
            return _original(self, *args, **kwargs)

        setattr(socket.socket, method, guarded)
    socket.create_connection = deny
    socket.getaddrinfo = deny
    socket.gethostbyname = deny


class _IPythonStub:
    """``get_ipython()`` for notebooks that call it: magics and shell commands do nothing."""

    def run_line_magic(self, *args, **kwargs):
        return None

    run_cell_magic = system = run_line_magic

    def __getattr__(self, name):
        return lambda *a, **k: None


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _index(idx):
    import pandas as pd

    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is None:
            return {"kind": "datetime", "tz": None, "values": [t.isoformat() for t in idx]}
        utc = idx.tz_convert("UTC").tz_localize(None)
        return {"kind": "datetime", "tz": str(idx.tz), "values": [t.isoformat() for t in utc]}
    if isinstance(idx, pd.MultiIndex):  # documented: levels joined as text
        return {"kind": "text", "values": [str(v) for v in idx]}
    if pd.api.types.is_bool_dtype(idx.dtype):
        return {"kind": "text", "values": [str(v) for v in idx]}
    if pd.api.types.is_integer_dtype(idx.dtype):
        return {"kind": "integer", "values": [int(v) for v in idx]}
    if pd.api.types.is_float_dtype(idx.dtype):
        return {"kind": "number", "values": [_num(v) for v in idx]}
    return {"kind": "text", "values": [str(v) for v in idx]}


def _numeric(dtype):
    import pandas as pd

    return (
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_timedelta64_dtype(dtype)
    ) or pd.api.types.is_bool_dtype(dtype)


def _values(arr):
    import numpy as np

    data = np.asarray(arr, dtype=float)
    return data, int(np.isinf(data).sum())


def encode(value):
    """JSON form of an output: numbers, strings, booleans, lists of those, and numeric (or
    boolean) Series, DataFrames and 1-D/2-D arrays. Anything else is "unsupported" with a
    reason; text, dates and durations are never turned into numbers. Infinite values become
    NaN, counted in ``n_inf``."""
    if value is None or isinstance(value, (bool, str)):
        return {"kind": "value", "value": value}
    if isinstance(value, (int, float)):
        return {"kind": "value", "value": _num(value) if isinstance(value, float) else value}
    if (
        isinstance(value, (list, tuple))
        and len(value) <= 10_000
        and all(v is None or isinstance(v, (bool, int, float, str)) for v in value)
    ):
        return {"kind": "value", "value": [_num(v) if isinstance(v, float) else v for v in value]}
    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        return {"kind": "unsupported", "type": type(value).__name__, "reason": "no pandas"}
    if isinstance(value, np.generic):
        return encode(value.item())
    kind = type(value).__name__
    size = getattr(value, "size", 0)
    if isinstance(value, (pd.Series, pd.DataFrame, np.ndarray)) and size > MAX_CELLS:
        return {"kind": "unsupported", "type": kind, "reason": "too large"}
    if isinstance(value, np.ndarray):
        if value.ndim not in (1, 2) or not _numeric(value.dtype):
            return {"kind": "unsupported", "type": kind, "reason": f"{value.ndim}-D {value.dtype}"}
        data, n_inf = _values(value)
        return {
            "kind": "array",
            "values": [_num(v) for v in data.ravel()],
            "shape": list(data.shape),
            "n_inf": n_inf,
        }
    if isinstance(value, pd.Series) and value.dtype == object:
        try:  # floats kept as objects; text such as "1.5" stays refused
            if all(v is None or isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                   for v in value):  # fmt: skip
                value = pd.to_numeric(value, errors="raise")
        except (TypeError, ValueError):
            pass
    if isinstance(value, pd.Series):
        if not _numeric(value.dtype):
            return {"kind": "unsupported", "type": kind, "reason": f"dtype {value.dtype}"}
        data, n_inf = _values(value)
        return {
            "kind": "series",
            "name": None if value.name is None else str(value.name),
            "index": _index(value.index),
            "values": [_num(v) for v in data],
            "n_inf": n_inf,
        }
    if isinstance(value, pd.DataFrame):
        bad = [str(c) for c, d in value.dtypes.items() if not _numeric(d)]
        if bad:
            return {"kind": "unsupported", "type": kind, "reason": f"non-numeric columns {bad[:5]}"}
        data, n_inf = _values(value)
        return {
            "kind": "frame",
            "columns": [str(c) for c in value.columns],
            "index": _index(value.index),
            "values": [[_num(v) for v in row] for row in data],
            "n_inf": n_inf,
        }
    return {"kind": "unsupported", "type": kind, "reason": "type not encoded"}


TIMESERIES = "*timeseries*"
MAX_TIMESERIES = 40
MAX_TIMESERIES_VALUES = 300_000


# library result objects keep the strategy's state inside them: series worth comparing,
# by type name -> attributes (or zero-argument methods, marked "()")
LIBRARY_SERIES = {
    "Portfolio": ("value()", "returns()", "asset_value()", "asset_flow()"),  # vectorbt
    "TestResult": ("portfolio", "positions", "orders", "trades"),  # pybroker
    "_Stats": ("_equity_curve", "_trades"),  # backtesting.py (a Series subclass)
}
# series names checked first when there are more than MAX_TIMESERIES: what the strategy
# holds, then what it earns
PRIORITY = (
    ("weight", "position", "signal", "hold", "alloc", "exposure", "target", "order"),
    ("return", "pnl", "equity", "value", "portfolio"),
)


def _rank(name):
    low = name.lower()
    for i, words in enumerate(PRIORITY):
        if any(w in low for w in words):
            return i
    return len(PRIORITY)


def _library_series(name, v):
    out = []
    attrs = LIBRARY_SERIES.get(type(v).__name__, ())
    if not attrs and hasattr(type(v), "_equity_curve"):  # backtesting.py, renamed classes
        attrs = LIBRARY_SERIES["_Stats"]
    for attr in attrs:
        try:
            got = getattr(v, attr[:-2])() if attr.endswith("()") else getattr(v, attr)
        except Exception:  # noqa: BLE001 - optional extraction
            continue
        out.append((f"{name}.{attr.rstrip('()')}", got))
    return out


def timeseries_items(ns):
    """(name, value) of numeric Series/DataFrames indexed by dates, including the series
    inside known library result objects; capped in number and total size."""
    try:
        import pandas as pd
    except ImportError:
        return []
    candidates = []
    for name, v in ns.items():
        if name.startswith("_"):
            continue
        candidates += _library_series(name, v)
        candidates.append((name, v))
    candidates.sort(key=lambda nv: _rank(nv[0]))  # stable: namespace order within a rank
    out, total = [], 0
    for name, v in candidates:
        if not isinstance(v, (pd.Series, pd.DataFrame)) or v.size == 0:
            continue
        if isinstance(v.index, pd.MultiIndex):  # e.g. (date, symbol): one column per symbol
            other = [i for i, lvl in enumerate(v.index.levels)
                     if not isinstance(lvl, pd.DatetimeIndex)]  # fmt: skip
            if len(other) != v.index.nlevels - 1:
                continue
            try:
                v = v.unstack(other)
            except Exception:  # noqa: BLE001 - duplicate keys
                continue
            if isinstance(v.columns, pd.MultiIndex):
                v.columns = ["|".join(map(str, c)) for c in v.columns]
        if not isinstance(v.index, pd.DatetimeIndex) or v.index.has_duplicates:
            continue
        if isinstance(v, pd.DataFrame):
            v = v.select_dtypes(include="number")
            if v.size == 0:
                continue
        elif not _numeric(v.dtype):
            continue
        if total + v.size > MAX_TIMESERIES_VALUES:
            continue
        out.append((name, v))
        total += v.size
        if len(out) >= MAX_TIMESERIES:
            break
    return out


def inventory(ns):
    import types

    out = []
    for name, v in ns.items():
        if name.startswith("_") or isinstance(v, (types.ModuleType, types.FunctionType, type)):
            continue
        if name in ("get_ipython", "display", "In", "Out"):
            continue
        item = {"name": name, "type": type(v).__name__}
        shape = getattr(v, "shape", None)
        if isinstance(shape, tuple):
            item["shape"] = [int(s) for s in shape]
        out.append(item)
        if len(out) >= MAX_VARIABLES:
            break
    return out


def main():
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.load(fh)
    # like Jupyter: modules next to the notebook are importable, ours are not
    sys.path[0] = os.getcwd()
    # libraries name output files after the running script (backtesting.py's plot writes
    # <argv[0]>.html): a relative name keeps them in the working directory, not next to us
    sys.argv = ["notebook.py"]
    result = {"done": False, "limits_enforced": set_limits(job), "cells": []}
    if not job["allow_network"]:
        block_network()
    if job.get("data"):  # market-data stand-in (datashim.py), before any notebook code
        import importlib.util

        spec = importlib.util.spec_from_file_location("_qa_datashim", job["data"]["shim"])
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)
        sys.modules["_qa_datashim"] = shim  # importable by setup cells (fundamentals())
        shim.install(job["data"])

    def save():
        tmp = job["result_path"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(result, fh, allow_nan=False)
        os.replace(tmp, job["result_path"])  # never a half-written result file

    save()
    stub = _IPythonStub()
    # run in a real module registered as __main__, so classes the notebook defines can be
    # pickled (multiprocessing, library optimisers) as they can in Jupyter
    main_module = types.ModuleType("__main__")
    sys.modules["__main__"] = main_module
    ns = main_module.__dict__
    ns.update({"get_ipython": lambda: stub, "display": print})
    for i, src in enumerate(job["cells"]):
        t0 = time.time()
        cell = {"index": i, "status": "ok"}
        try:
            exec(compile(src, f"<cell {i}>", "exec"), ns)
        except BaseException as e:  # noqa: BLE001 - SystemExit/KeyboardInterrupt are errors too
            cell["status"] = "error"
            cell["error"] = f"{type(e).__name__}: {e}"[:1000]
            cell["traceback"] = traceback.format_exc()[-MAX_TRACEBACK:]
        cell["seconds"] = round(time.time() - t0, 3)
        result["cells"].append(cell)
        save()
        if cell["status"] == "error" and not job["continue_on_error"]:
            break
    outputs = {}
    names = list(job["outputs"])
    values = {}
    if TIMESERIES in names:  # every numeric time series (truncation test)
        names.remove(TIMESERIES)
        for n, v in timeseries_items(ns):
            values.setdefault(n, v)
    for name in names:
        if name in ns:
            values[name] = ns[name]
        else:
            outputs[name] = {"kind": "missing"}
    for name, value in values.items():
        try:
            outputs[name] = encode(value)
        except Exception as e:  # noqa: BLE001 - an odd object must not lose the whole run
            outputs[name] = {
                "kind": "unsupported",
                "type": type(value).__name__,
                "reason": f"{type(e).__name__}: {e}",
            }
    result.update(outputs=outputs, variables=inventory(ns), done=True)
    save()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # skip interpreter teardown (atexit hooks registered by the notebook)


if __name__ == "__main__":
    main()
