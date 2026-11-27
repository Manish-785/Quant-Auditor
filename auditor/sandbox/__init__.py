"""Run untrusted notebook code in a separate, limited process (the design notes section 6.4).

For the real notebooks of weeks 3 and 6 (and any code we did not write). Each run:

* gets a **fresh temporary working directory** (deleted afterwards unless ``keep_dir``) holding
  only the ``files`` you copy in; it is the current directory, ``HOME`` and ``TMPDIR``, and
  modules placed there are importable (as next to a notebook). This is not a filesystem
  jail: the code can still read any file your user can (e.g. ``~/.ssh`` or the repo's
  ``.env``), and what it reads can come back through outputs and stdout. Run notebooks from
  public sources only;
* gets a **minimal environment**: no API keys or other variables of ours (only ``PATH``,
  locale, thread counts set to 1, a non-interactive matplotlib backend, and what is needed to
  find the installed packages: ``PYTHONUSERBASE``, and ``PYTHONPATH``/``LD_LIBRARY_PATH``/
  conda/venv variables if set);
* has **no network** where Linux namespaces work (``isolation["network"] == "namespace"``):
  ``unshare --user --net --pid`` gives the process no interface but loopback, and its own
  process tree, so every process it starts dies with it. Elsewhere (Windows, macOS, Linux
  with unprivileged namespaces disabled, e.g. Ubuntu 24.04's default AppArmor setting) the
  run is **not isolated** (``"python_guard"``): Python's socket functions refuse internet
  connections and the proxy variables point at a closed port (stops pip, curl and most
  libraries), but C extensions and child processes can still connect. Callers that need
  isolation must check ``isolation["network_isolated"]``;
* has **limits**: wall-clock ``timeout`` (the run is killed, also on Ctrl-C; in namespace mode
  with every process it started, otherwise processes that left its process group survive),
  and on Linux
  address space (``memory_mb``), CPU seconds (``timeout`` + 5) and file size, soft = hard so
  the code cannot raise them. They apply per process: workers a notebook starts (joblib,
  multiprocessing) each get the same limits;
* runs the cells in order in one namespace and stops at the first error (unless
  ``continue_on_error``), as Jupyter does;
* returns the requested ``outputs`` as JSON, never pickled (unpickling untrusted data would
  run its code in our process): numbers, strings, booleans, lists of those, and numeric or
  boolean Series, DataFrames and 1-D/2-D arrays (dates, text and durations are refused, not
  converted; infinite values become NaN, counted in ``output_notes``; a MultiIndex comes
  back as text; column names as strings), plus an inventory of the variables left in the
  namespace, which helps find the return series.

Statuses: ``ok``; ``error`` (a cell raised); ``timeout``; ``killed`` (a signal: a limit was hit,
or native code crashed); ``crashed`` (the process ended without finishing, e.g. ``os._exit``).
"""

from __future__ import annotations

import functools
import json
import math
import os
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from auditor.sandbox.data import default_stores
from auditor.sandbox.notebook import notebook_cells

CHILD = Path(__file__).with_name("_child.py")
SHIM = Path(__file__).with_name("datashim.py")
DEFAULT_TIMEOUT = 600.0
DEFAULT_MEMORY_MB = 4096
DEFAULT_FILE_MB = 512
MAX_STREAM_CHARS = 20_000
_UNSHARE = ["--user", "--map-root-user", "--net", "--pid", "--fork", "--kill-child"]
# sh is PID 1 of the new namespace; Python runs as its child, so signals and limits behave
# normally (PID 1 ignores most signals), and when sh exits every process left is killed
_SHELL = ["sh", "-c", '"$@"; exit $?', "sh"]
_PASS_THROUGH = ("PYTHONPATH", "LD_LIBRARY_PATH", "CONDA_PREFIX", "VIRTUAL_ENV",
                 "SYSTEMROOT", "WINDIR")  # fmt: skip
_DEAD_PROXY = "http://127.0.0.1:9"  # discard port: connections are refused


@dataclass
class SandboxResult:
    status: str  # ok | error | timeout | killed | crashed
    cells: list[dict[str, Any]]
    outputs: dict[str, Any]
    variables: list[dict[str, Any]]
    stdout: str
    stderr: str
    seconds: float
    isolation: dict[str, Any]
    removed_lines: list[str] = field(default_factory=list)
    returncode: int | None = None
    output_notes: dict[str, str] = field(default_factory=dict)  # missing/unsupported/inf
    workdir: str | None = None  # kept only with keep_dir=True
    note: str | None = None  # why a run is "crashed" or "killed"
    data_requests: list[dict[str, Any]] = field(default_factory=list)  # data not in the store
    data_served: list[str] = field(default_factory=list)  # symbols the stand-in served

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def failed_cell(self) -> int | None:
        return next((c["index"] for c in self.cells if c["status"] == "error"), None)

    @property
    def error(self) -> str | None:
        c = next((c for c in self.cells if c["status"] == "error"), None)
        return None if c is None else c["error"]


@functools.lru_cache(maxsize=1)
def network_namespace_available() -> bool:
    """True if ``unshare --user --map-root-user --net --pid --fork`` works here (Linux with
    unprivileged user namespaces)."""
    exe = shutil.which("unshare")
    if not sys.platform.startswith("linux") or exe is None:
        return False
    try:
        done = subprocess.run([exe, *_UNSHARE, "true"], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def _environment(workdir: Path, isolated: bool, allow_network: bool) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "TEMP": str(workdir),
        "TMP": str(workdir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(workdir / ".matplotlib"),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUSERBASE": site.getuserbase(),  # packages installed with pip --user
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.update({k: os.environ[k] for k in _PASS_THROUGH if k in os.environ})
    if not allow_network and not isolated:
        for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                    "ALL_PROXY"):  # fmt: skip
            env[key] = _DEAD_PROXY
        env["PIP_NO_INDEX"] = "1"
    return env


def _decode_index(enc: dict[str, Any]) -> pd.Index:
    if enc["kind"] == "datetime":
        if enc.get("tz"):
            utc = pd.DatetimeIndex(pd.to_datetime(enc["values"], utc=True))
            try:
                return utc.tz_convert(enc["tz"])
            except Exception:  # noqa: BLE001 - an unknown zone name: keep the instants in UTC
                return utc
        return pd.DatetimeIndex(pd.to_datetime(enc["values"]))
    if enc["kind"] == "integer":
        return pd.Index(enc["values"], dtype="int64")
    if enc["kind"] == "number":
        return pd.Index(np.array([np.nan if v is None else v for v in enc["values"]], dtype=float))
    return pd.Index(enc["values"], dtype=object)


def _float(values: list) -> np.ndarray:
    def num(v: Any) -> float:
        return np.nan if v is None else v

    return np.array(
        [[num(v) for v in row] if isinstance(row, list) else num(row) for row in values],
        dtype=float,
    )


def decode(enc: dict[str, Any]) -> Any:
    """Python value of one encoded output (Series/DataFrame/array of floats, scalars; ``None``
    for a missing or unsupported output, whose reason goes to ``output_notes``)."""
    kind = enc["kind"]
    if kind == "value":
        return enc["value"]
    if kind == "array":
        return _float(enc["values"]).reshape(enc["shape"])
    if kind == "series":
        return pd.Series(_float(enc["values"]), index=_decode_index(enc["index"]), name=enc["name"])
    if kind == "frame":
        vals = _float(enc["values"]).reshape(len(enc["index"]["values"]), len(enc["columns"]))
        return pd.DataFrame(vals, index=_decode_index(enc["index"]), columns=enc["columns"])
    return None


def _decode_all(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    outputs, notes = {}, {}
    for name, enc in raw.items():
        try:
            outputs[name] = decode(enc)
        except Exception as e:  # noqa: BLE001 - one odd output must not lose the run
            outputs[name] = None
            notes[name] = f"could not decode: {type(e).__name__}: {e}"
            continue
        if enc["kind"] == "missing":
            notes[name] = "missing"
        elif enc["kind"] == "unsupported":
            notes[name] = f"{enc['type']}: {enc['reason']}"
        elif enc.get("n_inf"):
            notes[name] = f"{enc['n_inf']} infinite values returned as NaN"
    return outputs, notes


def _requests(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Distinct missing-data requests the data stand-in recorded, and the symbols it served."""
    if not path.exists():
        return [], []
    seen, out, served = set(), [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if req.get("kind") == "served":
            if req.get("symbol") not in served:
                served.append(req.get("symbol"))
            continue
        key = json.dumps(req, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(req)
    return out, served


def _tail(path: Path) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 4 * MAX_STREAM_CHARS))
        text = fh.read().decode("utf-8", errors="replace")
    return text if len(text) <= MAX_STREAM_CHARS else "...\n" + text[-MAX_STREAM_CHARS:]


def _kill(proc: subprocess.Popen) -> None:
    """Kill the run's process group (POSIX) or the process (Windows: children it started may
    survive). In a namespace, killing ``unshare`` takes the whole process tree with it."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _signal_of(returncode: int | None, namespace: bool) -> int | None:
    if returncode is None:
        return None
    if returncode < 0:
        return -returncode
    if namespace and 128 < returncode <= 128 + 64:  # reported by sh as 128 + signal
        return returncode - 128
    return None


def run_cells(
    cells: Sequence[str],
    outputs: Sequence[str] = (),
    timeout: float = DEFAULT_TIMEOUT,
    memory_mb: int = DEFAULT_MEMORY_MB,
    file_mb: int = DEFAULT_FILE_MB,
    files: Mapping[str, str | Path] | None = None,
    continue_on_error: bool = False,
    allow_network: bool = False,
    keep_dir: bool = False,
    removed_lines: Sequence[str] = (),
    python: str | None = None,
    data: Mapping[str, Any] | None = None,
) -> SandboxResult:
    """Run ``cells`` in the sandbox. ``files`` maps a relative name in the working directory to
    a file to copy there (data or helper modules the notebook uses). ``result.outputs`` holds
    the decoded ``outputs``; one that is missing or cannot be encoded is ``None``, with the
    reason in ``result.output_notes``.

    ``python``: the interpreter to run the code with (default: ours). Notebooks written
    against older library versions need their own environment (e.g. pandas 2.2, numpy 1.26,
    plotly < 6 for vectorbt). ``data``: install the market-data stand-in
    (:mod:`auditor.sandbox.datashim`) with these options: ``stores`` (directories, default
    :func:`auditor.sandbox.data.default_stores`) ``cut`` (date: no data after it) and ``fundamentals`` (the fundamentals table's CSV, served
cut by ``available_from``). Data the
    stores do not have is listed in ``result.data_requests``."""
    ok = isinstance(timeout, int | float) and not isinstance(timeout, bool)
    if not (ok and math.isfinite(timeout) and timeout > 0):
        raise ValueError("timeout must be a positive number of seconds")
    root = Path(tempfile.mkdtemp(prefix="qa-sandbox-"))
    workdir = root / "work"  # the notebook's directory; control files stay outside it
    workdir.mkdir()
    try:
        for name, src in (files or {}).items():
            dest = (workdir / name).resolve()
            if Path(name).is_absolute() or workdir.resolve() not in dest.parents:
                raise ValueError(f"file name {name!r} must stay inside the working directory")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        result_path = root / "_result.json"
        job = {
            "cells": list(cells),
            "outputs": list(outputs),
            "memory_mb": int(memory_mb),
            "cpu_seconds": int(math.ceil(timeout)) + 5,
            "file_mb": int(file_mb),
            "continue_on_error": bool(continue_on_error),
            "allow_network": bool(allow_network),
            "result_path": str(result_path),
            "data": None
            if data is None
            else {
                "shim": str(SHIM),
                "stores": list(data.get("stores") or default_stores()),
                "cut": None if data.get("cut") is None else str(pd.Timestamp(data["cut"]).date()),
                "fundamentals": None if data.get("fundamentals") is None
                else str(data["fundamentals"]),  # fmt: skip
                "requests_path": str(root / "_requests.jsonl"),
            },
        }
        (root / "_job.json").write_text(json.dumps(job), encoding="utf-8")
        cmd = [python or sys.executable, "-B", str(CHILD), str(root / "_job.json")]
        namespace = not allow_network and network_namespace_available()
        if namespace:
            cmd = [shutil.which("unshare"), *_UNSHARE, *_SHELL, *cmd]
        network = "namespace" if namespace else "python_guard"
        isolation = {
            "network": "allowed" if allow_network else network,
            "network_isolated": namespace,
            "timeout": timeout,
            "memory_mb": memory_mb,
        }
        posix = os.name == "posix"
        t0 = time.time()
        timed_out = False
        with open(root / "_stdout.txt", "wb") as out, open(root / "_stderr.txt", "wb") as err:
            proc = subprocess.Popen(
                cmd,
                cwd=workdir,
                env=_environment(workdir, namespace, allow_network),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=posix,
                creationflags=0 if posix else subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill(proc)
            except BaseException:  # Ctrl-C or any error here: never leave the run behind
                _kill(proc)
                raise
            if posix:  # leftovers in the process group (namespace runs have none)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
        seconds = time.time() - t0
        note = None
        try:
            res = json.loads(result_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            res = {}
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            res, note = {}, f"unreadable result file: {e}"
        isolation["limits_enforced"] = res.get("limits_enforced", [])
        cells_out = res.get("cells", [])
        sig = _signal_of(proc.returncode, namespace)
        if timed_out:
            status = "timeout"
        elif res.get("done"):
            status = "error" if any(c["status"] == "error" for c in cells_out) else "ok"
        elif sig is not None:
            status = "killed"
            note = note or f"killed by signal {sig} (a limit was hit, or native code crashed)"
        else:
            status = "crashed"
            note = note or f"process ended with code {proc.returncode} before finishing"
        outs, notes = _decode_all(res.get("outputs", {}))
        requests, served = _requests(root / "_requests.jsonl")
        return SandboxResult(
            status=status,
            cells=cells_out,
            outputs=outs,
            variables=res.get("variables", []),
            stdout=_tail(root / "_stdout.txt"),
            stderr=_tail(root / "_stderr.txt"),
            seconds=seconds,
            isolation=isolation,
            removed_lines=list(removed_lines),
            returncode=proc.returncode,
            output_notes=notes,
            workdir=str(workdir) if keep_dir else None,
            note=note,
            data_requests=requests,
            data_served=served,
        )
    finally:
        if not keep_dir:
            shutil.rmtree(root, ignore_errors=True)


def run_code(code: str, **kwargs: Any) -> SandboxResult:
    return run_cells([code], **kwargs)


def run_notebook(path: str | Path, **kwargs: Any) -> SandboxResult:
    """Run a ``.ipynb`` file's code cells (IPython-only lines removed; see
    :mod:`auditor.sandbox.notebook`)."""
    cells, removed = notebook_cells(path)
    return run_cells(cells, removed_lines=removed, **kwargs)
