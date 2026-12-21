"""Sandbox for untrusted notebook code (section 6.4): isolation, limits, outputs."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from auditor.sandbox import (
    _DEAD_PROXY,
    network_namespace_available,
    run_cells,
    run_code,
    run_notebook,
)
from auditor.sandbox.notebook import REMOVED, notebook_cells, strip_ipython

POSIX = os.name == "posix"


def test_outputs_round_trip():
    code = """
import numpy as np, pandas as pd
idx = pd.date_range("2020-01-01", periods=4, freq="B")
ret = pd.Series([0.01, np.nan, -0.02, 0.005], index=idx, name="strategy")
frame = pd.DataFrame({"A": [1.0, 2.0], "B": [np.inf, 4.0]}, index=["x", "y"])
n, label, flag, nums = np.int64(7), "hello", True, [1, 2.5, None]
obj = object()
"""
    r = run_code(code, outputs=["ret", "frame", "n", "label", "flag", "nums", "obj", "nope"])
    assert r.ok, r.error
    idx = pd.date_range("2020-01-01", periods=4, freq="B")
    expected = pd.Series([0.01, np.nan, -0.02, 0.005], index=idx, name="strategy")
    pd.testing.assert_series_equal(r.outputs["ret"], expected, check_freq=False)
    f = r.outputs["frame"]
    assert list(f.columns) == ["A", "B"] and list(f.index) == ["x", "y"]
    assert np.isnan(f.loc["x", "B"]) and f.loc["y", "B"] == 4.0  # non-finite -> NaN
    assert (r.outputs["n"], r.outputs["label"], r.outputs["flag"]) == (7, "hello", True)
    assert r.outputs["nums"] == [1, 2.5, None]
    assert r.outputs["obj"] is None and "object" in r.output_notes["obj"]
    assert r.outputs["nope"] is None and r.output_notes["nope"] == "missing"
    names = {v["name"]: v for v in r.variables}
    assert names["ret"]["shape"] == [4] and "np" not in names


def test_stops_at_the_first_error_like_jupyter():
    cells = ["a = 1", "b = undefined_name", "c = 3"]
    r = run_cells(cells, outputs=["a", "c"])
    assert r.status == "error" and r.failed_cell == 1
    assert r.error.startswith("NameError") and "<cell 1>" in r.cells[1]["traceback"]
    assert len(r.cells) == 2 and r.outputs["a"] == 1 and r.outputs["c"] is None
    r = run_cells(cells, outputs=["c"], continue_on_error=True)
    assert r.status == "error" and len(r.cells) == 3 and r.outputs["c"] == 3


def test_timeout_kills_the_run_and_keeps_progress():
    r = run_cells(["x = 1", "while True:\n    pass"], timeout=3)
    assert r.status == "timeout" and r.seconds < 20
    assert r.cells and r.cells[0]["status"] == "ok"  # progress written after every cell


@pytest.mark.skipif(not POSIX, reason="memory limits need POSIX rlimits")
def test_memory_limit():
    r = run_code("x = bytearray(2 * 1024**3)", memory_mb=512)
    assert r.isolation["limits_enforced"]
    assert r.status in ("error", "killed")
    if r.status == "error":
        assert r.error.startswith("MemoryError")


def test_network_is_blocked():
    code = """
import socket, urllib.request
errors = []
for attempt in (lambda: socket.create_connection(("1.1.1.1", 80), timeout=2),
                lambda: urllib.request.urlopen("https://example.com", timeout=2)):
    try:
        attempt()
        errors.append("connected")
    except Exception as e:
        errors.append(type(e).__name__)
"""
    r = run_code(code, outputs=["errors"], timeout=60)
    assert r.ok, r.error
    assert "connected" not in r.outputs["errors"]
    assert r.isolation["network"] in ("namespace", "python_guard")


@pytest.mark.skipif(not network_namespace_available(), reason="no network namespaces here")
def test_network_namespace_stops_code_that_bypasses_the_python_guard():
    code = """
import _socket
s = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
s.settimeout(2)
try:
    s.connect(("1.1.1.1", 80))
    outcome = "connected"
except OSError as e:
    outcome = type(e).__name__
"""
    r = run_code(code, outputs=["outcome"], timeout=60)
    assert r.isolation["network"] == "namespace"
    assert r.outputs["outcome"] != "connected"


def test_environment_working_directory_and_files(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_SECRET_FOR_TEST", "do-not-leak")
    data = tmp_path / "prices.csv"
    data.write_text("a,b\n1,2\n")
    code = """
import os, pathlib
env_keys = sorted(os.environ)
proxies = sorted(f"{k}={v}" for k, v in os.environ.items() if k.lower().endswith("_proxy"))
cwd = os.getcwd()
home = os.environ["HOME"]
content = pathlib.Path("data/prices.csv").read_text()
"""
    r = run_code(code, outputs=["env_keys", "proxies", "cwd", "home", "content"],
                 files={"data/prices.csv": data}, keep_dir=True)  # fmt: skip
    assert r.ok, r.error
    assert "QA_SECRET_FOR_TEST" not in r.outputs["env_keys"]
    # No proxy of ours reaches the code: none at all in a network namespace; without one
    # (e.g. GitHub runners, where unshare is not allowed) only the dead proxy that blocks pip.
    proxies = r.outputs["proxies"]
    if network_namespace_available():
        assert proxies == []
    else:
        assert proxies and {p.split("=", 1)[1] for p in proxies} == {_DEAD_PROXY}
    assert os.path.realpath(r.outputs["cwd"]) == os.path.realpath(r.workdir)
    assert r.outputs["home"] == r.outputs["cwd"] or r.outputs["home"] == r.workdir
    assert r.outputs["content"] == "a,b\n1,2\n"
    r2 = run_code("x = 1")
    assert r2.workdir is None  # deleted unless keep_dir
    with pytest.raises(ValueError, match="inside the working directory"):
        run_code("x = 1", files={"../escape.csv": data})


def test_exits_are_reported():
    r = run_cells(["import sys", "sys.exit(3)"])
    assert r.status == "error" and r.error.startswith("SystemExit")
    r = run_code("import os\nos._exit(3)")
    assert r.status == "crashed" and r.returncode == 3 and "code 3" in r.note


def test_ipython_lines_are_neutralised_keeping_line_numbers():
    src = "%matplotlib inline\nimport math\nif True:\n    !pip install foo\n    y = 1\nz = 1/0"
    code, removed = strip_ipython(src)
    lines = code.splitlines()
    assert lines[0] == REMOVED and lines[3] == "    " + REMOVED
    assert removed == ["%matplotlib inline", "    !pip install foo"]
    assert strip_ipython("%%bash\nls") == ("", ["%%bash\nls"])  # other languages: dropped
    timed, gone = strip_ipython("%%time\nx = 1")  # body is Python: kept, line numbers too
    assert timed.splitlines() == [REMOVED, "x = 1"] and gone == ["%%time"]
    written, _ = strip_ipython("%%writefile helper.py\nVALUE = 3")
    r0 = run_cells([written, "import helper\nv = helper.VALUE"], outputs=["v"])
    assert r0.outputs["v"] == 3
    py2, gone = strip_ipython("import math\nfrom __future__ import division\nx = 1/2")
    assert run_code(py2, outputs=["x"]).outputs["x"] == 0.5 and len(gone) == 1
    r = run_code(code)
    assert r.error.startswith("ZeroDivisionError") and "line 6" in r.cells[0]["traceback"]


def test_run_notebook(tmp_path):
    nb = {
        "nbformat": 4, "nbformat_minor": 5, "metadata": {},
        "cells": [
            {"cell_type": "markdown", "source": ["# Title"], "metadata": {}},
            {"cell_type": "code", "source": ["%matplotlib inline\n", "import pandas as pd\n",
                                             "get_ipython().run_line_magic('load_ext', 'x')\n"],
             "metadata": {}, "outputs": [], "execution_count": None},
            {"cell_type": "code", "source": "returns = pd.Series([0.01, -0.01])\nprint('done')",
             "metadata": {}, "outputs": [], "execution_count": None},
        ],
    }  # fmt: skip
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(nb))
    cells, removed = notebook_cells(path)
    assert len(cells) == 2 and removed == ["%matplotlib inline"]
    r = run_notebook(path, outputs=["returns"])
    assert r.ok, r.error
    assert r.outputs["returns"].tolist() == [0.01, -0.01] and "done" in r.stdout
    assert r.removed_lines == ["%matplotlib inline"]
    with pytest.raises(ValueError, match="nbformat 4"):
        notebook_cells({"nbformat": 3, "cells": []})


def test_matplotlib_does_not_block():
    pytest.importorskip("matplotlib")
    r = run_code("import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.show()", timeout=120)
    assert r.ok, r.error


def test_uses_the_same_interpreter():
    r = run_code("import sys\nexe = sys.executable", outputs=["exe"])
    assert os.path.realpath(r.outputs["exe"]) == os.path.realpath(sys.executable)


def test_awkward_outputs_are_refused_or_kept_exactly():
    code = """
import numpy as np, pandas as pd
ny = pd.Series([1.0, 2.0, 3.0],
               index=pd.date_range("2024-03-08", periods=3, freq="D", tz="America/New_York"))
dates = pd.Series(pd.date_range("2020-01-01", periods=2))
text = pd.Series(["1.5", "2"])
mixed = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
arr = np.array([[1.0, np.inf], [3.0, 4.0]])
ints = pd.Series([1.5, 2.5], index=[10, 20])
"""
    r = run_code(code, outputs=["ny", "dates", "text", "mixed", "arr", "ints"])
    assert r.ok, (r.error, r.note)
    ny = r.outputs["ny"]
    assert str(ny.index.tz) == "America/New_York" and ny.index[2].hour == 0  # across DST
    assert ny.index[2] == pd.Timestamp("2024-03-10", tz="America/New_York")
    for name in ("dates", "text", "mixed"):
        assert r.outputs[name] is None and name in r.output_notes
    assert r.outputs["arr"].shape == (2, 2) and np.isnan(r.outputs["arr"][0, 1])
    assert "infinite" in r.output_notes["arr"]
    assert list(r.outputs["ints"].index) == [10, 20]


def test_notebook_files_cannot_corrupt_the_result_and_helpers_import(tmp_path):
    helper = tmp_path / "helpers.py"
    helper.write_text("def double(x):\n    return 2 * x\n")
    code = """
open("_result.json", "w").write("{")
from helpers import double
y = double(21)
"""
    r = run_code(code, outputs=["y"], files={"helpers.py": helper})
    assert r.ok, (r.error, r.note)
    assert r.outputs["y"] == 42


@pytest.mark.skipif(not network_namespace_available(), reason="no process namespaces here")
def test_processes_started_by_the_notebook_do_not_survive():
    import subprocess as sp

    marker = "314.159"
    code = f"""
import subprocess
subprocess.Popen(["sleep", "{marker}"], start_new_session=True)
"""
    r = run_code(code)
    assert r.ok
    r = run_cells([code, "while True:\n    pass"], timeout=3)
    assert r.status == "timeout"
    left = sp.run(["pgrep", "-f", f"sleep {marker}"], capture_output=True, text=True)
    assert left.stdout.strip() == ""


def test_without_namespaces_the_run_says_it_is_not_isolated(monkeypatch):
    import auditor.sandbox as sb

    monkeypatch.setattr(sb, "network_namespace_available", lambda: False)
    code = """
import os, socket
proxy = os.environ.get("https_proxy")
no_index = os.environ.get("PIP_NO_INDEX")
try:
    socket.create_connection(("1.1.1.1", 80), timeout=2)
    outcome = "connected"
except Exception as e:
    outcome = type(e).__name__
"""
    r = sb.run_code(code, outputs=["proxy", "no_index", "outcome"], timeout=60)
    assert r.ok, r.error
    assert r.isolation == {**r.isolation, "network": "python_guard", "network_isolated": False}
    assert r.outputs["outcome"] == "PermissionError"
    assert r.outputs["proxy"].startswith("http://127.0.0.1:") and r.outputs["no_index"] == "1"


def test_continuation_lines_are_not_mistaken_for_magics():
    src = 'x = (1\n!= 2)\ny = (7\n%3)\ns = """\n%not a magic\n"""\n%time z = 1'
    code, removed = strip_ipython(src)
    assert removed == ["%time z = 1"]
    r = run_code(code, outputs=["x", "y", "s"])
    assert r.ok, r.error
    assert r.outputs == {"x": True, "y": 1, "s": "\n%not a magic\n"}


def test_bad_timeout_is_refused():
    with pytest.raises(ValueError, match="timeout"):
        run_code("x = 1", timeout=float("inf"))


def test_timeseries_capture_includes_library_results():
    code = """
import pandas as pd
idx = pd.date_range("2020-01-01", periods=5, freq="B")
sig = pd.Series([0.0, 1, 1, 0, 1], index=idx)
labels = pd.Series(["a"] * 5, index=idx)  # not numeric: skipped
class TestResult:  # stands in for pybroker's result object
    portfolio = pd.DataFrame({"equity": [1.0, 1.1, 1.2, 1.1, 1.3]}, index=idx)
result = TestResult()
"""
    r = run_code(code, outputs=["*timeseries*"])
    assert r.ok, r.error
    assert set(r.outputs) == {"sig", "result.portfolio"}


def test_script_name_points_into_the_working_directory():
    # backtesting.py's plot() writes <sys.argv[0] without extension>.html; it must land in
    # the sandbox's directory, never next to the sandbox's own code
    r = run_code(
        "import os, sys\nname = sys.argv[0]\nwhere = os.path.abspath(name)\n"
        "inside = os.path.dirname(where) == os.getcwd()",
        outputs=["name", "inside"],
    )
    assert r.ok, r.error
    assert not os.path.isabs(r.outputs["name"]) and r.outputs["inside"] is True
