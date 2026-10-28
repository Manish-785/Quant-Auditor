"""Multi-turn environment (section 6.5): data stand-in, tools that work on any code, the
environment's rules, the teacher, scoring and reward."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from auditor.data import synthetic_prices
from auditor.env import score as es
from auditor.env import tools as T
from auditor.env.env import FINAL, AuditEnv, answer_errors
from auditor.env.teacher import trajectory
from auditor.inject import Degenerate, make_pair
from auditor.sandbox import run_code
from auditor.sandbox.data import build_store
from auditor.templates import TEMPLATES
from auditor.universe import ALL_TICKERS


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=1)


@pytest.fixture(scope="module")
def store(prices, tmp_path_factory):
    d = tmp_path_factory.mktemp("store")
    build_store(prices, d)
    return [str(d)]


SCRIPT = """import numpy as np
import yfinance as yf

px = yf.download("AAPL", start="2012-01-01", end="2016-01-01", auto_adjust=True)["Close"]
signal = (px > px.rolling(20{window}).mean()).astype(float)
weights = signal
pnl = (weights.shift(1) * px.pct_change()).fillna(0.0)
print(f"Sharpe: {{np.sqrt(252) * pnl.mean() / pnl.std():.2f}}")
"""


def _case(store, lookahead=False):
    return T.Case(cells=[SCRIPT.format(window=", center=True" if lookahead else "")],
                  stores=store)  # fmt: skip


# ------------------------------------------------------------------ data stand-in


def test_data_standin_layouts_cut_and_requests(store, prices):
    code = """
import pandas as pd
import yfinance as yf
one = yf.download("AAPL", start="2010-01-04", end="2010-01-09")
cols, n, last = list(one.columns), len(one), str(one.index[-1].date())
adj = yf.download("AAPL", start="2010-01-04", end="2010-01-09", auto_adjust=True)
ratio = float(adj["Close"].iloc[0] / one["Adj Close"].iloc[0])
two = yf.download(["AAPL", "MSFT"], start="2010-01-04", end="2010-01-09")
top = sorted(set(two.columns.get_level_values(0)))
h = yf.Ticker("MSFT").history(start="2010-01-04", end="2010-01-09")
tz = str(h.index.tz)
cut = yf.download("AAPL", start="2010-01-04")
cut_last = str(cut.index[-1].date())
try:
    yf.download("NOPE", start="2010-01-01")
except Exception as e:
    missing = type(e).__name__
partly = yf.download(["AAPL", "NOPE2"], start="2010-01-04", end="2010-01-09")["Close"]
partly_nan = bool(partly["NOPE2"].isna().all()) and not partly["AAPL"].isna().any()
period_n = len(yf.download("AAPL", period="1y"))
aware = yf.download("AAPL", start=pd.Timestamp("2010-01-04", tz="UTC"), end="2010-01-09")
n_aware = len(aware)
raw_hist = list(yf.Ticker("AAPL").history(start="2010-01-04", auto_adjust=False).columns)
many = yf.Tickers("AAPL MSFT")
many_n = len(many.tickers["MSFT"].history(start="2010-01-04", end="2010-01-09"))
renamed = yf.download("FB", start="2010-01-04", end="2010-01-09")["Close"].tolist()
meta = yf.download("META", start="2010-01-04", end="2010-01-09")["Close"].tolist()
"""
    pytest.importorskip("yfinance")
    names = ["cols", "n", "last", "ratio", "top", "tz", "cut_last", "missing", "partly_nan",
             "period_n", "n_aware", "raw_hist", "many_n", "renamed", "meta"]  # fmt: skip
    r = run_code(code, data={"stores": store, "cut": "2010-01-20"}, outputs=names)
    assert r.ok, r.error
    o = r.outputs
    assert o["cols"] == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    assert o["n"] == 5 and o["last"] == "2010-01-08"  # end is exclusive
    assert o["ratio"] == pytest.approx(1.0)  # auto_adjust: Close == Adj Close
    assert o["top"] == ["Adj Close", "Close", "High", "Low", "Open", "Volume"]
    assert o["tz"] == "America/New_York"
    assert pd.Timestamp(o["cut_last"]) <= pd.Timestamp("2010-01-20")
    assert o["missing"] == "MissingData"
    assert o["partly_nan"]  # a symbol missing from a list: NaN columns, as yfinance
    # period counts back from the end of the store, not from the cut: the cut run starts
    # where the full run starts (here the last year of the store, all after the cut)
    assert o["period_n"] == 0
    assert o["n_aware"] == 5  # tz-aware dates compare with the store's naive dates
    assert "Adj Close" in o["raw_hist"]
    assert o["many_n"] == 5
    assert o["renamed"] == o["meta"] and len(o["meta"]) == 5  # FB is served as META
    assert {"kind": "symbol", "symbol": "NOPE", "start": "2010-01-01", "end": None} in (
        r.data_requests
    )
    assert "AAPL" in r.data_served and "NOPE" not in r.data_served
    g = prices.xs("AAPL", level="ticker").loc["2010-01-04"]
    close_shown = run_code(code + "\nc = float(one['Adj Close'].iloc[0])",
                           data={"stores": store}, outputs=["c"]).outputs["c"]  # fmt: skip
    assert close_shown == pytest.approx(g["close"])  # adjusted close = our close


# ------------------------------------------------------------------ tools


def test_truncation_test_flags_lookahead_only(store):
    clean = T.truncation_test(_case(store))
    assert clean["tested"] and clean["changed"] == {} and clean["series_checked"] >= 3
    assert {"signal", "weights"} <= set(clean["decision_series"])
    flawed = T.truncation_test(_case(store, lookahead=True))
    assert {"signal", "weights", "pnl"} <= set(flawed["changed"])
    assert flawed["decision_changed"] == ["signal", "weights"]
    assert "px" not in flawed["changed"]  # the data itself is not "changed" before the cut
    # a centred 20-day window: the first changed date is 9 trading days before a cut
    first = pd.Timestamp(flawed["first_difference"]["weights"])
    assert first <= pd.Timestamp(flawed["changed"]["weights"][0])
    # code that reads no market data through the loaders: cutting tests nothing
    local = T.Case(cells=["import pandas as pd\nimport numpy as np\nidx = pd.bdate_range("
                          "'2010-01-01', periods=300)\nweights = pd.Series(np.ones(300), idx)"],
                   stores=store)  # fmt: skip
    assert T.truncation_test(local)["tested"] is False


def test_cuts_land_where_a_position_is_held():
    # positions held only in alternating 30-day blocks: a cut in a flat block cannot show a
    # look-ahead that a default of 0 masks, so every cut must end 5 held days
    idx = pd.bdate_range("2012-01-02", periods=600)
    held = (np.arange(600) // 30) % 2 == 1
    w = pd.DataFrame({"AAPL": held.astype(float)}, index=idx)
    noise = pd.DataFrame({"x": np.arange(600.0)}, index=idx)
    cuts = T._cut_dates({"weights": w, "data": noise}, 4)
    assert len(cuts) == 4
    for c in cuts:
        assert w.loc[:c, "AAPL"].iloc[-5:].eq(1.0).all(), c
    # no decision series: spread over all dates
    assert len(T._cut_dates({"data": noise}, 4)) == 4


def test_patch_and_run_applies_edits(store):
    case = _case(store, lookahead=True)
    line = next(i for i, ln in enumerate(case.code.splitlines(), 1) if "center=True" in ln)
    fixed = case.code.splitlines()[line - 1].replace(", center=True", "")
    r = T.patch_and_run(case, [{"line": line, "new": fixed}])
    assert r["after"]["status"] == "ok" and not r["identical_output"]
    assert r["printed_after"] == T.run_case(_case(store))["printed"]
    assert r["sharpe_change"]["series"] == "pnl" and r["sharpe_change"]["n_days"] > 900
    assert T.patch_and_run(case, [{"line": 999, "new": "x"}])["status"] == "invalid"
    assert T.patch_and_run(case, [{"line": True, "new": "x"}])["status"] == "invalid"
    assert T.patch_and_run(case, [{"line": 1, "new": "x"}] * 2)["status"] == "invalid"
    deleted = T.patch_and_run(case, [{"line": len(case.code.splitlines()), "new": ""}])
    assert deleted["printed_after"] == ""  # the print line removed


def test_positions_test_known_answer(store, prices):
    from auditor.engine import backtest
    from auditor.inject.effects import restrict
    from auditor.metrics import annual_turnover, break_even_bps, sharpe

    r = T.positions_test(_case(store), "weights", symbol="AAPL", start="2013-01-02")
    assert r["status"] == "ok", r
    px = pd.read_csv(f"{store[0]}/AAPL.csv", index_col=0, parse_dates=True)["adj_close"]
    px = px.loc["2012-01-01":"2015-12-31"]
    w = (px > px.rolling(20).mean()).astype(float).to_frame("AAPL")
    target = w.where(w.ne(w.shift(1)).any(axis=1))  # trade on changes, drift in between
    # the same positions through the engine directly, on the original prices
    aapl = prices[prices.index.get_level_values("ticker") == "AAPL"]
    days = aapl.index.get_level_values("date")
    window = aapl[(days >= w.index[0]) & (days <= w.index[-1])]
    later = restrict(backtest(target, window, fill="next_close"), "2013-01-02")
    same = restrict(backtest(target, window, fill="same_close"), "2013-01-02")
    assert r["sharpe_next_close_fill"] == pytest.approx(sharpe(later.net_returns), rel=1e-3)
    assert r["sharpe_same_bar_fill"] == pytest.approx(sharpe(same.net_returns), rel=1e-3)
    assert r["annual_turnover"] == pytest.approx(annual_turnover(later), rel=1e-3)
    be = break_even_bps(later)
    assert r["break_even_bps"] == (pytest.approx(be, rel=1e-3) if be > 0 else None)
    assert r["from"] == "2013-01-02" and r["n_days"] == len(later.net_returns)
    lo, hi = r["realistic_cost_bps"]
    assert 0 < lo <= hi < 100
    assert T.positions_test(_case(store), "weights")["status"] == "invalid"  # needs a symbol
    assert T.positions_test(_case(store), "weights; x", "AAPL")["status"] == "invalid"
    assert T.positions_test(_case(store), "weights", "AAPL", start="soon")["status"] == "invalid"


# ------------------------------------------------------------------ environment


def test_a_finding_without_a_line_in_the_code_is_kept_with_no_line(store):
    """A flaw can be an absence (no cost code at all): the answer is accepted, the line is
    recorded as none (never a correct line), and the verdict counts."""
    env = AuditEnv(_case(store), max_calls=1)
    env.reset()
    f = {"flaw_type": "COSTS_MISSING", "line": 999, "severity": "unknown", "evidence_call": 0,
         "explanation": "No trading costs are charged anywhere."}  # fmt: skip
    out = json.loads(env.step(FINAL, {"verdict": "flawed", "findings": [f, {**f, "line": 2}]}))
    assert out["status"] == "submitted" and "recorded as no line" in out["note"]
    assert [g["line"] for g in env.answer["findings"]] == [None, 2]
    s = es.score_episode(env.answer, {"verdict": "flawed", "findings": {
        "COSTS_MISSING": {"spans": [[1, 3]], "severity": "low"}}}, env.calls)  # fmt: skip
    assert s["valid"] and s["verdict_correct"]


def test_environment_rules(store):
    env = AuditEnv(_case(store), max_calls=1)
    msgs = env.reset()
    assert "Sharpe:" in msgs[1]["content"] and "\n1| import numpy" in msgs[1]["content"]
    assert "unknown tool" in env.step("rm_rf", {})
    assert "not JSON" in env.step("truncation_test", "{bad")
    assert "unexpected" in env.step("truncation_test", {"n_cuts": 50})  # not a tool argument
    assert "missing" in env.step("positions_test", {})
    assert env.calls == []  # rejected arguments run nothing and cost nothing
    assert json.loads(env.step("truncation_test", {}))["call"] == 1
    assert "budget" in env.step("positions_test", {"variable": "weights", "symbol": "AAPL"})
    finding = {"flaw_type": "LOOKAHEAD_SHIFT", "line": 99, "severity": "high",
               "evidence_call": 2, "explanation": "x"}  # fmt: skip
    bad = {"verdict": "flawed", "findings": [finding], "trust_grade": "F"}
    problems = json.loads(env.step(FINAL, bad))["problems"]
    assert any("evidence_call" in p for p in problems)
    assert not any("line" in p for p in problems)  # a line outside the code is not an error
    assert not env.done
    assert json.loads(env.step(FINAL, {"verdict": "clean", "findings": [],
                                       "trust_grade": "A"}))["status"] == "submitted"  # fmt: skip
    assert env.done
    assert answer_errors({"verdict": "clean", "findings": [{}], "trust_grade": "A"}, 5, 0)
    ok = {"flaw_type": "COSTS_MISSING", "line": 3, "severity": "medium", "evidence_call": 0,
          "explanation": "x"}  # fmt: skip
    assert not answer_errors({"verdict": "flawed", "findings": [ok], "trust_grade": "C"}, 5, 0)
    # the trust grade is set by the rule, never a reason to reject an answer
    assert not answer_errors({"verdict": "flawed", "findings": [ok], "trust_grade": "B"}, 5, 0)
    assert not answer_errors({"verdict": "flawed", "findings": [ok]}, 5, 0)
    assert answer_errors({"verdict": "flawed", "findings": [{**ok, "line": True}],
                          "trust_grade": "C"}, 5, 0)  # fmt: skip
    assert answer_errors({"verdict": "flawed", "findings": [{**ok, "explanation": "x" * 401}],
                          "trust_grade": "C"}, 5, 0)  # fmt: skip


def test_environment_sets_the_trust_grade(store):
    env = AuditEnv(_case(store), runnable=False)
    env.reset()
    finding = {"flaw_type": "COSTS_MISSING", "line": 3, "severity": "unknown",
               "evidence_call": 0, "explanation": "no cost line"}  # fmt: skip
    obs = json.loads(env.step(FINAL, {"verdict": "flawed", "findings": [finding],
                                      "trust_grade": "A"}))  # fmt: skip
    assert obs["status"] == "submitted" and obs["trust_grade"] == "C" and "note" in obs
    assert env.answer["trust_grade"] == "C"  # unknown counts as medium


def test_text_tool_calls_and_answers_are_recovered(store):
    import importlib.util
    from pathlib import Path

    from auditor.env.parsing import answer_from_text, calls_from_text

    # raw line breaks inside a string (code in an edit): the server's parser gives up
    raw = '<tool_call>\n{"name": "patch_and_run", "arguments": {"edits": [{"line": 3, ' \
          '"new": "a = 1\n    b = 2"}]}}\n</tool_call>'  # fmt: skip
    ((name, args),) = calls_from_text(raw)[0]
    assert name == "patch_and_run" and args["edits"][0]["new"] == "a = 1\n    b = 2"
    assert calls_from_text('<tool_call>{"name": "x", "arguments": {"a": }}</tool_call>')[1]
    fenced = 'Final:\n```json\n{"verdict": "clean", "findings": [], "trust_grade": "A"}\n```'
    assert answer_from_text(fenced)["verdict"] == "clean"
    assert answer_from_text("The audit is complete and submitted.") is None

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("run_agent", root / "scripts" / "run_agent.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    replies = iter([
        {"content": "<tool_call>\n{\"name\": \"truncation_test\", \"arguments\": {}}"},
        {"content": "The audit is complete."},
        {"content": '<tool_call>{"name": "submit_audit", "arguments": {"verdict": "clean", '},
        {"content": '```json\n{"verdict": "clean", "findings": []}\n```'},
    ])  # fmt: skip
    env = AuditEnv(_case(store), runnable=False)
    msgs = ra.run_episode(env, lambda m: next(replies))
    assert env.done and env.answer["trust_grade"] == "A"
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "truncation_test"  # recovered
    assert msgs[3]["role"] == "tool"
    feedback = [m["content"] for m in msgs if m["role"] == "user"][1:]
    assert feedback[0] == ra.NOTHING_SUBMITTED
    assert feedback[1].startswith("Your tool call could not be read")


def test_tool_errors_do_not_end_the_episode(store, monkeypatch):
    env = AuditEnv(_case(store))
    env.reset()

    def broken(case):
        raise KeyError("boom")

    monkeypatch.setitem(T.TOOLS, "truncation_test", broken)
    obs = json.loads(env.step("truncation_test", {}))
    assert obs["status"] == "tool_error" and "boom" in obs["error"] and not env.done


# ------------------------------------------------------------------ teacher, scoring, reward


def _pair(name, flaws, prices):
    for seed in range(20):
        try:
            return make_pair(TEMPLATES[name], flaws, seed, prices).items()
        except Degenerate:
            continue
    raise RuntimeError(name)


@pytest.mark.parametrize("name, flaws", [("ma_crossover", ("LOOKAHEAD_SHIFT",)),
                                         ("momentum", ("SAME_BAR_FILL",)),
                                         ("reversal", ("COSTS_MISSING",))])  # fmt: skip
def test_teacher_answers_the_labels_with_grounded_evidence(prices, store, name, flaws):
    flawed, control = json.loads(json.dumps(_pair(name, flaws, prices)))
    for item, partner in ((flawed, control), (control, flawed)):
        tr = trajectory(item, partner, stores=store)
        s = es.score_episode(tr["answer"], es.labels(item), tr["calls"])
        assert s["verdict_correct"] and not s["false_alarm"] and s["grounded"]
        assert all(s["line_correct"].values()) and all(s["severity_correct"].values())
        assert set(s["pred_types"]) == set(s["true_types"])
        roles = [m["role"] for m in tr["messages"]]
        assert roles[:2] == ["system", "user"] and roles[-1] == "assistant"
        assert tr["messages"][-1]["tool_calls"][0]["function"]["name"] == FINAL
    # the code run in the sandbox (prices through the data stand-in) prints what the same
    # code prints when run in-process on the prices (the engine twin can differ slightly:
    # it rebalances only on change, the code's pandas cell every day)
    from auditor.env.cases import item_case
    from auditor.templates.base import execute

    printed = T.run_case(item_case(flawed, stores=store))["printed"]
    shown = float(re.search(r"Sharpe: (-?\d+\.\d+)", printed).group(1))
    assert shown == pytest.approx(float(execute(flawed["code"], prices)["sharpe"]), abs=0.005)


def test_teacher_reads_the_truncation_test_by_reported_period():
    from auditor.env.teacher import _clean_summary, reported_changes

    obs = {"tested": True, "changed": {"weights": ["2013-06-03"], "net_returns": ["2013-06-03"],
                                       "label": ["2016-02-01", "2017-03-01"]},
           "decision_changed": ["weights"]}  # fmt: skip
    # positions change only at a cut before the reported period: a parameter search
    assert reported_changes(obs, "2015-01-01") == {}
    text = _clean_summary(obs, "2015-01-01")
    assert "weights, net_returns change only at cuts before the reported period" in text
    assert "label change but no position does" in text
    # the same change inside the reported period is look-ahead, never a clean summary
    assert reported_changes(obs, "2013-01-01") == {"weights": "2013-06-03"}
    with pytest.raises(ValueError, match="clean item"):
        _clean_summary(obs, "2013-01-01")


def test_teacher_states_the_truncation_test_next_to_the_report_start():
    from auditor.env.teacher import _truncation_line

    early = {"tested": True, "changed": {"weights": ["2013-06-03"], "label": ["2016-02-01"]},
             "decision_changed": ["weights"]}  # fmt: skip
    line = _truncation_line(early, "2015-01-01")
    assert "only at cuts 2013-06-03, before the report starts (2015-01-01)" in line
    assert "label change but no position does" in line
    assert "inside the reported period (from 2013-01-01)" in _truncation_line(early, "2013-01-01")
    assert _truncation_line({"tested": True, "changed": {}}, None).endswith("nothing depends "
                                                                            "on later data.")  # fmt: skip


def test_teacher_checklist_decides_before_answering_alike_on_both_items(prices):
    """v4: one line per place the reading covered, the same lines on the flawed item and its
    control except at the flaw, ending with the verdict (checked on every gen-v2 pair in the
    build; here on three generated pairs)."""
    from auditor.env.teacher import checklist

    for name, flaws in (("ma_crossover", ("COSTS_MISSING", "SAME_BAR_FILL")),
                        ("ml_logistic", ("FWD_LABEL_OVERLAP",)),
                        ("ma_crossover", ("IN_SAMPLE_REPORT",))):  # fmt: skip
        flawed, control = json.loads(json.dumps(_pair(name, flaws, prices)))
        a, b = checklist(flawed).splitlines(), checklist(control).splitlines()
        assert a[0] == b[0] == "Going through each place:" and len(a) == len(b)
        assert b[-1] == "No flaw." and all(ln.endswith(": ok") for ln in b[1:-1])
        assert sorted(re.findall(r"([A-Z_]{6,}) \(line", a[-1])) == sorted(flaws)
        differ = [x for x, y in zip(a[1:-1], b[1:-1], strict=True)
                  if re.sub(r"\(lines? [\d-]+\)", "", x) != re.sub(r"\(lines? [\d-]+\)", "", y)]  # fmt: skip
        assert len(differ) == len(flaws)


def test_score_and_reward_known_answers():
    label = {"verdict": "flawed",
             "findings": {"SAME_BAR_FILL": {"spans": [[10, 10]], "severity": "low"}}}  # fmt: skip
    calls = [{"tool": "patch_and_run", "observation": {"changed_lines": ["-Sharpe: 0.32"]}}]
    good = {"verdict": "flawed", "trust_grade": "B", "findings": [
        {"flaw_type": "SAME_BAR_FILL", "line": 10, "severity": "low", "evidence_call": 1,
         "explanation": "Sharpe 0.32 before the fix."}]}  # fmt: skip
    s = es.score_episode(good, label, calls)
    assert s["grounded"] and es.reward(s) == pytest.approx(1 + 0.5 + 0.25 + 0.25 - 0.05)
    invented = {**good, "findings": [{**good["findings"][0], "explanation": "Sharpe 9.99."}]}
    s_inv = es.score_episode(invented, label, calls)
    assert not s_inv["grounded"] and es.reward(s_inv) == pytest.approx(es.reward(s) - 0.5)
    flipped = {**good, "findings": [{**good["findings"][0], "explanation": "Sharpe -0.32."}]}
    assert not es.score_episode(flipped, label, calls)["grounded"]  # the sign counts
    unmeasured = {**good, "findings": [{**good["findings"][0], "severity": "unknown"}]}
    assert es.score_episode(unmeasured, label, calls)["severity_correct"] == {
        "SAME_BAR_FILL": False}  # fmt: skip
    assert es.score_episode(unmeasured, label, calls, runnable=False)["severity_correct"] == {}
    clean_label = {"verdict": "clean", "findings": {}}
    alarm = es.score_episode(good, clean_label, calls)
    assert alarm["false_alarm"] and es.reward(alarm) == pytest.approx(-2 - 0.5 - 0.05)
    assert es.reward(es.score_episode(None, label, [])) == -1.0
    clean = {"verdict": "clean", "findings": [], "trust_grade": "A"}
    np.testing.assert_allclose(es.reward(es.score_episode(clean, clean_label, [])), 1.0)


def test_code_only_mode(prices, store):
    flawed, control = json.loads(json.dumps(_pair("momentum", ("SAME_BAR_FILL",), prices)))
    tr = trajectory(flawed, control, runnable=False, stores=store)
    assert tr["calls"] == [] and "could not be run" in tr["messages"][1]["content"]
    f = tr["answer"]["findings"][0]
    assert f["evidence_call"] == 0 and f["severity"] == "unknown"
    from auditor.env.cases import item_case

    s = es.score_episode(tr["answer"], es.labels(flawed), [], code=item_case(flawed).code,
                         runnable=False)  # fmt: skip
    assert s["verdict_correct"] and s["grounded"] and s["severity_correct"] == {}
    env = AuditEnv(item_case(flawed, stores=store), runnable=False)
    env.reset()
    assert json.loads(env.step("truncation_test", {}))["status"] == "unavailable"
    measured_unknown = {"verdict": "flawed", "trust_grade": "C", "findings": [
        {**f, "evidence_call": 1}]}  # fmt: skip
    assert any("unknown" in p for p in answer_errors(measured_unknown, 99, 1))


def test_draft_output_schema_matches_the_submit_tool():
    from pathlib import Path

    from auditor.env.env import TOOL_SPECS

    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "schemas" / "auditor_v4_draft.json").read_text())
    spec = next(t["function"]["parameters"] for t in TOOL_SPECS
                if t["function"]["name"] == FINAL)  # fmt: skip
    assert {k: v for k, v in schema.items() if k in spec} == spec


def test_truncation_from_the_report_start_ignores_an_earlier_parameter_search(prices, store):
    """A clean strategy that picks its parameters on data before the reported period can change
    its early positions when the data are cut before the split (the search sees less data);
    with ``start`` only the reported period is tested and nothing is listed, while a real
    look-ahead is still caught."""
    from auditor.env.cases import item_case

    _, searched = json.loads(json.dumps(_pair("momentum", ("IN_SAMPLE_REPORT",), prices)))
    assert searched["params"]["OPTIMIZE"] and searched["knobs"]["oos_start"]
    start = searched["metrics"]["report_start"]
    clean = T.truncation_test(item_case(searched, stores=store), start=start)
    assert clean["tested"] and clean["from"] == start and clean["decision_changed"] == []
    assert all(c >= start for c in clean["cuts"])
    flawed, control = json.loads(json.dumps(_pair("momentum", ("LOOKAHEAD_SHIFT",), prices)))
    start = control["metrics"]["report_start"]
    assert T.truncation_test(item_case(flawed, stores=store), start=start)["decision_changed"]
    assert T.truncation_test(item_case(control, stores=store), start=start)["decision_changed"] == []
    bad = T.truncation_test(item_case(control, stores=store), start="not a date")
    assert bad["status"] == "invalid"
