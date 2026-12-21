"""A fixed rule-based auditor: the floor a learned auditor must beat (no model, no tools).

The rules were written from the flaw definitions in the auditor's system prompt
(:data:`auditor.env.env.SYSTEM_PROMPT`), one or two checks per flaw type, without reading the
template source; they were adjusted on the train templates' items only. They read the code
(and what it printed, when it ran) as text and answer in the environment's format: verdict,
findings with flaw type and line, severity "unknown" and evidence 0 (the code alone).

    answer = audit(code)            # submit_audit arguments
    message = rules_message(code)   # the same as a submit_audit tool call (run_agent.py)

Checks (``CHECKS``), each on the code with comments removed:

- ``COSTS_MISSING``: no cost term anywhere (cost, commission, fee, slippage, bps,
  transaction), a cost set to zero or defined and never used, or a library backtest call
  without its cost argument (backtesting.py ``commission``, vectorbt ``fees``, backtrader
  ``setcommission``).
- ``SAME_BAR_FILL`` / ``LOOKAHEAD_SHIFT`` (timing): the lag between a signal and the
  close-to-close return it earns, followed through assignments: lag 0 earns the return of the
  bar the signal was computed on (look-ahead), lag 1 trades at the close of the signal's bar
  (same-bar fill). Library fills at the signal's close (``trade_on_close=True``,
  ``cheat_on_close``) are same-bar fills.
- ``LOOKAHEAD_SHIFT``: a negative shift (``shift(-n)``, ``diff(-n)``, ``pct_change(-n)``) or a
  centred window outside a label, i.e. a feature or signal that reads later data.
- ``FWD_LABEL_OVERLAP``: a forward-looking label (a negative shift) and a train/test split by
  position or date with no gap (purge/embargo) between the train end and the test start.
- ``SHUFFLED_CV``: ``shuffle=True``, ``ShuffleSplit``, ``train_test_split`` without
  ``shuffle=False``, or rows sampled at random.
- ``FULL_SAMPLE_FIT``: an estimator, scaler or regression fitted on data not restricted to a
  training window, or a statistic (mean, std, var, cov, quantile...) of a whole series used to
  build a signal (not a rolling or expanding one).
- ``HINDSIGHT_UNIVERSE``: a hand-picked list of tickers made mostly of today's best-known
  winners, or a universe chosen by its performance over the whole sample.
- ``IN_SAMPLE_REPORT``: a parameter search (a grid, ``optimize``, a best-by-metric pick) with
  no held-out period the result is reported on.
- ``PUBLICATION_LAG``: fundamental data dated by the end of the period it describes (period
  end, fiscal date) with no filing or availability date in the code.
"""

from __future__ import annotations

import io
import json
import re
import tokenize
from collections.abc import Callable
from typing import Any

MAX_FINDINGS = 8

Finding = tuple[str, int, str]  # flaw type, line (1-based), explanation


# --- reading the code -------------------------------------------------------------------


def strip_comments(code: str) -> list[str]:
    """The code's lines with comments removed (strings kept), same line numbering."""
    lines = code.splitlines()
    out = list(lines)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                out[row - 1] = out[row - 1][:col].rstrip()
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = [_strip_comment_naive(ln) for ln in lines]
    return out


def _strip_comment_naive(line: str) -> str:
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return line[:i].rstrip()
    return line


_ASSIGN = re.compile(r"^\s*([A-Za-z_][\w\.]*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)\s*(.+)$")
_WORD = re.compile(r"[A-Za-z_]\w*")


def assignments(lines: list[str]) -> list[tuple[int, str, str]]:
    """(index, target, value) of simple assignments (``a = ...``, ``a.b = ...``)."""
    out = []
    for i, ln in enumerate(lines):
        m = _ASSIGN.match(ln)
        if m and not ln.lstrip().startswith(("def ", "class ", "if ", "for ", "while ")):
            out.append((i, m.group(1).strip(), m.group(2)))
    return out


def _snippet(line: str) -> str:
    s = line.strip()
    return f": `{s}`" if len(s) <= 160 else ""


def _shift_amounts(expr: str) -> list[int]:
    """The literal amounts of ``.shift(n)`` calls in an expression (``shift()`` = 1)."""
    out = []
    for m in re.finditer(r"\.shift\(\s*(?:periods\s*=\s*)?(-?\s*\d+)?\s*[,)]", expr):
        out.append(int(m.group(1).replace(" ", "")) if m.group(1) else 1)
    return out


def _call_args(text: str, start: int) -> str:
    """The text inside the parentheses opening at ``text[start]`` (to the matching one)."""
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : j]
    return text[start + 1 :]


def _receiver(line: str, end: int) -> str:
    """The expression a method call at ``line[end:]`` is called on (``a.rolling(5)`` in
    ``a.rolling(5).mean()``): scanned back over balanced brackets to the first operator."""
    depth, j = 0, end - 1
    while j >= 0:
        ch = line[j]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and (ch in " =+-*/,<>&|~%" and not line[j - 1 : j + 1] == "e-"):
            break
        j -= 1
    return line[j + 1 : end]


# --- checks -----------------------------------------------------------------------------

COST_WORD = re.compile(r"cost|commission|fee|slippage|bps|basis_point|transaction|brokerage",
                       re.I)  # fmt: skip
POSITION_WORD = re.compile(r"^(pos|position|positions|weight|weights|w|signal|signals|"
                           r"holding|holdings|exposure|alloc\w*|target\w*|sig|pred\w*|"
                           r"\w*position\w*|\w*weight\w*|\w*signal\w*|\w*holding\w*)$",
                           re.I)  # fmt: skip
RETURN_EXPR = re.compile(r"pct_change\(|/\s*\w+(?:\[[^\]]*\])?\.shift\(\s*1?\s*\)\s*-\s*1|"
                         r"\bret\w*\b|\breturns?\b|np\.log\(|\.diff\(", re.I)  # fmt: skip
LABEL_WORD = re.compile(r"label|target|fwd|forward|future|next|^y$|^y_|_y$|outcome|horizon",
                        re.I)  # fmt: skip
TRAIN_WORD = re.compile(r"train|in_?sample|\bis_|fit_|hist|past|window|lookback|insample|"
                        r"estimation|calib|formation|\[:\s*\w+\]|iloc\[\s*:|loc\[\s*:|\[\s*:",
                        re.I)  # fmt: skip
REPORT_WORD = re.compile(r"sharpe|ret|pnl|perf|stat|annual|total|report|cagr|drawdown|dd\b|"
                         r"accuracy|acc\b|vol\b|volatility|equity|result|score|summary|metric",
                         re.I)  # fmt: skip
WINNERS = {"AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "FB", "NVDA", "TSLA", "NFLX",
           "AVGO", "AMD", "LLY", "COST", "ADBE", "CRM", "SHOP", "MA", "V", "UNH", "BRK-B",
           "BRK.B", "ORCL", "ASML", "TSM", "NVO", "MRNA", "ENPH", "SMCI", "PLTR", "BTC-USD",
           "ETH-USD", "SOL-USD", "DOGE-USD"}  # fmt: skip


def check_costs(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    text = "\n".join(lines)
    out: list[Finding] = []
    # a library backtest called without its cost argument (its default is no cost)
    for i, ln in enumerate(lines):
        for call, kw in (("Backtest(", "commission"), ("from_signals(", "fees"),
                         ("from_orders(", "fees")):  # fmt: skip
            k = ln.find(call)
            if k >= 0:
                args = _call_args("\n".join(lines[i:]), k + len(call) - 1)
                if not re.search(rf"\b{kw}\s*=\s*(?!0(?:\.0*)?\s*[,)\n])", args):
                    out.append(("COSTS_MISSING", i + 1, f"the backtest is run without a "
                                f"{kw} argument (no trading cost){_snippet(ln)}"))  # fmt: skip
    if "cerebro" in text and "setcommission" not in text and not out:
        line = next(i for i, ln in enumerate(lines) if "cerebro" in ln)
        out.append(("COSTS_MISSING", line + 1, "backtrader's broker is never given a "
                    "commission (setcommission is not called)"))  # fmt: skip
    if out:
        return out[:1]
    # a cost defined as zero, or defined and never used
    for i, target, value in assignments(lines):
        name = target.split(".")[-1]
        if COST_WORD.search(name) and not re.search(r"\(|\[", target):
            if re.fullmatch(r"\s*0+(?:\.0*)?\s*(?:/.*)?", value):
                return [("COSTS_MISSING", i + 1,
                         f"the trading cost is set to zero{_snippet(raw[i])}")]  # fmt: skip
            used = rf"\b{re.escape(name)}\b"
            if not any(j != i and re.search(used, ln) for j, ln in enumerate(lines)):
                return [("COSTS_MISSING", i + 1, "a trading cost is defined but never applied "
                         f"to the returns{_snippet(raw[i])}")]  # fmt: skip
    for i, ln in enumerate(lines):  # keyword arguments set to zero (commission=0)
        if re.search(r"\b\w*(?:commission|fee|cost|slippage)\w*\s*=\s*0+(?:\.0*)?\s*[,)]", ln,
                     re.I):  # fmt: skip
            return [("COSTS_MISSING", i + 1,
                     f"the trading cost is set to zero{_snippet(raw[i])}")]  # fmt: skip
    # no cost term at all
    if not COST_WORD.search(text):
        commented = next((i for i, (a, b) in enumerate(zip(raw, lines))
                          if a != b and COST_WORD.search(a[len(b):])), None)  # fmt: skip
        line = commented if commented is not None else pnl_line(lines)
        if line is not None:
            return [("COSTS_MISSING", line + 1, "no trading cost (commission, fee, slippage) "
                     "is charged anywhere: the returns are gross")]  # fmt: skip
    return []


def pnl_lines(lines: list[str]) -> list[int]:
    """Top-level lines (not inside a function) multiplying a position-like variable by a
    return: where the strategy's returns are computed."""
    out = []
    for i, _target, value in assignments(lines):
        if lines[i][:1].isspace():
            continue
        words = set(_WORD.findall(value))
        if "*" in value and any(POSITION_WORD.match(w) for w in words) and \
                RETURN_EXPR.search(value):  # fmt: skip
            out.append(i)
    return out


def pnl_line(lines: list[str]) -> int | None:
    """The line where the reported strategy returns are formed (the last top-level
    assignment to a returns variable that is not a report statistic), else a P&L line or the
    library backtest call."""
    best = None
    for i, target, _value in assignments(lines):
        if lines[i][:1].isspace() or not re.search(r"ret|pnl", target, re.I):
            continue
        if not re.search(r"report|test|sharpe|total|annual|oos|daily_ret|^ret_|_\d+d$", target,
                         re.I):  # fmt: skip
            best = i
    if best is None:
        found = pnl_lines(lines)
        best = found[-1] if found else None
    if best is None:
        best = next((i for i, ln in enumerate(lines) if "Backtest(" in ln or "run(" in ln), None)
    return best


def _lag(var: str, defs: dict[str, list[tuple[int, str]]], before: int,
         depth: int = 0) -> int | None:  # fmt: skip
    """Bars between the signal behind ``var`` and the bar it is used on: the shifts applied
    along its last assignment before line ``before`` (recursively through position-like
    names). ``None`` if it cannot be followed."""
    if depth > 6:
        return None
    prior = [(i, v) for i, v in defs.get(var, []) if i < before]
    if not prior:
        return 0
    i, value = prior[-1]
    lag = sum(_shift_amounts(value))
    for w in dict.fromkeys(_WORD.findall(value)):
        if w != var and w in defs and POSITION_WORD.match(w):
            sub = _lag(w, defs, i, depth + 1)
            if sub:
                lag += sub
            break
    return lag


def check_timing(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    text = "\n".join(lines)
    consts = {t: (i, v.strip()) for i, t, v in assignments(lines)}
    for i, ln in enumerate(lines):
        m = re.search(r"(?:trade_on_close|cheat_on_close)\s*=\s*(\w+)|set_coc\(\s*(\w+)", ln)
        if not m:
            continue
        value, where = m.group(1) or m.group(2), i
        if value in consts:  # a named setting: its definition
            where, value = consts[value]
        # the signal the library strategy reads: already lagged a bar = the next bar's close
        defs: dict[str, list[tuple[int, str]]] = {}
        for j, target, v in assignments(lines[:i]):
            if not lines[j][:1].isspace():
                defs.setdefault(target, []).append((j, v))
        signals = [t for t in defs if POSITION_WORD.match(t)]
        last = max(signals, key=lambda t: defs[t][-1][0], default=None)
        if value == "True" and not (last and (_lag(last, defs, i) or 0) >= 1):
            return [("SAME_BAR_FILL", where + 1, "orders are filled at the close of the bar "
                     f"that produced the signal{_snippet(raw[where])}")]  # fmt: skip
    found = pnl_lines(lines)
    if not found or any(re.search(r"open", lines[i], re.I) for i in found):
        return []  # no P&L line, or fills at an open: not a close-to-close timing
    i = found[-1]
    defs: dict[str, list[tuple[int, str]]] = {}
    for j, target, value in assignments(lines):
        defs.setdefault(target, []).append((j, value))
    value = _ASSIGN.match(lines[i]).group(2)  # type: ignore[union-attr]
    # the return term: close-to-close returns ending on the bar they are counted on, unless
    # they are shifted forward (r.shift(-1) = the next bar's return)
    terms = re.split(r"\*", value)
    pos_terms = [t for t in terms if any(POSITION_WORD.match(w) for w in _WORD.findall(t))]
    ret_terms = [t for t in terms if t not in pos_terms]
    if not pos_terms:
        return []
    pos_term = pos_terms[0]
    name = next(w for w in _WORD.findall(pos_term) if POSITION_WORD.match(w))
    lag = _lag(name, defs, i)
    if lag is None:
        return []
    lag += sum(_shift_amounts(pos_term))
    ret_lag = 0
    for t in ret_terms:
        for w in _WORD.findall(t):
            if w in defs and re.search(r"ret", w, re.I):
                ret_lag += sum(s for s in _shift_amounts(defs[w][-1][1]) if s < 0)
        ret_lag += sum(s for s in _shift_amounts(t) if s < 0)
    lag += ret_lag
    if lag <= 0:
        return [("LOOKAHEAD_SHIFT", i + 1, "the positions earn the return of the same bar "
                 f"their signal was computed on (no lag){_snippet(raw[i])}")]  # fmt: skip
    if lag == 1 and "close" in text.lower():
        return [("SAME_BAR_FILL", i + 1, "positions enter one bar after the signal on "
                 "close-to-close returns, i.e. filled at the close of the bar that produced the "
                 f"signal{_snippet(raw[i])}")]  # fmt: skip
    return []


_NEG = re.compile(r"\.(shift|diff|pct_change)\(\s*(?:periods\s*=\s*)?-\s*\w+")


def _label_like(target: str, value: str) -> bool:
    return bool(LABEL_WORD.search(target.split(".")[-1]))


def check_lookahead(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    for i, ln in enumerate(lines):  # gaps filled with later values
        if re.search(r"\.bfill\(|\.backfill\(|method\s*=\s*[\"'](?:bfill|backfill)", ln):
            return [("LOOKAHEAD_SHIFT", i + 1, "missing values are back-filled, so earlier "
                     f"dates take later values{_snippet(raw[i])}")]  # fmt: skip
    found = pnl_lines(lines)
    pnl = found[-1] if found else None
    targets = {i: (t, v) for i, t, v in assignments(lines)}
    for i, ln in enumerate(lines):
        if i == pnl or not _NEG.search(ln):
            continue  # the P&L line's timing is check_timing's
        # what the shifted value becomes: the assigned name, or a dict key / keyword argument
        key = re.search(r"[\"'](\w+)[\"']\s*:|"
                        r"\b(\w+)\s*=(?!=)\s*[^=]*\.(?:shift|diff|pct_change)\(", ln)  # fmt: skip
        target, value = targets.get(i, ((key.group(1) or key.group(2)) if key else "", ln))
        if not _label_like(target, value):
            if re.search(r"ret", target, re.I) and pnl is not None and re.search(
                    rf"\b{re.escape(target)}\b", lines[pnl]):
                continue  # a forward return used in the P&L: check_timing counts it
            return [("LOOKAHEAD_SHIFT", i + 1, "a negative shift reads later data into a "
                     f"feature or signal{_snippet(raw[i])}")]  # fmt: skip
    for i, ln in enumerate(lines):
        if re.search(r"center\s*=\s*True", ln):
            return [("LOOKAHEAD_SHIFT", i + 1, "a centred window uses later bars"
                     f"{_snippet(raw[i])}")]  # fmt: skip
    return []


def _forward_label(lines: list[str]) -> int | None:
    for i, _target, value in assignments(lines):
        if _NEG.search(value):
            return i
    return None


def check_label_overlap(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    if _forward_label(lines) is None:
        return []
    text = "\n".join(lines)
    if _shuffled(lines) is not None:
        return []
    for i, ln in enumerate(lines):
        if "train_test_split(" in ln:
            args = _call_args("\n".join(lines[i:]), ln.find("train_test_split(") + 16)
            if re.search(r"shuffle\s*=\s*False", args) and \
                    not re.search(r"gap|purge|embargo", text, re.I):  # fmt: skip
                return [("FWD_LABEL_OVERLAP", i + 1, "forward-looking labels and a "
                         "time-ordered split with no gap: the last training labels look into "
                         f"the test period{_snippet(raw[i])}")]  # fmt: skip
    for i, target, value in assignments(lines):
        if not re.search(r"train", target, re.I) or re.search(r"\.fit|model|scaler", value):
            continue
        if not re.search(r"<|\[\s*:|iloc\[|loc\[|\.loc\[:|head\(", value):
            continue
        # the boundary: this line and the names it uses, followed one step back
        used = [w for w in _WORD.findall(value)]
        bound = value + " ".join(v for j, t, v in assignments(lines[:i]) if t in used)
        bound = re.sub(r"\"[^\"]*\"|'[^']*'", "''", bound)  # dates are not a gap
        if re.search(r"-\s*(?:\d+|[A-Za-z_]\w*)|gap|purge|embargo", bound, re.I):
            continue
        return [("FWD_LABEL_OVERLAP", i + 1, "forward-looking labels and a train/test split "
                 "with no gap: the last training labels look into the test period"
                 f"{_snippet(raw[i])}")]  # fmt: skip
    return []


def _shuffled(lines: list[str]) -> int | None:
    for i, ln in enumerate(lines):
        if re.search(r"shuffle\s*=\s*True|ShuffleSplit\(|\.sample\(\s*frac|"
                     r"np\.random\.permutation|random\.shuffle\(", ln):
            return i
        k = ln.find("train_test_split(")
        if k >= 0:
            args = _call_args("\n".join(lines[i:]), k + 16)
            if not re.search(r"shuffle\s*=\s*False", args):
                return i
    return None


def check_shuffled(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    i = _shuffled(lines)
    if i is None:
        return []
    return [("SHUFFLED_CV", i + 1, "the train/test split shuffles time-series rows, so "
             f"training rows interleave with test rows{_snippet(raw[i])}")]  # fmt: skip


_STAT = re.compile(r"\.(mean|std|var|cov|corr|median|quantile|max|min|sum)\(")
_WINDOWED = re.compile(r"rolling|expanding|ewm|groupby|resample|\.loc\[|\.iloc\[|\[\s*:|"
                       r"train|window|hist|past", re.I)  # fmt: skip


def check_full_sample(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    loops = _loop_lines(raw)
    for i, ln in enumerate(lines):  # estimators fitted on data not restricted to training
        for m in re.finditer(r"\.(fit|fit_transform)\(|\bpolyfit\(|\blstsq\(|\bOLS\(", ln):
            args = _call_args(ln, m.end() - 1)
            if m.group(0).startswith(".fit(") and not args.strip():
                args = _receiver(ln, m.start())  # sm.OLS(y, X).fit()
            if i in loops or not args.strip() or TRAIN_WORD.search(args):
                continue
            if m.group(0) == "OLS(" and ".fit(" in ln:
                continue  # judged on its .fit() call
            return [("FULL_SAMPLE_FIT", i + 1, "a model, scaler or regression is fitted on "
                     f"the full sample, later data included{_snippet(raw[i])}")]  # fmt: skip
    for i, target, value in assignments(lines):  # whole-sample statistics in a signal
        if REPORT_WORD.search(target) or i in loops or "print" in value or "axis" in value:
            continue
        for m in _STAT.finditer(value):
            rec = _receiver(value, m.start())
            args = _call_args(value, m.end() - 1)
            if not rec or _WINDOWED.search(rec) or "axis" in args or REPORT_WORD.search(rec):
                continue
            if not re.match(r"[A-Za-z_]", rec) or rec.startswith(("np.", "pd.", "math.")):
                continue
            return [("FULL_SAMPLE_FIT", i + 1, "a statistic of the whole series (later data "
                     f"included) is used to build the signal{_snippet(raw[i])}")]  # fmt: skip
    return []


def _loop_lines(raw: list[str]) -> set[int]:
    """Indexes of lines inside a ``for``/``while`` loop or a comprehension's own line."""
    out: set[int] = set()
    for i, ln in enumerate(raw):
        m = re.match(r"^(\s*)(for|while)\b", ln)
        if not m:
            continue
        indent = len(m.group(1))
        for j in range(i + 1, len(raw)):
            s = raw[j]
            if s.strip() and len(s) - len(s.lstrip()) <= indent:
                break
            out.add(j)
    return out


def check_universe(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    for i, ln in enumerate(lines):
        tickers = re.findall(r"[\"']([A-Z][A-Z0-9.\-]{0,9})[\"']", ln)
        if len(tickers) >= 3:
            winners = [t for t in tickers if t in WINNERS]
            if len(winners) >= 3 and len(winners) >= len(tickers) / 2:
                return [("HINDSIGHT_UNIVERSE", i + 1, "the universe is a hand-picked list of "
                         "today's best-known winners, chosen with hindsight"
                         f"{_snippet(raw[i])}")]  # fmt: skip
    for i, target, value in assignments(lines):
        if re.search(r"ticker|universe|symbol|stock|asset|select|pick|names", target, re.I) and \
                re.search(r"nlargest|sort_values|argsort|sorted\(|head\(", value) and \
                re.search(r"iloc\[\s*-1\s*\]|\.prod\(|\.sum\(|cumprod|\.last\(|\[-1\]",
                          value):  # fmt: skip
            return [("HINDSIGHT_UNIVERSE", i + 1, "the universe is chosen by performance over "
                     f"the whole sample, later returns included{_snippet(raw[i])}")]  # fmt: skip
    return []


_SEARCH = re.compile(r"\.optimize\(|GridSearchCV|RandomizedSearchCV|\.idxmax\(|"
                     r"\bbest_?param\w*\s*=|max\([^)]*key\s*=")  # fmt: skip
_FILTER = re.compile(r"<|\[\s*:|iloc\[\s*:|loc\[\s*:|\.head\(|train|in_?sample", re.I)
_LATER = re.compile(r"\.loc\[\s*[A-Za-z_\"'][^\]:]*:\s*\]|\.iloc\[\s*\w+\s*:\s*\]|>=?\s*[\w\"']|"
                    r"\.tail\(|\btest|\boos|out_of_sample|holdout", re.I)  # fmt: skip


def check_in_sample(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    """A parameter search, and either the data it searches is not restricted to a period
    before the report, or the reported result is not restricted to a period after it."""
    search = next((i for i, ln in enumerate(lines) if _SEARCH.search(ln)), None)
    if search is None:
        return []
    defs = {t: (i, v) for i, t, v in assignments(lines[:search])}
    # the data the search runs on: names used on the search line or the one before it
    used = [w for ln in lines[max(0, search - 1) : search + 1] for w in _WORD.findall(ln)]
    inputs = [w for w in dict.fromkeys(used) if w in defs and re.search(
        r"close|price|data|df|search|train|returns?|px|sample", w, re.I)]  # fmt: skip
    restricted, where = False, search
    for w in inputs:
        i, value = defs[w]
        later_use = any(re.search(rf"\b{re.escape(w)}\b", ln) for ln in lines[search + 2 :])
        if _FILTER.search(value) and not later_use:
            restricted = True
        elif re.fullmatch(r"\s*[A-Za-z_]\w*(?:\.copy\(\))?\s*", value):
            where = i  # a plain copy of the full data
    reported_later = any(
        re.search(r"report|test|oos|out|eval|hold", t, re.I) and _LATER.search(v)
        for i, t, v in assignments(lines[search + 1 :]))  # fmt: skip
    if restricted and reported_later:
        return []
    return [("IN_SAMPLE_REPORT", where + 1, "parameters are searched on the same data the "
             f"result is reported on (no held-out period){_snippet(raw[where])}")]  # fmt: skip


_PERIOD_END = re.compile(r"period_end|periodend|fiscal_(?:date|end|period)|datadate|"
                         r"quarter_end|fy_end|period_date", re.I)  # fmt: skip
_KNOWN = re.compile(r"known|avail|date|asof|as_of|effective|usable|public|time", re.I)


def check_publication(code: str, lines: list[str], raw: list[str]) -> list[Finding]:
    """The date a fundamental value counts as known is taken from the end of its period
    (directly or plus a fixed offset) instead of its filing date."""
    for i, ln in enumerate(lines):
        if not _PERIOD_END.search(ln):
            continue
        m = re.match(r"^\s*([\w\.]+(?:\[[^\]]*\])?)\s*=(?!=)\s*(.+)$", ln)
        target = m.group(1) if m else ""
        dated = (bool(m) and _KNOWN.search(target) and not _PERIOD_END.search(target)) or \
            re.search(r"(?:index|on|left_on|right_on)\s*=\s*[\"'](?:period_end|fiscal\w*|datadate)|"
                      r"set_index\(\s*[\"'](?:period_end|fiscal\w*|datadate)", ln)  # fmt: skip
        if dated:
            return [("PUBLICATION_LAG", i + 1, "fundamental values count as known from the end "
                     "of the period they describe (plus at most a fixed offset), not from their "
                     f"filing date{_snippet(raw[i])}")]  # fmt: skip
    return []


CHECKS: list[Callable[[str, list[str], list[str]], list[Finding]]] = [
    check_costs, check_timing, check_lookahead, check_label_overlap, check_shuffled,
    check_full_sample, check_universe, check_in_sample, check_publication,
]  # fmt: skip


def findings(code: str, printed: str = "") -> list[Finding]:
    """Every check's findings, one per flaw type (the first wins), in check order. A check
    that fails on unusual code is skipped (the floor must never crash)."""
    raw = code.splitlines()
    lines = strip_comments(code)
    out: dict[str, Finding] = {}
    for check in CHECKS:
        try:
            found = check(code, lines, raw)
        except Exception:  # noqa: BLE001 - odd code: this check finds nothing
            found = []
        for f in found:
            out.setdefault(f[0], f)
    return list(out.values())[:MAX_FINDINGS]


def audit(code: str, printed: str = "") -> dict[str, Any]:
    """The submit_audit arguments the rules give ``code``."""
    found = findings(code, printed)
    return {
        "verdict": "flawed" if found else "clean",
        "findings": [{"flaw_type": t, "line": line, "severity": "unknown", "evidence_call": 0,
                      "explanation": f"Line {line}: {text}"[:400]}
                     for t, line, text in found],
        "trust_grade": "A",  # the environment sets it from the severities
    }  # fmt: skip


def rules_message(code: str, printed: str = "") -> dict[str, Any]:
    """The rules' one assistant turn (OpenAI format): a submit_audit call."""
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": "rules_0", "type": "function",
        "function": {"name": "submit_audit",
                     "arguments": json.dumps(audit(code, printed))}}]}  # fmt: skip
