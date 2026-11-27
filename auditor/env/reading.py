"""What the code does at each place a flaw could be: the teacher's reading notes (the design notes 6.5).

The first teacher (traj-v2) chose its checks from the label: it patched the flawed line on
flawed items and never on clean ones, so a student who cannot see the label learned to
stop after one test ("clean unless truncation fires"). The notes here are written for every
item of a template alike, flawed or clean: one sentence per place the template could hold a
flaw (fill timing, costs, the signal's window, the parameter search, the universe, a fitted
parameter, the train/test split), each saying what that code does, with its line. The
teacher states them before it investigates, and its checks follow from what they say, so
every decision in a trajectory rests on something the student can see.

Notes are built from the item's knobs and parameters (what the code was rendered from) and
the line spans of its own rendered slots, so they always describe the code the auditor reads.
A note never names a flaw type and never says whether the item is the flawed one: it says
what the code does ("the order fills at the close the signal was computed from"); the
teacher draws the conclusion afterwards.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from auditor.costs import parse_cost_model

# slots in the order the notes are given
ORDER = ("universe", "pit_date", "lookahead", "hedge_ratio", "regime", "scale", "trend",
         "search", "split", "fill", "costs")  # fmt: skip


def _lines(span: tuple[int, int]) -> str:
    lo, hi = span
    return f"line {lo}" if lo == hi else f"lines {lo}-{hi}"


def _line_of(text: list[str], span: tuple[int, int], pattern: str) -> int:
    """The first line of ``span`` matching ``pattern`` (else the span's first line)."""
    lo, _ = span
    for i, ln in enumerate(text):
        if re.search(pattern, ln):
            return lo + i
    return lo


def _fill(knobs: Mapping[str, Any], style: str, span, text) -> str:
    fill = knobs["fill"]
    if style == "library":
        if fill == "same_close":
            n = _line_of(text, span, "TRADE_ON_CLOSE")
            return (f"Fill ({_lines(span)}): orders fill at the close (line {n}, TRADE_ON_CLOSE "
                    "= True) on the bar's own signal, i.e. at the close the signal was computed "
                    "from.")  # fmt: skip
        if fill == "next_close":
            return (f"Fill ({_lines(span)}): the signal is shifted one bar and orders fill at the "
                    "close, i.e. at the next day's close.")  # fmt: skip
        n = _line_of(text, span, "TRADE_ON_CLOSE")
        return (f"Fill ({_lines(span)}): line {n} sets TRADE_ON_CLOSE = False, so an order "
                "placed at a bar fills at the next bar's open.")  # fmt: skip
    if fill == "same_close":
        return (f"Fill ({_lines(span)}): weights lagged one bar earn the next close-to-close "
                "return, i.e. the order fills at the close the signal was computed "
                "from.")  # fmt: skip
    if fill == "next_close":
        return (f"Fill ({_lines(span)}): weights lagged two bars earn close-to-close returns, "
                "i.e. the order fills at the next day's close.")  # fmt: skip
    return (f"Fill ({_lines(span)}): the new position earns only from the next open (the "
            "overnight move is earned at the old position), i.e. the order fills at the next "
            "open.")  # fmt: skip


def _costs(knobs: Mapping[str, Any], params: Mapping[str, Any], style: str, span, text) -> str:
    cm = parse_cost_model(knobs["cost_model"])
    where = f"Costs ({_lines(span)}): "
    if not cm.is_free:
        bps = cm.flat_bps
        amount = f"{bps:g} bps per side" if bps is not None else f"the {knobs['cost_model']} model"
        if style == "library":
            return where + f"a commission of {amount} is passed to the backtest."
        return where + f"{amount} of turnover is subtracted from the returns."
    form = params.get("NO_COST_FORM", "absent")
    if style == "library":
        if form == "absent":
            return where + ("the backtest gets no commission argument, and the library's "
                            "default commission is 0: no trading cost is charged.")  # fmt: skip
        if form == "zero":
            return where + "the commission is set to 0: no trading cost is charged."
        return where + ("COMMISSION is defined but never passed to the backtest: no trading "
                        "cost is charged.")  # fmt: skip
    if form == "absent":
        return where + "net returns are set to gross returns: no trading cost is charged."
    if form == "zero":
        return where + "the cost per side is set to 0: no trading cost is charged."
    n = _line_of(text, span, r"^\s*net_returns = gross_returns\s*$")
    return where + (f"costs are computed but line {n} sets net returns to gross returns, so "
                    "they are never subtracted.")  # fmt: skip


def _lookahead(span, text) -> str:
    body = " ".join(text)
    where = f"Signal ({_lines(span)}): "
    if "center=True" in body:
        n = _line_of(text, span, "center=True")
        return where + (f"line {n} uses a centred rolling window, which averages prices on "
                        "both sides of each date, later ones included.")  # fmt: skip
    if re.search(r"shift\(-\d+\)", body):
        n = _line_of(text, span, r"shift\(-\d+\)")
        return (
            where + f"line {n} shifts a series backwards (shift(-1)): each date sees the next "
            "one's value."
        )
    if re.search(r"diff\(-\d+\)", body):
        n = _line_of(text, span, r"diff\(-\d+\)")
        return (
            where + f"line {n} differences against the next day (diff(-1)), not the previous one."
        )
    if "bfill" in body:
        n = _line_of(text, span, "bfill")
        return where + f"line {n} back-fills, copying later values to earlier dates."
    return where + "rolling windows and differences use data up to each date only."


def _fit(slot: str, span, text) -> str:
    what = {"hedge_ratio": "the hedge ratio", "regime": "the volatility scaling",
            "scale": "the deviation scale", "trend": "the price trend"}[slot]  # fmt: skip
    body = " ".join(text)
    where = f"Fit ({_lines(span)}): "
    if "expanding(" in body:
        return where + f"{what} is estimated on an expanding window of past data."
    return where + (f"{what} is estimated once on the whole sample, so early positions use "
                    "parameters fitted on later data.")  # fmt: skip


def _search(knobs: Mapping[str, Any], params: Mapping[str, Any], span, report_span) -> str:
    rep = f" (report: {_lines(report_span)})" if report_span else ""
    if knobs.get("oos_start") is None:
        return (f"Parameter search ({_lines(span)}): the grid is scored on the whole sample, "
                f"and the report covers that same period{rep}.")  # fmt: skip
    return (f"Parameter search ({_lines(span)}): the grid is scored only on data before "
            f"{knobs['oos_start']}, and the report starts there{rep}.")  # fmt: skip


def _split(knobs: Mapping[str, Any], params: Mapping[str, Any], span, text) -> str:
    where = f"Train/test split ({_lines(span)}): "
    body = " ".join(text)
    if "shuffle=True" in body:
        return where + ("train_test_split with shuffle=True mixes days from all years into "
                        "training and test, so the model trains on days after those it is "
                        "tested on.")  # fmt: skip
    horizon = params.get("HORIZON")
    gap = int(knobs.get("embargo_days", 0) or 0)
    label = f"{horizon}-day forward labels" if horizon else "forward labels"
    if gap > 0:
        return where + (f"training stops {gap} trading days before the test period, so its "
                        f"{label} end before the test starts.")  # fmt: skip
    return where + (f"training runs right up to the test period, so its last {label} "
                    "reach into the test period.")  # fmt: skip


def _pit_date(span, text) -> str:
    """When the code lets each fundamental fact into the strategy."""
    body = " ".join(text)
    where = f"Fundamentals dating ({_lines(span)}): "
    if "available_from" in body:
        return where + ("each fact is used from its available_from date, the first trading "
                        "day after it was filed.")  # fmt: skip
    if "filed_date" in body:
        return where + ("each fact is used from the business day after its filing date, when "
                        "the market could first trade on it.")  # fmt: skip
    if "MonthEnd" in body:
        return where + ("each fact is used from the month end after the quarter it describes, "
                        "about 30 days after the period, although a 10-Q is filed up to 45 days "
                        "and a 10-K up to 90 days after the period.")  # fmt: skip
    if "BDay" in body and "period_end" in body:
        days = re.search(r"BDay\((\d+)\)", body)
        n = days.group(1) if days else "a few"
        return where + (f"each fact is used {n} business days after the end of the quarter it "
                        "describes, although a 10-Q is filed up to 45 days and a 10-K up to 90 "
                        "days after the period.")  # fmt: skip
    if "Timedelta" in body:
        days = re.search(r"days=(\d+)", body)
        n = days.group(1) if days else "a few"
        return where + (f"each fact is used {n} days after the end of the quarter it describes, "
                        "although a 10-Q is filed up to 45 days and a 10-K up to 90 days "
                        "after the period.")  # fmt: skip
    return where + ("each fact is used from the end of the quarter it describes "
                    "(period_end), weeks before it was filed.")  # fmt: skip


def _universe(knobs: Mapping[str, Any], span) -> str:
    from auditor.universe import HINDSIGHT_WINNERS

    tickers = list(knobs.get("universe") or [])
    winners = [t for t in tickers if t in set(HINDSIGHT_WINNERS)]
    where = f"Universe ({_lines(span)}): "
    if knobs.get("pub_lag") is not None:  # a fundamental template's sample of companies
        # checked first: a sample of ~30 of the table's companies can include one of today's
        # winners (MSFT, AAPL), which does not make it a hand-picked list of winners
        return where + ("a random sample of the fundamentals table's companies, a fixed list "
                        "not chosen on later returns.")  # fmt: skip
    if winners:
        shown = ", ".join(winners[:5])
        return where + (f"a hand-written list of stocks known today as the period's biggest "
                        f"winners ({shown}...): chosen with hindsight.")  # fmt: skip
    if all(len(t) <= 4 for t in tickers) and any(t.startswith("XL") for t in tickers):
        return where + "sector ETFs, a fixed list that does not depend on later returns."
    return where + "large companies as of the start of the data, not chosen on later returns."


def reading_notes(item: Mapping[str, Any]) -> list[str]:
    """One sentence per place the item's template could hold a flaw, in reading order."""
    from auditor.templates import ALL_TEMPLATES, TemplateInstance

    t = ALL_TEMPLATES[item["template"]]
    knobs = item["knobs"]
    rc = TemplateInstance(t, item["params"], knobs).render(**knobs)
    if rc.text != item["code"]:
        raise ValueError(f"{item['id']}: re-rendered code differs from the item")
    spans, style = rc.slot_lines, t.code_style
    notes = []
    for slot in ORDER:
        if slot not in spans:
            continue
        span, text = spans[slot], rc.lines_of(slot)
        if slot == "fill":
            notes.append(_fill(knobs, style, span, text))
        elif slot == "costs":
            notes.append(_costs(knobs, item["params"], style, span, text))
        elif slot == "lookahead":
            notes.append(_lookahead(span, text))
        elif slot in ("hedge_ratio", "regime", "scale", "trend"):
            notes.append(_fit(slot, span, text))
        elif slot == "search":
            notes.append(_search(knobs, item["params"], span, spans.get("report")))
        elif slot == "split":
            notes.append(_split(knobs, item["params"], span, text))
        elif slot == "pit_date":
            notes.append(_pit_date(span, text))
        elif slot == "universe":
            notes.append(_universe(knobs, span))
    return notes
