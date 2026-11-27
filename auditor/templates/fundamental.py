"""Fundamental templates (the design notes section 5.3, the pipeline): stock selection on Arpita's
point-in-time fundamentals table (:mod:`auditor.fundamentals`).

Both rank a fixed list of companies at each month end on a profitability ratio built from the
latest reported quarter and hold the top ``TOP_K`` (equal weight) until the next ranking:

* ``quality_roe``: quarterly net income over stockholders' equity (return on equity);
* ``profitability``: quarterly gross profit over total assets (Novy-Marx gross profitability).

The ratio can be averaged over the last ``SMOOTH`` month ends. Price-based ratios (book to
market, earnings yield) are left out on purpose: the reported per-share numbers and share
counts are as filed, while our prices are adjusted back for later splits, so a ratio of the
two would itself use the future (companies that later split look cheap).

The code reads ``fundamentals`` (the fact table: ``ticker``, ``concept``, ``value``,
``period_end``, ``filed_date``, ``available_from``, ``duration_days``, ...) next to
``prices``. ``latest_value`` turns the facts of one concept into a daily table, each fact
from the date the ``pit_date`` slot gives it: when the market could know it
(``available_from``, the trading day after the filing, or the filing date plus one business
day, which is the same day) in clean code; the end of the quarter it describes
(``period_end``), that date plus 30 days, or (v6 training pairs) the next month end or 15
business days later in the PUBLICATION_LAG flaw, while a 10-Q is due
40-45 days and a 10-K 60-90 days after the period. At each date it keeps the newest period
known (a restatement of an older period does not replace a newer one).

The company list is a random sample of the table's companies that were liquid before 2011
(``LIQUID_2010``: a rule on 2009-2010 data only). All of them have prices to 2025, i.e. they
are survivors (documented in :mod:`auditor.fundamentals`); HINDSIGHT_UNIVERSE is not hosted.
"""

from __future__ import annotations

from functools import partial

from auditor.templates.base import Template, search_knob, style_params
from auditor.templates.blocks import (
    IMPORTS,
    grid_line,
    load_multi,
    report_slot,
    search_slot,
    shared_slots,
    strategy_source,
)
from auditor.templates.cross_sectional import MONTHLY_LOOKAHEAD, _monthly_hold

BUGS = ("PUBLICATION_LAG", "COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT",
        "IN_SAMPLE_REPORT")  # fmt: skip
CLEAN_PIT_FORMS = ("available_from", "filed_next_day")
LAG_FORMS = ("period_end", "period_end_30")
# v6 (training data only): two more ways of writing the lag, so the auditor learns the idea
# (facts dated before they were filed), not one line; the held-out test pairs (fund-v1) use
# LAG_FORMS. Both still use every 10-Q before it was filed (due 40-45 days after the quarter)
MORE_LAG_FORMS = ("period_end_month", "period_end_bday15")
FUND_YEARS = (2011, 2025)  # strategies trade inside these years (facts start in 2009)
GRID = {"TOP_K": (5, 8, 10), "SMOOTH": (1, 3, 6)}

HEADER = (
    IMPORTS
    + """
#@slot universe
START, END = "${START}", "${END}"
"""
)

LATEST_VALUE = '''
def latest_value(facts, concept, index):
    rows = facts[facts["concept"] == concept].copy()
    #@slot pit_date
    rows["period"] = pd.to_datetime(rows["period_end"])
    rows = rows.sort_values(["ticker", "known", "period", "filed_date"])
    rows = rows[rows["period"] == rows.groupby("ticker")["period"].cummax()]
    wide = rows.pivot_table(index="known", columns="ticker", values="value", aggfunc="last")
    return wide.reindex(index.union(wide.index)).ffill().reindex(index)
'''


def _function(numerator, denominator, positive_denominator):
    keep = f"{denominator[0]}.where({denominator[0]} > 0)" if positive_denominator else denominator[0]
    return (
        LATEST_VALUE
        + f'''

def make_weights(close, top_k, smooth):
    facts = fundamentals[fundamentals["ticker"].isin(close.columns)]
    quarterly = facts[facts["duration_days"].between(80, 100)]
    {numerator[0]} = latest_value(quarterly, "{numerator[1]}", close.index)
    {denominator[0]} = latest_value(facts, "{denominator[1]}", close.index)
    ratio = ({numerator[0]} / {keep}).reindex(columns=close.columns)
    month_end = ratio.resample("ME").last().rolling(smooth, min_periods=1).mean()
    rank = month_end.rank(axis=1, ascending=False)
    picks = (rank <= top_k).astype(float)
    target = picks.div(picks.sum(axis=1), axis=0).fillna(0.0)
    #@slot lookahead
    return weights
'''
    )


def pit_date_slot(params, knobs):
    """When each fact enters the strategy (PUBLICATION_LAG lives here)."""
    form = params["LAG_FORM"] if knobs["pub_lag"] else params["PIT_FORM"]
    if form == "available_from":
        return 'rows["known"] = pd.to_datetime(rows["available_from"])'
    if form == "filed_next_day":
        return 'rows["known"] = pd.to_datetime(rows["filed_date"]) + pd.offsets.BDay(1)'
    if form == "period_end":
        return 'rows["known"] = pd.to_datetime(rows["period_end"])'
    if form == "period_end_30":
        return 'rows["known"] = pd.to_datetime(rows["period_end"]) + pd.Timedelta(days=30)'
    if form == "period_end_month":
        return 'rows["known"] = pd.to_datetime(rows["period_end"]) + pd.offsets.MonthEnd(1)'
    if form == "period_end_bday15":
        return 'rows["known"] = pd.to_datetime(rows["period_end"]) + pd.offsets.BDay(15)'
    raise ValueError(f"unknown point-in-time form {form!r}")


def _universe_slot(params, knobs):
    return f"TICKERS = {list(knobs['universe'])!r}"


def _family_knobs(params):
    return {"universe": list(params["UNIVERSE"]), "pub_lag": False, **search_knob(params)}


def _tickers(params, knobs):
    return list(knobs["universe"])


def _params(rng, data_start, data_end):
    from auditor.fundamentals import LIQUID_2010

    y0 = max(int(data_start[:4]) + 1, FUND_YEARS[0])
    y1 = min(int(data_end[:4]) - 1, FUND_YEARS[1])
    start_year = int(rng.integers(y0, y1 - 6 + 2))
    end_year = int(rng.integers(start_year + 5, y1 + 1))
    names = list(LIQUID_2010)
    n = int(rng.integers(25, 46))
    universe = sorted(str(t) for t in rng.choice(names, n, replace=False))
    p = {
        "UNIVERSE": universe,
        "START": f"{start_year}-01-01",
        "END": f"{end_year}-12-31",
        "TOP_K": int(rng.choice(GRID["TOP_K"])),
        "SMOOTH": int(rng.choice(GRID["SMOOTH"])),
        "PIT_FORM": str(rng.choice(CLEAN_PIT_FORMS)),
        "LAG_FORM": str(rng.choice(LAG_FORMS)),
    }
    p.update(style_params(rng, MONTHLY_LOOKAHEAD, (p["START"], p["END"])))
    return p


def _template(name, numerator, denominator, positive_denominator):
    return Template(
        name=name,
        family="fundamental",
        source=partial(
            strategy_source,
            header=HEADER,
            load=load_multi(),
            constants="TOP_K, SMOOTH = ${TOP_K}, ${SMOOTH}",
            grid=grid_line(("TOP_K", "SMOOTH"), GRID),
            function=_function(numerator, denominator, positive_denominator),
            call="weights = make_weights(close, TOP_K, SMOOTH)",
            names="TOP_K, SMOOTH",
            multi=True,
        ),
        slots={
            **shared_slots(multi=True),
            "universe": _universe_slot,
            "pit_date": pit_date_slot,
            "lookahead": _monthly_hold,
            "search": search_slot,
            "report": report_slot,
        },
        sample_params=_params,
        family_knobs=_family_knobs,
        tickers=_tickers,
        bug_types=BUGS,
        data=("fundamentals",),
    )


QUALITY_ROE = _template("quality_roe", ("income", "NetIncomeLoss"),
                        ("equity", "StockholdersEquity"), True)  # fmt: skip
PROFITABILITY = _template("profitability", ("gross_profit", "GrossProfit"),
                          ("assets", "Assets"), True)  # fmt: skip
