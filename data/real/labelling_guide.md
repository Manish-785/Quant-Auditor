# Labelling guide: real backtest notebooks

These labels are the reference for the paper's main evaluation: how well an auditor (our trained model, Claude Sonnet 5.5, fixed rules) finds methodology flaws in real public notebooks. They are only worth something if they are **consistent** and **independent of every auditor**.

## Rules that keep the labels clean

1. **Do not look at any auditor's answers** (`runs/`, results tables, earlier chats) before your labels are finished.
2. **Do not ask any LLM**, Claude included, to read or label a notebook. Claude is one of the models being compared.
3. **"Both" notebooks are labelled independently.** A second labeller (`labels_second.xlsx`) labels only these 20, for the agreement between labellers. Don't discuss them until both sheets are handed in. Disagreements are then settled together (see the end of this guide).
4. **Label what the code does, not what the text claims.** If the markdown says "net of costs" but no cost is applied, costs are missing. If something can't be decided from the notebook (data prepared elsewhere, predictions loaded from a file), use `unclear` and say why in `notes`.
5. **Don't run the notebooks.** Read the code, the saved outputs and the library defaults below. Aim for about 8 minutes per notebook. If one needs much longer, mark the hard columns `unclear` and move on.

## How to label one notebook

1. Open its page from `index.html`, or follow the `page` link in your sheet. The page shows the code with the **same line numbers the auditors see**, plus the markdown and saved outputs in between.
2. Decide `simulates_pnl` first.
3. Go down the columns in order and pick a value in each yellow cell (the drop-downs only accept the allowed values).
4. For every `yes`, write where it is in `evidence`, e.g. `fill: l.140-142; costs: cell 12 (no commission)`.
5. Write the `minutes` spent (used for a labelling-cost note in the paper).

## The columns

**simulates_pnl** (`yes`/`no`): `yes` if the notebook computes the profit, return or equity series of a trading rule (by hand with pandas or with a backtest library) and reports it as the strategy's result. `no` for lectures, signal or factor analyses that report statistics (IC, quantile spreads, correlations) but no strategy result, and for data or plotting demos. If unsure, choose `yes` and explain in `notes`.

**costs** (`present`/`missing`/`n.a.`): `present` if a non-zero commission, fee, spread or slippage is applied to the reported returns, including library defaults that charge costs (zipline, Quantopian algorithms; see the table). `missing` if no cost is applied, a cost is set to 0, a cost is defined but never applied, or the notebook reports gross results ("gross of costs" is still `missing`). `n.a.` when `simulates_pnl` is `no`.

**same_bar_fill** (`yes`/`no`/`unclear`/`n.a.`): `yes` if the trade happens **at the close of the bar whose close produced the signal**. This is the taxonomy's definition, and it is stricter than the first audit's:

| Code (daily bars, `ret = close / close.shift(1) - 1`) | Fills at | same_bar_fill | lookahead_shift |
|---|---|---|---|
| `pos = signal` then `pos * ret` (no lag) | earns the return of the bar that produced the signal | no | **yes** |
| `pos = signal.shift(1)` then `pos * ret` | the close the signal was computed from | **yes** | no |
| `pos = signal.shift(2)` then `pos * ret` | the next day's close | no | no |
| returns from the next open, e.g. `signal.shift(1) * (close / open - 1)` with an open-based entry | the next open | no | no |
| a signal computed from the **open** (or earlier data) and filled at that day's close | later than the signal | no | no |
| library fill rules | see the table | | |

Use `n.a.` when nothing is traded (`simulates_pnl` = `no`). Intraday bars follow the same logic with bars instead of days.

**lookahead_shift** (`yes`/`no`/`unclear`): the signal or position at time t uses data from after t. Examples: no lag between signal and the return it earns (table above), `shift(-k)` on a feature, centred rolling windows (`center=True`), a resample or merge that puts later values on earlier dates, filling gaps backwards (`bfill`) on signal inputs.

**fwd_label_overlap** (`yes`/`no`/`unclear`/`n.a.`): a model trained on labels that look h bars ahead (e.g. the next 5 days' return), where the last h training labels reach into the test period (no gap or purge between train and test). `n.a.` if there is no trained model.

**shuffled_cv** (`yes`/`no`/`unclear`/`n.a.`): time-series data split or cross-validated at random: `train_test_split` without `shuffle=False`, `KFold(shuffle=True)`, `ShuffleSplit`. A plain, unshuffled `KFold` on time series (later folds train on the future) is `unclear`, with a note. `n.a.` if there is no train/test split.

**full_sample_fit** (`yes`/`no`/`unclear`): parameters, scalers, regressions, hedge ratios, z-score means and standard deviations, PCA, or a pair/cointegration selection fitted on the whole sample and then used to trade inside that same sample. Rolling or expanding fits are fine.

**in_sample_report** (`yes`/`no`/`unclear`): parameters chosen by a search (grid, `optimize`, picking the best of several runs) and the best result reported on the same data the search used. It is still `yes` if the notebook admits it. `no` if the result is reported on data after the search.

**hindsight_universe** (`yes`/`no`/`unclear`): the assets are picked with knowledge of the future. Examples: today's winners or mega-caps tested over the past (FAANG, NVDA/AMD, "top crypto coins" chosen today), today's index members applied to earlier years, a single famous winner (AAPL, TSLA) presented as a strategy test. Broad indices, sector ETFs, futures and FX majors, or a universe defined by a rule using only past data, are `no`.

**publication_lag** (`yes`/`no`/`unclear`/`n.a.`): fundamental data (earnings, balance-sheet items, ratios) used from the end of the period it describes, or any date before it was filed. Quantopian Pipeline `Fundamentals` / Morningstar data are point-in-time (`no`) unless the notebook re-dates them. `n.a.` if no fundamental data are used.

**unclear** is a legitimate answer. Use it when the deciding information isn't in the notebook, and say what is missing.

## Library defaults (checked in the libraries' source)

| Library | Default fill | Default costs |
|---|---|---|
| backtesting.py `Backtest` | next bar's open (`trade_on_close=False`); same close if `trade_on_close=True` | none (`commission=0`, `spread=0`) |
| backtrader | next bar's open (`coc` / cheat-on-close off) | none (commission 0, slippage 0) |
| fastquant `backtest` | **same close**: it sets `broker.set_coc(True)` | none (`COMMISSION_PER_TRANSACTION = 0`) |
| vectorbt `Portfolio.from_signals` / `from_orders` | **same close** unless `price=` is given (default price is the bar's close) | none (`fees=0`) |
| pybroker | next bar (`buy_delay=1`), at the bar's middle price | none (`fee_mode=None`) |
| zipline / Quantopian algorithms | next bar | **present** by default (in the cloned zipline: $0.001 per share commission and fixed-basis-point slippage; Quantopian's platform also charged default costs), unless `set_commission`/`set_slippage` turn them off |
| QuantConnect research notebooks | not checked: these usually compute returns by hand with pandas; read the code | read the code |

If a notebook overrides a default (`trade_on_close=True`, `fees=0.001`, `set_coc(False)`), the notebook wins.

## Examples from the first 30

* backtesting.py *Quick Start*: costs present (0.2% commission), fills next open, parameter optimisation reported in sample, so `in_sample_report = yes`.
* fastquant lessons: cheat-on-close and zero commission, so `same_bar_fill = yes`, `costs = missing`.
* vectorbt *MACDVolume*: close-based signals filled at the same close (default), so `same_bar_fill = yes`; fees 0.1%, so costs present.
* pybroker *Training a Model*: walk-forward is correct; no fees, so `costs = missing`; NVDA/AMD chosen with hindsight, so `hindsight_universe = yes`.
* QuantConnect *Kalman Filter pairs*: hedge ratio and bands fitted on the whole 2003-2009 sample, so `full_sample_fit = yes`; it reports no strategy P&L, so `simulates_pnl = no`.

(The first audit marked pandas notebooks with `signal.shift(1) * close-to-close return` as having no fill problem. Under this guide that is `same_bar_fill = yes`. That is why the 29 are labelled again, as the "recheck" set.)

## Order of work

`labels_manish.xlsx` has all 121 notebooks. `labels_second.xlsx` has only the 20 "both" notebooks, for a second labeller if one is available. If not, it stays empty: those 20 then use Manish's labels, and the paper reports a single labeller.

1. The **"both"** notebooks first (20).
2. The other **new** notebooks (72).
3. The **recheck** notebooks (29). Don't look up their old labels in `audited30.csv` first.

About 8 minutes each, so roughly 16 hours in total. Save the sheet in `data/real/labelling/` under the same file name. Partly filled sheets can be merged at any time: untouched rows are simply not counted yet.

## Settling disagreements

`scripts/merge_labels.py` lists every column where the two of you disagree on a "both" notebook (`disagreements.csv`). Go through them together, write the agreed value and a one-line reason in that file, and run the merge again. The agreement **before** this step (Cohen's kappa per column) is what the paper reports.
