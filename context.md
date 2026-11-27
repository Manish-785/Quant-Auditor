# Project Context & Plan of Action: Quant Auditor

> This file is the single source of truth for the project. Both team members and their AI coding assistants (Claude Code or others) should read it before starting work. Update it when decisions change.
>
> **Team:** Person A = **Manish** (auditor + strategies, Claude Code). Person B = **Arpita** (training infrastructure + extractor, other LLM assistants). "A" and "B" below refer to these roles.

---

## 1. Project in one paragraph

**Title:** *Grounded Agents for Trustworthy Quantitative Research: Verifiable Filing Extraction and Diagnostic Backtest Auditing* (IE624 course project, 2 people, ~6.5 weeks, ~20 hrs/week each).

**Problem statement.** Quantitative strategies built by individual analysts and AI agents often look profitable only because of hidden errors: wrong or unverifiable input data, and methodological flaws such as look-ahead bias and missing costs. We build a pipeline of small, locally fine-tuned agents that (1) extracts financial data from SEC filings with a verifiable citation and publication date for every number, and (2) audits strategies built on that data by running diagnostic experiments, so that no number reaches the user unless it is either cited to its source or produced by an executed test.

**How.** Small open-weight language models (~4B parameters; Qwen3-4B-Instruct-2507), fine-tuned under limited compute (two free Kaggle GPU accounts for training, a GTX 1650 laptop for development and the demo, no frontier APIs), form one pipeline:

1. A **Filing Extraction agent** turns SEC 10-K/10-Q filings into **point-in-time fundamentals**: every number with its period, the date it became public, and a verbatim source span.
2. Strategies (user-written, generated, or our templates, including **fundamental strategies that trade on that data**) go to a **Backtest Auditor agent** that detects, locates and quantifies methodological flaws (look-ahead, using data before it was published, missing costs, same-bar fills, leakage, selection bias) by **running diagnostic experiments**, not just reading code.
3. A deterministic **Statistical Validator** produces all numbers, and a **Strategy Generation agent** supplies candidate strategies as a stress test.

Models are trained with SFT, then GRPO, using automatically generated labels: injected bugs with matched clean controls (auditor) and XBRL ground truth (extractor). A headline pipeline experiment measures **how extraction errors propagate into backtest results**.

**Contributions** (scoped after a prior-work check on 2026-10-06; section 13):
1. A **trained**, small, locally run backtest auditor (SFT + GRPO) that **chooses and interprets executed diagnostics** across 9 flaw types, evaluated on matched clean controls at scale (thousands of pairs; false-alarm rate as a headline metric). The closest work evaluates prompted API models on 96 items with no training and no code execution.
2. **Materiality, not just detection:** every flaw is measured by how much it inflates results, and severity follows the measured effect. On real prices the same flaw is immaterial on slow strategies and decisive on fast ones (section 5.3).
3. **The pipeline:** auditing strategies for use of financial data before publication (`PUBLICATION_LAG`), and measuring how extraction errors propagate into backtest results and audit verdicts.

Not claimed as new on their own: running diagnostics or truncation tests on backtests (an open-source agent skill already does this for look-ahead), and extraction from 10-Ks scored against XBRL (existing benchmarks do this). Our extractor's additions are citation-verified, dated output from a small fine-tuned model, and its role in the pipeline.

**External test (planned):** if the 96 items of the rigged-backtest benchmark are public, evaluate our trained auditor on them against the paper's prompted models.

**Positioning:** we do not try to find profitable strategies or give investment advice. The goal is making strategy research and filing analysis more reliable, for individual and AI-assisted analysts who lack institutional review.

---

## 2. Why this problem is real (evidence we already have)

We manually audited 30 popular public backtest notebooks (`data/backtest_notebook_audit.csv`; repos include backtesting.py, vectorbt, fastquant, pybroker, zipline, backtrader, ML4T 2nd ed., QuantConnect Research, Quantopian research_public).

| Finding (27 notebooks that simulate P&L) | Count |
|---|---|
| Transaction costs missing | 17 (63%) |
| Same-bar fills (fill at the close of the signal bar) | 6 (22%) |
| Confirmed look-ahead / leakage (P&L notebooks) | 1 |
| **At least one major issue** (costs, same-bar fill, or leakage) | **19 (~70%)** |
| Confirmed leakage across all 30 notebooks | 3 (rows 3, 28, 29) |
| Unclear / unverifiable by reading alone | 4 (rows 7, 19, 21, 24) |

**Key takeaways**
1. **Library defaults spread flaws**: fastquant defaults to cheat-on-close with zero commission; vectorbt fills at the same bar's close by default. Users inherit flaws without writing a bug.
2. **Costs and fill timing dominate** in curated code; classic look-ahead is rarer but most damaging.
3. **Unclear cases need executed diagnostics**: reading code wasn't enough for rows 7, 19, 21. This is the core argument for our design.
4. **Caveats**: these are mostly tutorials (simplifications are sometimes deliberate); this is a best-case sample of well-maintained repos; one annotator so far.
5. **Gap**: none of the 30 notebooks trades on financial-statement data, so the prevalence of `PUBLICATION_LAG` (section 5) is unmeasured. The second sample (S2) should include some fundamental-strategy notebooks.

---

## 3. Goals and non-goals

**Goals**
- Fine-tuned ~4B auditor that detects and localizes flaws with high recall **and a low false-alarm rate on matched clean controls**.
- Multi-step agentic auditor that chooses which diagnostics to run and decides from evidence.
- Fine-tuned ~4B extractor matching XBRL ground truth with lower hallucination than its base model, attaching filing dates so its output is usable point-in-time.
- One pipeline: strategies run on extracted, point-in-time fundamentals, and we measure how extraction errors change backtest results and audit verdicts.
- Auditor detects strategies that use financial data before its publication date.
- Real-world validation on public notebooks and AI-generated strategies.
- A demo understandable by non-finance audiences.

**Non-goals**
- Finding alpha or recommending trades.
- Full US-GAAP taxonomy coverage (limit extractor to the fixed concept list in section 7.1).
- Production deployment.
- Markets other than US-listed stocks and ETFs (no India, crypto, futures or FX), and intraday strategies.

---

## 4. System architecture

```
 SEC filing ──▶ Filing Extractor (LLM) ──▶ facts + source spans (+ filed_date, accession from metadata)
                      │                                  │
                      └─▶ checks: XBRL match, unit/scale, ▼
                          span contains number,     point-in-time fundamentals
                          accounting identities     (usable from the day after filed_date)
                                                         │
 Strategy Generation agent ──▶ strategy code ◀───────────┴── user code / templates
 (LLM, JSON DSL)                    │                        (technical, cross-sectional,
                                    ▼                         stat-arb, ML, fundamental)
                 ┌────────────────────────────┐
                 │  Backtest Auditor (LLM)    │──▶ audit report (JSON → UI); every number
                 │  chooses diagnostics,      │    is computed or cited to a filing
                 │  reads results, decides    │
                 └──────────┬─────────────────┘
                            │ tool calls
                 ┌──────────▼─────────────────┐
                 │  Diagnostic tools (Python) │  shift, fill-lag, cost, purge, time split,
                 │  + Statistical Validator   │  expanding refit, universe, OOS,
                 │  (deterministic, sandboxed)│  publication lag
                 └────────────────────────────┘
```

**Rule:** no number shown to the user is produced by an LLM. Numbers come from the validator or from cited source text.

---

## 5. Bug taxonomy (grounded in our audit)

Sample injected bugs roughly in proportion to how often we observed them. Every flawed item gets a **matched clean control**: same strategy, dates, code style and reporting, differing in exactly one methodology detail.

| ID | Flaw | Example from audit | Diagnostic that exposes it |
|---|---|---|---|
| `COSTS_MISSING` | No commission/slippage, or defined but disabled | Rows 5–8, 12, 14–16, 18–23, 25–27; row 22 commented out; row 19 set to 0 | Break-even cost + turnover (headline), cost sweep, point-in-time spread + fee model (see 5.2) |
| `SAME_BAR_FILL` | Signal from bar t's close filled at bar t's close | Rows 5–8 (cheat-on-close), 10, 12 | Lag fills by one bar; compare |
| `LOOKAHEAD_SHIFT` | Missing/incorrect `shift`, using future data in a signal | (synthetic) | Shift signal by +1; check whether performance collapses |
| `FWD_LABEL_OVERLAP` | Forward-return labels (`shift(-n)`) overlap the train/test boundary | Row 3 | Purge/embargo the boundary; compare |
| `SHUFFLED_CV` | Random shuffled split on overlapping time-series labels | Row 3 | Replace with time-ordered split |
| `FULL_SAMPLE_FIT` | Parameters (hedge ratio, mean/std, scaler) fitted on full sample | Rows 28, 29 | Refit on expanding window only |
| `HINDSIGHT_UNIVERSE` | Tickers or universe chosen with hindsight (today's winners) | Rows 14–17 | Flag fixed hindsight lists; re-run on a broader or point-in-time universe where possible |
| `IN_SAMPLE_REPORT` | Optimized parameters reported on the same data | Rows 1, 4, 8, 24 | Split in/out-of-sample; report OOS only |
| `PUBLICATION_LAG` | Financial-statement data used before it was public (e.g. aligned to the fiscal period end instead of the filing date: Q4 numbers "known" on Dec 31, 10-K filed late February) | (synthetic; not covered by the 30 audited notebooks) | Re-align every value to the trading day after its filing date; compare |
| `RESTATED_DATA` *(optional, decide in week 2)* | Later-restated values used as if they were known at the original filing | (synthetic) | Replace with first-reported values; compare |

Known limitation: data snooping ("tried 500 variants, kept the best") is usually invisible in final code. We flag warning signs only.

### 5.1 Auditor dataset design (decided)

**Templates: 18 = 4 families × 4 templates + 2 fundamental** (20 if the fundamental family reaches 4; 12 + 2 is the acceptable minimum). Built so far: 11 (2 single-asset, 3 cross-sectional, 3 stat-arb, 3 ML; section 5.3). Families exist because each bug only makes sense on some strategy types, and the split by template must leave every bug type represented in the test set.

| Family | Example templates | Bugs that apply |
|---|---|---|
| Single-asset technical | MA crossover, RSI reversion, Bollinger bands, Donchian breakout | `COSTS_MISSING`, `SAME_BAR_FILL`, `LOOKAHEAD_SHIFT`, `IN_SAMPLE_REPORT` |
| Cross-sectional | Momentum ranking, low-volatility, short-term reversal, ETF sector rotation | above + `HINDSIGHT_UNIVERSE` |
| Stat-arb / normalization | Pairs z-score, rolling z-score reversion, volatility targeting, spread trading | above + `FULL_SAMPLE_FIT` |
| ML | Classifier on lagged features with forward labels, regression, random forest, gradient boosting, walk-forward retraining (built 2026-10-07) | `FWD_LABEL_OVERLAP`, `SHUFFLED_CV` (not walk-forward), `FULL_SAMPLE_FIT` (trend fit; see 5.3), `LOOKAHEAD_SHIFT`, plus `COSTS_MISSING` and `SAME_BAR_FILL` (added 2026-10-07: any backtest can omit costs or fill on the signal bar; on ML templates both are often material) |
| Fundamental (added 2026-10-06) | Value (earnings yield or book-to-market), quality (gross profitability = gross profit / assets), +2 if time (accruals, earnings growth) | `COSTS_MISSING`, `SAME_BAR_FILL`, `HINDSIGHT_UNIVERSE`, `PUBLICATION_LAG` (+ `RESTATED_DATA`) |

- Per-template exceptions: short-term reversal does not host `LOOKAHEAD_SHIFT` (leaking the ranking return makes a contrarian strategy worse, and with next-close fills it equals a same-bar fill).
- **Split per family: 2 train / 1 val / 1 test template** (assigned once each family has 4 templates; the step-5 pilot is not split). The fundamental family with 2 templates: 1 train / 1 test, validation from held-out parameter draws of the train template; 2/1/1 once it has 4.
- **Two code styles per template:** plain pandas, and one backtesting library (backtrader or backtesting.py). *Built 2026-10-17 for the single-asset family: backtesting.py versions of MA crossover (train) and RSI reversion (test), section 5.3.* Flaws in the audit often come from library defaults (fastquant cheat-on-close, vectorbt same-bar close fills), so training data must include flaws that come from a default setting, not only hand-written bugs.

**Pairs per bug type** (one pair = flawed item + matched clean control):

| Split | Pairs per bug type | Total items (9 types) |
|---|---|---|
| Train | ~250 (floor 150 for the rarest types) | ~4,500 |
| Val | ~30 | ~540 |
| Test | 50, **balanced across types** | 900 |

A 10th type (`RESTATED_DATA`) would add ~500 / 60 / 100 items.

- Training mix is roughly proportional to observed frequency, but with the floor above so rare types are learnable.
- The test set is balanced because per-type F1 is a headline metric; report a prevalence-weighted score separately.
- Add ~10% items with two bugs at once (e.g., `COSTS_MISSING` + `SAME_BAR_FILL`, the most common real-world combination).

### 5.2 Cost model (decided)

The cost model is part of our own pipeline and must not contain the flaws we audit for. Three rules follow from that: no cost number comes from an LLM or from an unsourced table; costs are computed point-in-time (no future data); and results are reported with their uncertainty, not as one "realistic" point.

The model has four layers, from assumption-free to assumption-heavy.

**Layer 1: break-even cost (headline, no assumptions).** The per-side cost at which the strategy's mean net return falls to zero, reported together with annual turnover: "this strategy survives only if your all-in cost is below X bps per side." Computed from gross returns and traded value; cross-checked with a sweep over **0 / 2 / 5 / 10 / 20 / 50 bps per side**. This is the main number in the audit report and the UI.

**Layer 2: point-in-time spread estimate per asset per day** (revised 2026-10-06).
- **Why revised:** daily-bar estimators overstate liquid-asset spreads by tens of bps. On our data SPY reads ~17–39 bps (EDGE), ~23 (Corwin–Schultz), ~36 (Abdi–Ranaldo) against a true spread under 1 bp. Simulation shows our code is right (daily EDGE recovers 10/50/100 bps) but cannot resolve spreads below ~5 bps; the EDGE authors report all estimators are upward biased on daily data for tiny spreads, and Chen & Velikov report low-frequency proxies biased up 25–50 bps after decimalization. Corwin–Schultz reads ~40 bps at a true spread of zero. TAQ (WRDS) would be the gold standard but is not available to us.
- **Data:** daily EDGE estimates from 1-minute bars for all 77 universe tickers, 2016–2025 (Alpaca free historical SIP data via `scripts/download_minute_spreads.py`; ~193k ticker-days, regular session only, NYSE early-close days excluded). The EDGE paper recommends intraday data for tiny spreads; our simulation recovers 1/2/5/20 bps as 1.0/2.0/5.1/20.7.
- **What the intraday data shows:** the cross-sectional median effective spread is ~0.4 of one quoted tick in most years (plausible effective/quoted ratio); high-priced stocks trade at several ticks. Two weak spots: 2022 reads low for 78% of tickers (high volatility), and very liquid ETFs sit at EDGE's noise floor (38% of ticker-years have >30% negative days).
- **Spread model v1 (`SPREAD-v1`, `auditor/costs/spread_model.py`):** per ticker-day, point estimate = 1-minute EDGE (trailing 21-day median, floored at 0) where available, else **calibrated VoV** = VoV / 4.712. Range = [min, max] of the two where both exist, else [x/2, 2x]. Everything lagged one bar. The engine charges half the point estimate per side.
- **VoV calibration (`data/costs/spread_model_v1.json`, `scripts/calibrate_spread_model.py`):** VoV with its published constant (8.0, Fong–Holden–Tobek) reads ~6x high on today's liquid assets. Fitted on 2016–2018 ticker-years (VoV median / EDGE median on the same days), scale 4.712; out of time (2019–2025) typically within x1.58, median ratio 1.21 (calibrated VoV drifts high as spreads keep shrinking), 70% within 2x — optimistic, since 112 noise-floor ticker-years with non-positive EDGE are excluded. Dollar volume uses the split-adjusted, dividend-unadjusted price (`adj_factor`, kept by the price loader). *2026-10-10:* the calibration script now drops NYSE early-close days, as the spread model does when it reads the files; re-running it gives a scale of 4.724 instead of 4.712 (0.3%). The stored calibration is kept, so labels do not change.
- **Documented assumption:** the 2016–2018 constant is applied to earlier years. It is a fixed measurement constant, not day-by-day information, but it is later data used for earlier dates. Pre-2016 costs cannot be verified without TAQ; costs in crises (2008) are probably underestimated.
- A "one quoted tick" component was considered and dropped: it needs unadjusted prices, and split-adjusted prices make pre-split ticks wrong (AAPL, NVDA, TSLA, AMZN, GOOGL, AVGO split in 2020–24).
- **Sensitivity (`scripts/cost_sensitivity.py`, `report/tables/cost_sensitivity.md`):** COSTS_MISSING severity recomputed with the spread estimate x0.5 and x2 (Layer 3 fees added unscaled, since they come from official schedules) for 80 clean template instances and 10 one-day reversal strategies on real prices, $100,000 account. *Updated 2026-10-07 with fees:* 3% of strategies change label, all one-day reversal (30% of those); 0% for every template. Without fees it was 10% (reversal 60%, random forest 20%, pairs 10%): fees add a fixed floor that moves marginal strategies out of the uncertain band. Slow templates are far from it (break-even 100–200 bps vs ~2 bps all-in). Severity is therefore robust except for genuinely marginal strategies, which the range rule labels "medium" anyway.
- **Negative break-even** (resolved 2026-10-07 for the step-5 labels; 2026-10-10 moved into `cost_severity` itself, so every caller uses it): a strategy that loses money before costs gets "low" for `COSTS_MISSING` (section 5.4). The sensitivity table had labelled those "high" (12 of 90 rows); regenerated 2026-10-10: all 11 templates and 1-day reversal, 120 strategies; 5% change label at x0.5/x2, all in the two reversal strategies (30% each); 'high' at x1 only for pairs (2/10), reversal (3/10) and 1-day reversal (6/10).
- **Backtests keep their full period.** Each date uses the best available source (`EDGE1M` from 2016, else `VOV`), and the cost range is wider where the source is weaker; the `cost_model` string names the sources.
- Daily-bar EDGE and Corwin–Schultz stay in `auditor/costs/spreads.py` for comparison only (and the bias is a finding for the report).
- Trailing windows **then shifted by one bar**, so the cost charged at bar t uses data up to t−1 only. Never use full-sample or centred windows.
- Cost per side = half the estimated spread. Handle negative, missing or zero-volume estimates explicitly (floor at zero and log them; never silently drop).
- Scope: daily-bar strategies only. OHLC-based estimates say little about intraday execution; intraday strategies get break-even only.

**Layer 3: fixed fees from dated official schedules (US stocks and ETFs).** Rules, not estimates: broker commission (a configurable setting taken from one named broker's published schedule, with its source link), plus the SEC Section 31 fee and FINRA Trading Activity Fee, which apply to sells only. Both regulatory rates change over time, so they are stored in a versioned table (`data/fees/`) with effective dates and source links and applied by trade date (no applying today's rates to past trades).
- **Implemented (2026-10-07): `fees-v2026.10`** (`data/fees/fees-v2026.10.json`, `auditor/costs/fees.py`). Every rate row has its effective date, an official source link (sec.gov, finra.org, interactivebrokers.com) and a verbatim quote.
  - **SEC Section 31:** 27 rates, 2004-04-01 to 2026-04-04 ($ per million of sale proceeds; e.g. $5.10 from 2021-02-25, **$0.00 from 2025-05-14**, $20.60 from 2026-04-04).
  - **FINRA TAF:** 9 rates, per share sold with a per-trade cap (e.g. $0.000075/$3.75 from 2004-11-01, $0.000195/$9.79 from 2026-01-01, **$0 from 2026-10-01 to 2026-12-31**, SR-FINRA-2026-021); no fee when the price is below the per-share rate.
  - **Commission:** IBKR Pro Fixed, `min(max($0.005 × shares, $1), 1% × trade value)` on every order. Only the current schedule could be confirmed from an official page, so it is applied to all dates from 2005 (documented assumption; treat pre-2020 commissions as approximate).
  - **Not modelled:** CAT fee (~$0.000003/share, recent years), exchange/ECN fees IBKR adds when the 1% maximum binds (orders under ~$100), per-trade rounding, whole-share orders, borrow costs.
- **Share counts use the price actually traded.** Per-share fees need unadjusted prices, so the price loader keeps `adj_factor` (Adj Close / Close) and `split_factor` (product of later split ratios, from Yahoo's full split history up to the download date, because Yahoo's prices are adjusted for splits after the download window too). Traded price = adjusted price × `split_factor` / `adj_factor`.
- **Fees are charged in dollars per trade** through the engine's `fee_fn` (`fee_fn_for(cost_model, prices)`), not as bps per side; `fee_bps(result, prices)` reports them per side for the severity range. Because of the $1 minimum, fees depend on account size: templates use **$100,000** by default (an individual analyst).
- **What it shows:** on a $100,000 account fees are ~0.7–4 bps per side, larger than the spread (~0.2–1 bp) for every template; pairs and vol_target pay most (3–4 bps) because of many small orders hitting the $1 minimum.
- **Verification:** 28 tests (`auditor/tests/test_fees.py`): hand-computed IBKR, SEC and TAF cases by date, the 2025 SEC zero rate and 2026 TAF holiday, split-adjusted vs traded share counts, fee bps, engine integration; bad input (missing date, non-finite value, trade before a schedule starts, negative rates) raises instead of computing. An independent review re-checked 10 table rows against their sources (all confirmed) and found no arithmetic or engine-wiring errors.

**Layer 4: market impact, reported only as a capacity statement.** Square-root law (cost ∝ daily volatility × √(order size / ADV); Almgren et al. 2005; Frazzini, Israel & Moskowitz 2018). Off by default, because our users are individual analysts whose orders are small. Reported at stated portfolio sizes ($100K, $1M, $10M) as "the strategy stops working above roughly X." Short positions are flagged as needing borrow costs; we do not invent a borrow rate.
- **Implemented 2026-10-09 (`auditor/costs/impact.py`):** impact per dollar traded = `Y × σ × √(Q/ADV)`, with σ and ADV (traded price × volume) over the 20 days before the trade (lagged one bar, zero-volume bars left out, 80% valid days needed). **Y = 1, reported with a band Y = 0.5–2**: the literature says only that Y is "of order unity" (Bucci et al. 2019; Bouchaud et al. 2018), and no estimate for our assets exists. Each day's trade per asset is one order; at account size A all orders scale by A/C0, so the drag grows with √A and the **break-even size** (mean net return after spread, fees and impact = 0) has a closed form `C0 × (mean r / mean drag)²`. Input: the realistic-cost run (spread model v1 + fees) at $100,000; fees are held at that account's level (slightly conservative at larger sizes). Reported per size: impact bps per side, annual drag, Sharpe after impact, median/max participation, share of trades above 10% of ADV (outside the law's tested range, ~0.1–10%). Trades without volume history are counted, not guessed. Known optimism: the whole day's volume is assumed available, while our fills are at the open/close auction. On real prices (one instance each): slow templates break even at ~$0.3–3.5B, one-day reversal at ~$60K; impact at $10M is 5–22 bps per side.

**Severity rule for cost findings** (fills `severity` in section 6). Compute a plausible cost range per strategy, `[low, high]`, traded-value weighted across the strategy's assets, plus Layer 3 fees. *Revised 2026-10-07:* the range is spread model v1's range (above), plus fees, no longer the min/max of two daily-bar estimators. Then:
- **high** if break-even < `low`
- **medium** if `low` ≤ break-even ≤ `high`
- **low** if break-even > `high`

**Verification (must pass before the cost model is used for training or reported numbers):**
- **Known-answer test:** simulate prices with a known spread; the estimators must recover it within tolerance (B writes this, per section 10). For `EDGE1M` the simulation is at 1-minute frequency.
- **Truncation test:** costs at date t computed on data truncated at t must equal costs at t computed on the full data. This is our own look-ahead test applied to our own code.
- **Sanity check:** compare estimates against the open spread estimates published in the `bidask` repository and against ranges reported in the literature.

### 5.3 Strategy templates (decided; implemented in week 1, extended 2026-10-07)

- **Two forms from one source.** A template is notebook-style Python with `${PARAM}` placeholders and `#@slot NAME` lines (`auditor/templates/`). Rendering records each slot's line span, so an injected bug has an exact line label. The **twin** executes the rendered code up to `# %% backtest` to get `weights` (the portfolio decided at each close) and runs them through `auditor/engine.py` with the knobs. Signal logic exists once; a diagnostic changes a knob, which re-renders that slot and re-runs.
- **Slot texts contain no comments**: a comment that appears only in clean (or only in flawed) variants would leak the label.
- **Holding convention.** The twin rebalances when the decided weights change, lets positions drift in between, and trades back if any weight drifts more than 0.10 from target (tolerance band; stops a held short from growing without limit). The engine pays costs from cash. The code's pandas cell assumes constant weights (the usual vectorized shortcut); with daily rebalancing the twin matches it exactly for close fills, and up to a known overnight × intraday cross term for `next_open` (tested).
- **Clean templates are verified free of look-ahead** by truncation tests (weights up to t unchanged when prices after t are removed), including month ends and the days right after the ML split; two independent reviews found no leak (37–73 cut dates per template). The same test flags the full-sample-fit and shuffled-split variants.
- **A flaw must have an effect.** A full-sample `StandardScaler` was rejected as the ML `FULL_SAMPLE_FIT` example: it is an affine rescaling, so a re-fitted logistic regression and any tree model predict the same. Replaced by a full-sample price-trend fit.
- **Effect sizes on real prices** (universe-v1, 2006–2024; Sharpe of flawed minus clean, 10 random instances per template):
  - Material: ML full-sample trend fit +0.31 to +0.32 (t ≈ 2–3); missing costs on ML templates +0.17 to +0.25; shuffled split +5.7 pp accuracy for the random forest (−1.4 pp for logistic regression, which cannot exploit the overlap).
  - Small but consistent: missing costs on the six slow templates, +0.01 to +0.07, positive in 10/10 instances (low turnover, 2–10 bps).
  - Noise level: same-bar fill on all eight templates (−0.01 to +0.09, |t| ≤ 2.6); full-sample fit for pairs and vol targeting (~0); `embargo_days=0` (0.00, only the last H training rows overlap one split).
  - A fast strategy behaves very differently: a 1-day sector-ETF reversal has Sharpe 0.79 with next-open fills, 0.63 same-close, 0.06 next-close, and a break-even cost of 1.7 bps (Sharpe −1.54 at 5 bps).
  - Consequences (done in step 5, 2026-10-07): fast templates and a walk-forward ML template were added, and bug injection measures every pair's effect and sets severity from it (section 5.4).
- **Library code style (2026-10-17, `auditor/templates/library.py`):** `ma_crossover_lib` (train) and `rsi_reversion_lib` (test) write the backtest cell with backtesting.py (`Strategy` with `init`/`next`, `Backtest(..., commission=..., trade_on_close=...)`, returns from `stats["_equity_curve"]`); signal logic, look-ahead forms and parameter search are shared with the pandas versions, so the twin and every diagnostic are unchanged. Fill timing: `TRADE_ON_CLOSE = False` (next open, the library default), `True` on the bar's own signal (same-bar fill, the flaw), `True` on `weights.shift(1)` (next close). Missing costs: `commission` not passed (library default 0), passed as 0, or a `COMMISSION` constant never passed. Long-only (buy / close): code and twin then agree within 0.003 Sharpe on real prices (144 runs; a short held without rebalancing drifts in the library, which the twin trades back, ~0.15 Sharpe apart). `backtesting==0.6.6` (+ bokeh) added to the tool requirements. Templates carry `code_style` ("pandas" / "library").
- **Step-5 extensions (2026-10-07):**
  - **New templates:** `reversal` (cross-sectional; ranks on the last 1–5 days' returns every day, long losers or long losers/short winners; 170–650× annual turnover, break-even 2–10 bps), `zscore_reversion` (stat-arb; single asset, deviation from a 5–20 day mean scaled by its expanding std; `FULL_SAMPLE_FIT` = full-sample scale), `ml_walk_forward` (logistic regression retrained every 21/63/126 days on all earlier rows or the last 126/252, purging `embargo_days` rows before each retrain). RSI(2) is covered by `rsi_reversion`.
  - **Signal as a function + optional parameter search** (for `IN_SAMPLE_REPORT`): non-ML signal logic is `make_weights(close, ...)`. 30% of instances pick parameters from a grid by the Sharpe of a quick pandas backtest. Clean code searches only before `SPLIT_DATE` (a 1 January, ≥ 3 years in, ≥ 2 years before the end) and reports only after it; the flaw searches and reports the whole sample. Knob `oos_start`.
  - **Look-ahead forms** (knob `lookahead`): centred rolling windows, back-filled month-end targets, month-end targets shifted back, tomorrow's return as an ML feature, `close.diff(-1)` in RSI. One-bar forms are paired with next-open fills when injected (with a next-close fill the leaked bar is never traded on). Every form changes the reported weights (tested).
  - **Missing-cost forms:** no cost line; `COST_BPS = 0`; costs computed but never subtracted (row 22-style). Clean code comes in two cost styles so no style predicts the label.
  - **Reported period** (`meta["report_start"]`): the test period for ML, the period after the split for searched instances, else the whole backtest. Every metric that judges a strategy uses only it; the code's report cell prints exactly that period.
  - Ties in the reversal ranking are broken by order (exactly k longs/shorts).
- `class_weight="balanced"` in both ML templates: without it the classifiers mostly predict "up" every day (one trade, i.e. buy-and-hold).
- **Universes.** Clean cross-sectional templates trade ETF universes (no survivorship) or `LARGE_CAPS_2005` (a hand-curated list of stocks that were large in 2005, not a size rule: it leaves out e.g. MSFT, then among the largest, and names that later failed or were taken over; all still trade, a survivorship tilt we accept and document, so clean controls understate the `HINDSIGHT_UNIVERSE` effect). Stock lists chosen today carry hindsight (`HINDSIGHT_WINNERS`, `auditor/universe.py`). Stocks appear in clean items too, so "a list of stocks" is not a shortcut for `HINDSIGHT_UNIVERSE`.

### 5.4 Bug injection and severity (implemented 2026-10-07)

- **Recipes** (`auditor/inject/flaws.py`): each flaw is a knob change (`inject`) and its reverse (`fix`, what the matching diagnostic does; `SAME_BAR_FILL` is fixed by filling one bar later, i.e. next close). The matched clean control is exactly `fix(inject(clean))`.
- **One-detail check** (`auditor/inject/pairs.py`): the flawed and control texts must be identical outside the flaw's slots (else an error). The line label is the first line where the flaw's slot differs; tests check that this line is the flaw itself (e.g. `search_close = close`, `center=True`, `weights.shift(1)`), and the "zero" and "unused" missing-cost forms differ on exactly one line.
- **Combined items:** `COSTS_MISSING` + `SAME_BAR_FILL` (5 per template in the pilot); each flaw gets its own finding, measured against the run with only that flaw fixed.
- **Rejected instances:** a pair is dropped (next seed) if the clean control trades fewer than 4 times or reports fewer than 252 days (4 instances in the pilot, all replaced), or (from 2026-10-10) if the flawed run never trades in the reported period (2 gen-v1 pairs: their evidence was all null, a cue for the role).
- **Severity** (`auditor/inject/effects.py`; reported period, net returns; the effect, z and both sides are stored with every finding so labels can be re-derived):
  - Sharpe flaws: Δ = flawed − fixed annualised Sharpe on the same days, Jobson–Korkie test with Memmel's correction. **One-sided:** medium if Δ ≥ 0.1 and z ≥ 2, high if Δ ≥ 0.5 and z ≥ 2, else low. A flaw that makes the result look worse is low: it does not lead anyone to trust a bad strategy. Placebo check (220 clean runs vs a one-bar delay): |z| ≥ 2 in 5.0%, so the test is calibrated.
  - `SHUFFLED_CV`: accuracy difference on the **same** test days (shuffled test days after the split), Newey–West standard error with lag = label horizon; 2 / 5 pp thresholds. (Reported accuracies on different days are stored too but are too noisy per backtest.) The ML report cell now prints accuracy.
  - `IN_SAMPLE_REPORT`: expected selection inflation of the grid search (see the decision below); the reported-vs-honest gap (two-sample test, Lo's i.i.d. variance) is recorded too.
  - `HINDSIGHT_UNIVERSE`: the clean control is a same-size random sample of `LARGE_CAPS_2005`; the effect is winners vs that sample.
  - `COSTS_MISSING`: section 5.2's rule on the cost-free run. **Break-even ≤ 0 → low** (resolves the step-6 open issue for labels): a strategy that loses before costs cannot be made to look profitable by omitting them.
- **Pilot** (`scripts/generate_pairs.py --pairs 20`, real prices, 1,135 pairs = 2,270 items with all diagnostics on both items, ~65 minutes on 2 cores (~6 without evidence); data in `data/auditor/pilot-v0/`, gitignored; table `report/tables/injection_effects.md`). All checks pass: no outside-slot differences, no contradictions, no repeated code, every item re-renders from its stored parameters and knobs, every label's severity is reproduced by its diagnostic on the flawed item, the diagnostics' before/after equal the flawed and control items' reported numbers, no clean control fails the truncation test, and the truncation test catches all 200 look-ahead items. Evidence-only baseline: 88% verdict accuracy (100% for the knob flaws whose diagnostic is a no-op on clean code; 50% for same-bar fill). *Corrected 2026-10-09: the first version (76%) also flagged `oos_test` changes on strategies that searched nothing, i.e. every non-searched backtest with a split.* Severity counts (single-flaw pairs, high / medium / low):

  | Flaw | Pairs | High | Medium | Low | Where it is material |
  |---|---|---|---|---|---|
  | `LOOKAHEAD_SHIFT` | 200 | 114 | 25 | 61 | every template; median Δ Sharpe +0.3 to +2.6 |
  | `IN_SAMPLE_REPORT` | 160 | 2 | 122 | 36 | expected inflation 0.05–0.56 Sharpe (median 0.20) |
  | `HINDSIGHT_UNIVERSE` | 60 | 9 | 0 | 51 | momentum most |
  | `SHUFFLED_CV` | 40 | 9 | 1 | 30 | random forest (median +7.9 pp), logistic +3.4 pp |
  | `COSTS_MISSING` | 220 | 9 | 3 | 208 | reversal; elsewhere break-even ≫ realistic ETF/large-cap costs |
  | `SAME_BAR_FILL` | 220 | 5 | 2 | 213 | some ML instances; daily-bar fills barely matter otherwise |
  | `FULL_SAMPLE_FIT` | 120 | 5 | 0 | 115 | random forest trend fit |
  | `FWD_LABEL_OVERLAP` | 60 | 1 | 0 | 59 | none |

- **Findings for the report:** (1) on daily bars, look-ahead and hindsight universes are the flaws that change conclusions; same-bar fills and missing costs mostly do not, because realistic costs for liquid ETFs and large caps (0.2–1 bp spread + fees) are far below most break-evens; (2) a missing purge (`FWD_LABEL_OVERLAP`) has no measurable effect even with walk-forward retraining: a few leaked rows barely move a model fitted on hundreds or thousands (Sharpe +0.17 on average only with a 126-row window; ~0 with an expanding window); (3) in-sample reporting inflates the reported Sharpe by +0.18 on average (per-template medians +0.03 to +0.24), but a single backtest with 2–4 out-of-sample years cannot separate that from luck (46% of searches pick the same parameters with or without hindsight).
- **`IN_SAMPLE_REPORT` severity (decided 2026-10-07, option B):** the per-backtest reported-vs-honest gap labelled all 160 pilot pairs low (luck dominates 2–4 out-of-sample years). Severity now uses the **expected selection inflation**: the expected maximum of the grid's Sharpe ratios under noise (the "SR0" of the deflated Sharpe ratio, Bailey & López de Prado 2014), from the dispersion of the grid's own scores; low < 0.1, high ≥ 0.5 Sharpe, no z gate (an expectation, not a measurement); low if the reported Sharpe ≤ 0. The gap and its z are still recorded. *Caveat (review 2026-10-10):* SR0 from the spread of the grid's Sharpe ratios treats real differences between settings as noise and neighbouring settings as independent trials, so it likely overstates the inflation (242 of 331 gen-v1 labels are medium on this basis); an effective number of trials from the correlation of the trials' returns would be better. State this in the report.
- **Labels and evidence agree by construction (2026-10-07):** every label except look-ahead is computed *from* the diagnostic that targets the flaw, run on the flawed code (tested: severity reproduced, before/after equal the flawed and control items' reported numbers). Look-ahead labels use the true fix; its evidence (`truncation_test`, `shift_test`) shows *that* future data are used, not how much, so look-ahead severity cannot be recovered from the evidence alone (open: keep, or report look-ahead as always serious).
- **Every item carries all applicable diagnostics** (flawed and control alike), so the model sees the same kinds of evidence for both. Evidence-only baseline (`auditor.inject.checks.evidence_baseline`): a fixed rule using only the evidence — truncation fires, no cost charged, or a fix-a-detail diagnostic changes the result — classifies most items correctly, because knob-based diagnostics are exact no-ops on clean code; the auditor must beat it, and the paper reports it (the "no diagnostics" ablation in section 9 measures the opposite end).

---

### 5.5 Auditor SFT data (implemented 2026-10-09)

Code: `auditor/sft/` (splits, prompt/target format, scoring, baselines), `scripts/build_sft_data.py`, `scripts/check_token_lengths.py`; generation with `scripts/generate_pairs.py --plan sft-v2 --out data/auditor/gen-v2 --reuse data/auditor/gen-v1` (v1: `--plan sft-v1 --out data/auditor/gen-v1 --reuse data/auditor/pilot-v0`).

- **Split by template** (`auditor/sft/splits.py`): test templates `rsi_reversion`, `low_vol`, `vol_target`, `ml_random_forest` (one per family, chosen so every flaw type is in test), and since v2 `rsi_reversion_lib` (the held-out RSI strategy in both code styles); train the other 8. Validation = ~11% of the train templates' pairs by pair-id hash (new parameter draws of seen templates) until each family has 4 templates (then 2/1/1 as planned); val pairs whose code also occurs in train are dropped. Both items of a pair always share a split.
- **Plan `sft-v1`:** per flaw type ~280 pairs from train templates (train + val) and 50 from test templates, spread over the templates that host the flaw (`SHUFFLED_CV` has one train template, so 280 pairs there); `COSTS_MISSING` + `SAME_BAR_FILL` pairs ≈ 10% on top. Flat per type: section 5.1's "proportional to observed frequency, floor 150" can be applied as sampling weights at training time.
- **Dataset `sft-v1`** (from `gen-v1`: 2,924 pairs on real prices, 938 of them reused from the pilot (the 104 random-forest ones were regenerated on 2026-10-10), all checks pass, look-ahead detected by truncation 334/334): **4,364 train / 582 val / 888 test examples**; the test set is balanced (50 single-flaw pairs per type + 44 two-flaw pairs). Files: `train/val/test.jsonl` (shared training-example format, section 6), `system_prompt.txt`, `card.json`, `baselines.json`; `data/auditor/` is gitignored, share as the Kaggle Dataset `qa-auditor-sft-data`.
- **Prompt:** a fixed system prompt (flaw types and their diagnostics, what before/after/z mean, the severity meaning, the output format, the trust-grade rule) + a user message with the code (numbered lines), the backtest result on the reported period, and every applicable diagnostic **in a fixed order** (the generator stores the measuring diagnostic first on flawed items; that order alone gave 100% accuracy in review, now removed and tested). Diagnostic details drop the label-rule fields (`severity`, `rule`, `reason`) and bulky ones; numbers are rounded to 4 significant digits, identically in prompt and target. No label, id, seed or generation setting appears (checked on every example).
- **Target:** contract v3 output. Each finding cites the diagnostic its label was computed from (look-ahead: `truncation_test`, or `shift_test` when the truncation test did not fire; none since the 2026-10-10 rebuild), the labelled line and severity, and a fixed explanation per flaw type built only from numbers in the prompt. **Trust grade rule:** A clean, B only low findings, C one medium, D two or more medium, F any high. Assistant text = the target as one line of JSON (`auditor.sft.target_text`); chat messages via `auditor.sft.messages(example)`.
- **`meta`** (never shown to the model): split, template, family, pair id, role, `bug_type` ("none" on controls), `pair_bug_type`, `n_lines`, `line_spans` (every slot span of each flaw: any changed line counts as correct), prompt version.
- **Scoring** (`auditor/sft/score.py`): valid (schema + contract), verdict accuracy, false-alarm rate on clean controls (a "flawed" verdict *or* any findings), detection rate, per-type precision/recall/F1 and macro F1, localization (line inside the flaw's changed lines), severity accuracy (only the first finding per type counts, so listing a flaw several times earns nothing), grounded (evidence copies before/after from the prompt).
- **Baselines on test** (`baselines.json`): always-clean 50% verdict accuracy; **evidence-only rule 90.1% verdict accuracy, 0 false alarms**, macro F1 0.67 (1.0 for costs, purge, time split, refit, in-sample; 0 for same-bar fill and hindsight, which need the code), no localization.
- **Prompt size:** median 6.5K characters, max 7.9K (system + user + target). Probably ~2–3K tokens, under the 4,096 `max_seq_length`, but not yet measured: the Hugging Face Hub is blocked in the cloud workspace and in Manish's VM; run `scripts/check_token_lengths.py` on Kaggle.
- **Dataset `sft-v2` (2026-10-17, from `gen-v2`; supersedes v1):** 2,921 pairs (762 new: the 524 same-bar-fill pairs with their new controls and 238 library-style pairs; the rest copied from gen-v1, whose cells are cut where a flaw type now has more host templates), all checks pass, look-ahead caught by truncation 340/340, **4,398 train / 550 val / 890 test examples**; evidence-only rule 90.1% on test, 93.1% on val, 0 false alarms. Same-bar fill: the control now keeps the instance's clean fill (next open or next close, 50/50) instead of always the next close, so P(clean | fill) = 0.56 for both clean fills (v1: 0.61 vs 0.50); its severity is still measured by `fill_lag_test` (same close → next close) and the teacher's fix fills one bar later, so the evidence it cites matches the label (91/91 trajectory episodes).
- **Known weaknesses:** (1) the diagnostics nearly decide the verdict (above; open decision in section 16); (2) ~~fill-mode cue~~ fixed in v2 (above); (3) train and test severity mixes differ by template (e.g. `SHUFFLED_CV` high is common only on the random forest, a test template; material `COSTS_MISSING` comes from reversal, a train template); (4) look-ahead severity cannot be read from the evidence; (5) the library code style exists for the single-asset family only (v2; multi-asset strategies are rarely written in backtesting.py); (6) the backtest result in the prompt is the engine twin's number, which can differ from what the code's report cell prints by up to ~0.02 Sharpe (the twin rebalances on change, the pandas cell daily); the multi-turn environment shows the printed output instead; (7) training files are written in pair order (a control right before its flawed item): shuffle in the trainer.
- **Generator reuse (`scripts/generate_pairs.py`):** pair *i* of a cell is the same in every run (seed from template, flaws, index), so cells are cut, extended or copied from another run (`--reuse`) instead of regenerated. A cell is reused only if made with the same pair-shaping code (`code_version`, line endings normalised; the dataset checks and the impact module are excluded since they cannot change a pair) and, when recorded, the same data and libraries (`data_version`: price file, spread cache, numpy/pandas/scikit-learn versions). The pilot's older hash is accepted as equivalent (verified by re-hashing). **Cells without a `data_version` are refused** unless `--accept-unverified` (2026-10-10).
- **Reproducibility check (2026-10-10, `scripts/verify_items.py`):** re-ran all 2,924 gen-v1 pairs with today's code and libraries. All reproduce exactly except the **104 random-forest pairs reused from the pilot**, made with another scikit-learn build (Sharpe off by up to ~0.6; 9 test severity labels flipped), and the 2 pairs now rejected. Those 9 cells were deleted and regenerated, every other cell stamped with today's `data_version`, and `sft-v1` rebuilt: 4,364 / 582 / 888 examples as before; look-ahead now caught by the truncation test in 334/334 items; evidence-only baseline 90.1% on test, 93.0% on val. The review fixes of 2026-10-10 change the code hash; the old hash is declared equivalent because every other pair reproduced.
- **gen-v2 reuse (2026-10-17):** code hash `efd279f9f42b4e2d` declared equivalent to the v1 hashes except for cells with `SAME_BAR_FILL` (`REGENERATE_FROM_OLDER` in `generate_pairs.py`: those are regenerated); the changes are new files (library templates), the same-bar-fill control and a `code_style` field. Checked with `verify_items.py --sample 240` on gen-v2: 0 pairs differ.

## 6. Shared contracts (agree on day 1, do not change silently)

**Auditor output**
```json
{
  "verdict": "flawed | clean",
  "findings": [
    {
      "flaw_type": "SAME_BAR_FILL",
      "line": 42,
      "evidence": {"diagnostic": "fill_lag_test", "metric": "total_return", "before": 1.84, "after": 0.07,
                   "cost_model": "EDGE-21d-lag1 + fees-v2026.10"},
      "severity": "high | medium | low",
      "explanation": "Plain-English sentence for the UI"
    }
  ],
  "trust_grade": "A | B | C | D | F"
}
```

- `evidence.cost_model` (required, contract v2): names the cost model and fee-table version behind `before`/`after`, so every reported number states its assumptions. Use `"none"` when both runs are cost-free. *v3:* re-runs that keep the strategy's own cost line say `"as_written"` (a diagnostic does not know the code's cost model; naming it would leak the label).
- **Contract v3 (2026-10-07, agreed with Arpita):** `LOOKAHEAD_SHIFT` may cite `shift_test` or the new `truncation_test`; evidence may carry `z` (the diagnostic's test statistic, clipped to ±99). Schema `schemas/auditor_v3.json` (v2 kept for history); `auditor.contracts.FLAW_DIAGNOSTICS` lists the allowed diagnostics per flaw.
- For `COSTS_MISSING` findings, `evidence` also carries `break_even_bps`, `cost_range_bps` (`[low, high]`) and `annual_turnover` (section 5.2).

**Extractor output**
```json
{
  "facts": [
    {"concept": "Revenues", "value": 81462, "scale": 1000000, "unit": "USD",
     "period_start": "2025-01-01", "period_end": "2025-12-31", "period_label": "FY2025",
     "source_span": "exact verbatim text from filing"}
  ],
  "filing": {"form": "10-K", "filed_date": "2026-02-14", "accession": "0000320193-26-000010"}
}
```

- `value` is the number **as printed** in the filing, with commas removed and parentheses turned into a minus sign ("(1,234)" → -1234).
- `scale` is the multiplier to plain units, taken from the filing's presentation (e.g., "in millions" → 1000000; per-share values → 1).
- **Match rule:** a fact matches XBRL if |value × scale − XBRL value| ≤ 0.5 × scale (exact at the printed precision).
- `period_start` / `period_end` are authoritative. `period_start` is `null` for balance-sheet (instant) facts. `period_label` is derived from the dates, never copied from companyfacts `fy`/`fp`.
- If a concept is not in the chunk, omit it; never infer or compute a missing value.
- **Contract v3 (proposed 2026-10-06, Arpita reviews):** the `filing` block (`form`, `filed_date`, `accession`) comes from the filing's EDGAR metadata and is attached **after** extraction, never generated by the model, so it cannot be invented. It is what makes extractor output usable point-in-time.

**Point-in-time fundamentals table** (new; Arpita builds it from XBRL; read by fundamental templates and `publication_lag_test`). One row per (company, concept, period, filing):

| Column | Meaning |
|---|---|
| `cik`, `ticker` | Company |
| `concept`, `value`, `unit` | Canonical concept (section 7.1), value in plain units (value × scale) |
| `period_start`, `period_end` | Period the fact describes (`period_start` null for balance-sheet facts) |
| `form`, `filed_date`, `accession` | The filing that reported it |
| `available_from` | First trading day after `filed_date`; strategies join on this, **never on `period_end`** |
| `is_first_report` | `true` for the first filing that reported this (concept, period); restatements and repeated comparatives are later rows with `false` |
| `source`, `source_span` | `"xbrl"` or `"extractor"`; verbatim span for extractor rows |

**Training example (shared by both agents)**
```json
{"id": "...", "task": "audit | extract", "prompt": "...", "target": {...},
 "meta": {"split": "train|val|test", "group": "template_id or company_cik", "bug_type": "..."}}
```

Multi-step auditor trajectories store the full sequence of (tool call, tool result, reasoning) turns in `target.trajectory`.

### 6.1 Diagnostics interface (DRAFT: A proposes, B reviews)

Purpose: B can write known-answer tests in `auditor/verification/` against these signatures before A's code exists.

**Data and strategy inputs**
- `prices`: `pd.DataFrame` indexed by (`date`, `ticker`) with columns `open, high, low, close, volume` (one adjustment setting for all OHLC columns).
- A strategy template exposes `run(prices, **knobs) -> BacktestResult`. Knobs are the methodology details diagnostics change: `signal_lag`, `fill` (`"same_close" | "next_open" | "next_close"`), `cost_model`, `lookahead` (bool; the injected look-ahead form, added 2026-10-07), `oos_start` (date or None: parameters chosen before it and results reported from it; None = chosen and reported on the whole sample; added 2026-10-07), `fit_window` (`"full" | "expanding"`), `split` (`"shuffled" | "time"`), `embargo_days`, `universe`, and for fundamental templates `data_timing` (`"filed" | "period_end"`) and `restated` (`"first_report" | "latest"`).
- `meta["report_start"]` (added 2026-10-07): first day of the reported period; diagnostics compute `before`/`after` on it.
- Spread model for a newly listed ticker (no estimate yet in its first weeks): filled with the day's highest estimate among the other traded assets (point-in-time, conservative, logged), so realistic-cost runs never fail on late listings.
- `BacktestResult`: `gross_returns` and `net_returns` (`pd.Series`, daily, DatetimeIndex), `weights` (date × ticker, after fill timing: **end-of-day positions after the day's trades**, so day t is exposed to `weights[t-1]`; clarified 2026-10-10), `trades` (`date, ticker, traded_value` signed, in dollars), `equity` (`pd.Series`), `meta` (dict).
- **Precise conventions (proposed in PR `a/interface`; code in `auditor/types.py`, `auditor/metrics.py`):**
  - `prices`: sorted, unique index; a missing bar is a missing row, NaN is not allowed (`validate_prices`).
  - Returns are simple daily returns with no NaN; `gross_returns`, `net_returns`, `equity` and `weights` share one index.
  - `equity` is end-of-day **net** equity: `equity[t] = meta["initial_capital"] × prod(1 + net_returns[:t])` (checked on construction; `meta["initial_capital"]` is required).
  - `trades`: one row per buy and per sell, buys > 0, sells < 0; trade dates lie on the returns index.
  - A strategy also exposes `name` and `default_knobs`; `before` in every diagnostic is the run with `default_knobs`. `signal_lag` is *extra* delay on top of the signal as written (0 = as written); templates render it into the code's shift, so code and twin agree.
  - Fundamental templates take the fundamentals table as an extra input; the engine stays price-only.
  - The `evidence.cost_model` string names the cost model: `"SPREAD-v1 + fees-v2026.10"` for realistic-cost runs, `"none"`, `"as_written"` (v3), or estimator names built by `auditor.costs.cost_model_name` (e.g. `"EDGE-21d-lag1 + fees-v2026.10"`). `flat_cost_model(bps)` names round-trip through the parser (no `1e-05` form); two fee tables in one name are refused. The fee table has `valid_through` (2026-12-31): later trades raise instead of getting $0 fees.

**Diagnostic functions** (all return a `DiagnosticResult` dict: `diagnostic, metric, before, after, cost_model, details`). *Implemented 2026-10-07* (`auditor/diagnostics/`): each re-runs the strategy as written with one change, which is exactly the fix of the flaw it targets (the same recipe bug injection uses), on the as-written **reported period**; `details` carries `report_start` and `z`; results are JSON-safe (non-finite → null).
- `shift_test(strategy, prices, shift=1, metric="sharpe")`: `LOOKAHEAD_SHIFT` (proxy: delays the whole signal; a clean fast strategy also collapses, and it equals `fill_lag_test` numerically in our engine)
- `fill_lag_test(strategy, prices, lag=1, metric="sharpe")`: `SAME_BAR_FILL` (fills one bar later; on a same-close fill this is exactly the next-close fix)
- `cost_test(strategy, prices, sweep_bps=(0,2,5,10,20,50))`: `COSTS_MISSING`; before = Sharpe as written, after = Sharpe with `SPREAD-v1 + fees-v2026.10`; `details` holds `break_even_bps`, `cost_range_bps`, `annual_turnover`, the measured `cost_charged_bps` as written (0 = no costs), the Sharpe sweep, and the section 5.2 severity
- `purge_test(strategy, prices, embargo_days=None)`: `FWD_LABEL_OVERLAP` (default: the label horizon)
- `time_split_test(strategy, prices)`: `SHUFFLED_CV`; before/after = accuracies on the same test days (Newey–West z); reported accuracies in `details`
- `expanding_refit_test(strategy, prices)`: `FULL_SAMPLE_FIT`
- `universe_test(strategy, prices, universe=None)`: `HINDSIGHT_UNIVERSE` (default: `auditor.universe.reference_universe`, a deterministic same-size universe chosen without hindsight — the HINDSIGHT control's universe)
- `oos_test(strategy, prices, split_date=None)`: `IN_SAMPLE_REPORT`; before = reported Sharpe, after = honest out-of-sample Sharpe; `details.expected_inflation` = expected maximum of the grid's Sharpe ratios under noise (deflated Sharpe ratio, Bailey & López de Prado 2014), filled for every strategy that searches
- `truncation_test(strategy, prices, n_cuts=8)` (*new, v3*): `LOOKAHEAD_SHIFT` (direct): recomputes the weights with prices after each cut removed (half the cuts on the days the weights changed most); before = 0, after = share of cuts whose earlier reported weights changed (or where the code cannot run on past data, e.g. a ticker not yet listed). Never fires on clean code (224 + 32 clean instances checked); fires on every injected look-ahead (100%, all forms, real prices) and also on full-sample fits, shuffled splits, full-sample searches and hindsight lists with unlisted tickers — it detects use of future data, not which flaw
- `publication_lag_test(strategy, prices, fundamentals)`: `PUBLICATION_LAG` (re-run with `data_timing="filed"`)
- `restatement_test(strategy, prices, fundamentals)`: `RESTATED_DATA` (if adopted)

**Cost functions** (`auditor/costs/`)
- `half_spread(prices, estimator="edge" | "corwin_schultz", window=21) -> pd.DataFrame` (date × ticker, fraction per side, already lagged one bar)
- `fees(trades, fee_table_version) -> pd.Series`
- `break_even_bps(result) -> float`

**Metric definitions** (shared, so tests and code agree)
- `total_return = prod(1 + r) − 1`; `sharpe = sqrt(252) × mean(r) / std(r)` on daily net returns, sample std (`ddof=1`), zero risk-free rate; NaN if fewer than 2 returns or all returns equal (an exact zero-std check divided by floating-point noise and gave ~1e16).
- `annual_turnover = 252 × mean(Σ|traded_value| / equity)`, counting every buy and sell. The denominator on day t is the **previous** end-of-day equity (`initial_capital` on day 1), i.e. the capital in place when the trades happen; days without trades count as 0.
- `break_even_bps = 10⁴ × (252 × mean(gross_returns)) / annual_turnover`: the per-side cost at which mean net return is zero. Within one run `net_t = gross_t − c × turnover_t` holds exactly with the turnover denominator above. The engine pays costs from cash (positions keep their shares), which raises exposure very slightly, so break-even computed from a cost-free run is accurate to a small relative error rather than exact. Negative if the strategy loses before costs; NaN if it never trades.

### 6.2 `config.yaml` (DRAFT: values are starting defaults, not decisions)

```yaml
run:   {name: auditor-sft-q3-4b-d1-s3407, task: audit, seed: 3407, output_dir: /kaggle/working/ckpt}
model: {base: Qwen/Qwen3-4B-Instruct-2507, load_in_4bit: true, dtype: float16, max_seq_length: 4096}
lora:  {r: 16, alpha: 16, dropout: 0.0,
        target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]}
data:  {dataset: qa-auditor-sft-data, version: 1, train_split: train, eval_split: val}
train: {method: sft, epochs: 2, max_steps: null, batch_size: 1, grad_accum: 16, lr: 2.0e-4,
        warmup_ratio: 0.03, save_every_steps: 100, max_session_hours: 8.5, resume: auto}
grpo:  {num_generations: 8, max_completion_length: 512,
        reward_weights: {verdict: 1.0, flaw_type: 1.0, line: 0.5, false_alarm: -2.0}}
inference: {engine: vllm, gpu_memory_utilization: 0.6, json_schema: schemas/auditor_v3.json}
logging:   {runs_md: training/runs.md}
```

- `max_session_hours: 8.5` makes the job checkpoint and stop before the 9-hour session cap; `resume: auto` picks up the latest checkpoint.

### 6.3 Naming conventions (DRAFT)

- **Kaggle Datasets:** `qa-{component}-{artifact}`, versioned with Kaggle's own dataset versions (e.g., `qa-auditor-sft-data`, `qa-extractor-data`, `qa-auditor-lora-sft`). Share each private dataset with the other person's account.
- **Run names:** `{component}-{method}-{model}-d{data_version}-s{seed}`, e.g., `auditor-grpo-q3-4b-d2-s3407`. Same name in `training/runs.md`.
- **Schemas:** JSON Schemas for constrained decoding live in `schemas/`, named by contract version (`auditor_v2.json`, `extractor_v2.json`).
- **Fee table:** `fees-v{YYYY.MM}`, matching the `cost_model` string.
- **Git branches:** Manish works on one branch, `a/dev` (from 2026-10-09; the older `a/<feature>` branches are history), with one descriptive commit per step, so any step can be undone with `git revert`. Arpita: `b/<feature>`. Any change under `schemas/` or section 6 goes through a pull request reviewed by the other person.

### 6.4 Statistical validator and sandbox (implemented 2026-10-09)

**Validator (`auditor/validator/`)**: deterministic numbers about a backtest's reported period that the auditor may cite (rule: no LLM-produced numbers). Output is JSON-safe; a block that cannot be computed reports `{"error": ...}` instead of failing.
- `validate(strategy, prices, factors=None, sizes=(1e5, 1e6, 1e7))` for a template instance; `validate_returns(returns, weights=None, trial_sharpes=None, split=None, factors=None)` for a bare daily return series (e.g. from a real notebook via the sandbox; leading NaN dropped, NaN in the middle rejected).
- **Sharpe** (`sharpe.py`; all formulas per period, displayed annualised): probabilistic Sharpe ratio vs 0 (Bailey & López de Prado 2012; population skew, non-excess kurtosis), minimum track record length at 95%, and for strategies that searched a grid the **deflated Sharpe ratio** (2014) with N and V from the grid's own scores. Reproduces the paper's example (SR0 = 0.1132, DSR = 0.9004). When the reported days were not searched (honest out-of-sample report) the value is named `dsr_conservative` (the paper's DSR does not apply; it is a lower bound).
- **Periods** (`periods.py`): yearly return and Sharpe, share of positive years, worst year, max drawdown; in-sample vs out-of-sample Sharpe with Lo's two-sample z (in sample starts on the first day a position is held, not the warm-up days; PSR, minimum track record and DSR also skip the warm-up days, `warmup_days_excluded`, validator version 2; ML templates hold nothing during training, so they have no in-sample record); **anchored walk-forward re-optimisation** for templates with a parameter search: each year the grid is re-searched on data before 1 January (`oos_start` knob) and the next year's returns are chained (approximation: the trades that switch parameters at the year boundary are not charged).
- **Factors** (`factors.py`): regression of the excess return on Fama–French 5 factors + momentum, Newey–West standard errors (lag `⌊4(T/100)^(2/9)⌋`, no small-sample correction); excess return = return − net exposure × rf, exposure = the previous day's end-of-day positions (our engine earns nothing on cash, so a dollar-neutral strategy subtracts nothing); needs ≥ 252 common days and ≥ 95% coverage (else "update the factor file"). Data: `scripts/download_ff_factors.py` writes `data/factors/ff_factors_daily.csv` (percent, as published) + `manifest.json` (download date, SHA-256 of the zips); the Ken French site is blocked in the cloud workspace, so Manish ran it locally: **downloaded 2026-10-09, data 1963-07-01 to 2026-08-31, committed** (French revises the files; keep one version per experiment). Sanity check on 2010–2024 ETF returns: SPY market beta 0.98, R² 0.996, alpha −0.13%/yr (t −0.6); IWM size beta 0.85; XLE value beta 0.81; a one-day misalignment would give R² near 0.
- **Capacity:** cost model Layer 4 (section 5.2) on the realistic-cost run.

**Sandbox (`auditor/sandbox/`)**: runs code we did not write (the 30 audited notebooks, S2 notebooks) in a separate process. `run_notebook(path, outputs=[...], timeout=600, memory_mb=4096, files={...})`, `run_code`, `run_cells` → `SandboxResult` (status ok / error / timeout / killed / crashed, per-cell errors with tracebacks, decoded outputs, an inventory of the variables left, stdout/stderr tails, `isolation`).
- Fresh temporary working directory (also `HOME`, `TMPDIR`; modules placed there import, as next to a notebook) and a minimal environment (no API keys, no proxies of ours).
- **Network:** on Linux with user namespaces (`unshare --user --net --pid`; works in the cloud workspace and Manish's VM) there is no network and every process the notebook starts dies with it (`isolation["network_isolated"] = True`). Elsewhere only a Python-level guard + dead proxy settings: **not isolated** (C extensions and subprocesses can still connect); check the flag.
- **Limits:** wall-clock timeout (also on Ctrl-C), and on Linux address space, CPU seconds and file size, per process (workers a notebook starts get the same limits each).
- Notebooks: code cells only; `%magic` / `!shell` statements become `pass` at the same indentation (line numbers kept), `%%` cells are emptied; continuation lines and text inside strings are left alone.
- Outputs come back as JSON, never pickled: numbers, strings, lists, numeric Series/DataFrames/arrays (time zones kept); dates, text and durations are refused, not converted.
- Not a filesystem jail: the code can read any file the user can. Run public notebooks only.
- **Real notebooks download their own data** (yfinance etc.), which the sandbox blocks. *Decided 2026-10-10:* a data stand-in serves them from local files (section 6.5).
- Since 2026-10-10: a per-library interpreter (`python=`; notebooks pin old library versions), a real `__main__` module (classes the notebook defines can be pickled), a relative `sys.argv[0]` (backtesting.py wrote its plot next to our code), `%%time`/`%%capture` bodies kept, `%%writefile` written, `from __future__` handled, and capture of every dated numeric series plus the series inside library result objects (vectorbt `Portfolio`, pybroker `TestResult`, backtesting.py stats).

### 6.5 Multi-turn audit environment (implemented 2026-10-10)

Code: `auditor/env/` (`tools.py`, `env.py`, `cases.py`, `teacher.py`, `score.py`), `auditor/sandbox/datashim.py` and `data.py`, scripts `build_trajectories.py`, `run_agent.py`, `verify_items.py`, `notebook_feasibility.py`, `fetch_notebook_data.py`. Tests: `auditor/tests/test_env.py`.

- **Episode.** The auditor sees the numbered code, what it printed (last 30 lines) and the variables left; it calls one tool at a time and ends with `submit_audit`: verdict, findings (flaw type, line, severity, `evidence_call` = the number of the call that supports it or 0 for the code alone, explanation ≤ 400 characters) and trust grade. OpenAI/Qwen function calling (`TOOL_SPECS`), so the same loop serves vLLM, the teacher and GRPO rollouts. At most 6 calls; every observation carries its call number; an invalid answer comes back with its problems ("unknown" severity only with evidence 0); the trust grade is set by the environment from the severities (a fixed rule; rejecting answers over it wasted turns in the baseline); tool calls the server could not parse (`<tool_call>` text with raw line breaks) and JSON answers written as text are recovered (`auditor/env/parsing.py`), and the model is told exactly why when they cannot be; arguments a tool does not take are refused without running anything; a tool bug returns `tool_error` instead of ending the episode. Draft output schema: `schemas/auditor_v4_draft.json` (**to agree with Arpita**: evidence becomes a call reference).
- **The tools work on any code.** A template item is its rendered code plus a hidden cell that loads `prices` through the data stand-in, so training and real use go through the same tools.
  - `truncation_test`: cuts the data at 4 dates spread over the span where the strategy holds positions, each moved to the end of 5 days with a position (a look-ahead filled with a default 0 shows only there; it hid one centred window before); lists the series whose values on or before a cut change, the first changed date and `decision_changed` (series named like positions, weights, signals or predictions). Two identical full runs separate randomness; `tested: false` when the code read no market data through the loaders (e.g. local files) or fails at every cut. Forward-looking labels and parameters searched on data before the reported period change by design; the auditor must read where the change is.
  - `patch_and_run(edits)`: replaces lines, re-runs, diffs the printed output; when both runs keep a returns series on the same days, Memmel's paired Sharpe test (difference before − after, z); on different days (e.g. the fix reports another period) both Sharpe ratios only.
  - `positions_test(variable, symbol, start)`: the positions through our engine (drift between changes, no costs): Sharpe with a same-bar fill and a next-close fill, turnover, break-even cost per side (None without gross profit) and the realistic cost per side of those trades (spread model v1 + fees), from `start`.
- **Data stand-in** (`datashim.py`, installed in the sandbox child): `yfinance.download`/`Ticker`/`Tickers` and pandas-datareader serve daily bars from per-symbol CSVs in Yahoo's convention (classic pre-0.2.51 defaults) from `data/cache/notebook_store` (built from our price cache) and `data/cache/notebook_data` (`scripts/fetch_notebook_data.py`, run where Yahoo is reachable). `cut` removes later rows everywhere; `period` counts from the end of the store, not the cut; a missing symbol raises `MissingData` and is recorded as a request (NaN columns in a multi-symbol call); served symbols are logged.
- **Code-only mode** (`runnable=False`): no first run, tools answer `unavailable`; findings cite evidence 0 with severity "unknown" (medium for the trust grade). Used for 40% of trajectory pairs, because most real notebooks cannot run here.
- **Feasibility on real notebooks** (`scripts/notebook_feasibility.py`, `report/tables/notebook_feasibility.md`; development set = the 105 backtest-like notebooks in the same repositories, the 30 audited ones excluded): 9 ran at first; after fetching the Yahoo data they asked for (`scripts/fetch_notebook_data.py`, two rounds, 2026-10-11; `FB` is served as `META`, since Yahoo gave the old ticker to an unrelated ETF) **13 run**; still blocked: 4 on a Philippine (PSE) ticker, 1 on XRP data, 1 on `ray`, 1 on plotly image export (kaleido); 4 need local data files and 4 other data (crypto exchange, PSE); 36 are platform-only (Quantopian, QuantConnect); 19 import a private helper library; 9 need a zipline data bundle; 8 a missing library (incl. `ray`); 5 fail from version drift (incl. kaleido); 2 are Python 2. Library notebooks keep their state in result objects, hence the adapters. Estimate for the 30 audited (by repository): ~11–13 executable once data is fetched, the rest code-only. fastquant's `alma` indicator changed before a cut in one run: a possible library look-ahead, not verified.
- **Teacher** (`teacher.py`; knows the labels): `truncation_test` on every item; `positions_test` from the reported period on both items of a cost pair; `patch_and_run` with the clean control's text for each labelled flaw the first checks do not show; findings cite their call, with explanations built only from tool results. Look-ahead counts as shown only when a decision series changes at a cut inside the reported period; clean summaries say which changes are a parameter search before the reported period and which are forward-looking labels; a clean item whose positions change inside the reported period raises instead of producing a contradictory example. Severities come from the labels; the system prompt states the labelling rule so they can be read from the tools (paired z and difference, break-even vs realistic cost, accuracy change; `IN_SAMPLE_REPORT` cannot be measured by a tool).
- **Score and reward** (`score.py`): the single-step fields plus the number of calls. Reward: +1 correct verdict, −2 false alarm, ±0.5 per flaw type named correctly / wrongly, +0.25 per correct line and severity ("unknown" counts as wrong when the code could run), −0.5 if a finding states a number found nowhere in the episode (signs count), −0.05 per call, −1 for no valid answer.
- **Teacher check on real items** (one pair per single-flaw cell of every template, real prices): 108 episodes (54 pairs): every verdict, flaw type, line and severity right, every explanation grounded, mean reward 1.91 on flawed items and 0.94 on clean ones, 1.5 calls per episode; the truncation test shows look-ahead inside the reported period in 9 of 10 look-ahead items (an RSI `diff(-1)` typo is shown by the patch instead) and never on a clean item, while 30 of 54 clean items have some changed series (labels, or a parameter search before the reported period).
- **Trajectories `traj-v2`** (2026-10-17, from gen-v2, rebuilt from scratch with the current tools; supersedes `traj-v1`'s 656 / 82): `scripts/build_trajectories.py`, train and val templates only, 40% of pairs code-only: **736 train / 92 val episodes** (368 / 46 pairs; 8 pairs per train cell, 1 per val cell, now incl. `ma_crossover_lib`), 0 failed, all grounded, 1.7 calls per runnable episode; 9.5K characters median, 13.2K max incl. the tool specs. At 3.3–4.1 characters per token (calibrated on the baseline's served prompts) that is ≤ ~4K tokens, so the teacher episodes fit 8,192 with room (the untrained model's own episodes reached 5.7K; exact counts: `tokenize_split`'s report or `scripts/check_token_lengths.py` on Kaggle). Packed as the Kaggle Dataset `qa-auditor-traj-data` by `kaggle/sft/build_dataset.py` with `auditor/sft/multiturn.py` (token ids with an assistant-only loss mask: the span of each assistant turn is found by rendering prefixes with the chat template, refused if the template is not prefix-consistent; over-long episodes dropped, never truncated) and `kaggle/sft/README.md`; proposed config `training/configs/auditor-sft-multiturn.yaml` (8,192, data v2). **Training notebook `kaggle/sft/sft.ipynb` (2026-10-18, Manish, since Arpita is on the extractor):** QLoRA 4-bit + LoRA r 16 on one T4 via Unsloth (fallback: plain transformers + peft + bitsandbytes, `USE_UNSLOTH = False`), the base model's own tokenizer and chat template for the data (what vLLM serves), HF `Trainer` on the pre-tokenized rows (batch 1 × 16 accumulation, 2 epochs ≈ 92 steps, cosine, 8-bit AdamW, fp16), eval loss every 25 steps, saves `auditor-lora/` + `sft_report.json` (with the model's first turn on a validation episode). Dry-run end to end on CPU with a tiny random Qwen3 (transformers 5.20, peft 0.21): tokenization, LoRA, training, saving and generation work; the Unsloth and 4-bit paths need the GPU and are untested. **Evaluation:** `kaggle/baseline/baseline.ipynb` now finds an adapter among its inputs and serves it next to the base model (`--enable-lora`, model name `auditor`), running both on the same items (`sft_*` files; `RUN_BASE`). `multiturn.py` falls back to ChatML markers when a template is not prefix-consistent. The test templates are not turned into trajectories: the model is evaluated by running it in the environment.
- **Prompted baseline:** `scripts/run_agent.py --policy endpoint` against `vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-auto-tool-choice --tool-call-parser hermes`, on the `sft-v1` test items (tools run on CPU next to it) and on real notebooks (`--notebook`, `--python`, `--code-only`). `--policy teacher` checks the pipeline. **Kaggle setup** (`kaggle/baseline/`, 2026-10-11): `build_dataset.py` packs a private dataset (code, price and spread caches, the 902 test-template items, 27 real development notebooks, the pinned numpy/pandas/scikit-learn versions the items were made with; bundles gitignored) and `baseline.ipynb` runs vLLM on one T4 and four runs: smoke, test pairs with tools, the same code-only, real notebooks code-only (episodes in parallel, resumable, prompt tokens recorded). vLLM 0.31 on one T4 at 24K context (32K does not fit the KV cache). **First run (2026-10-12, untrained model, 108 test episodes each, half clean):** with tools 44% verdict accuracy, **96% false alarms**, 87% detection, 3.9 calls per episode; code only 52% accuracy, 46% false alarms; real notebooks 24 of 27 answered (14 flagged). With tools the model reads the evidence as a flaw almost every time: missing costs from comparing the code's cost line with the realistic cost (36 false alarms), same-bar fill from the two fill timings `positions_test` reports (25), look-ahead from forward-looking labels or parameter-search changes before the reported period (22) — what the teacher trajectories demonstrate. Harness problems it exposed, fixed 2026-10-12: 103 answers rejected only for the trust grade (now set by the rule), 50 tool calls with unparseable JSON (now recovered, else explained) that left the model looping on "submitted", fenced JSON answers, an unclear `positions_test` symbol error. Prompt tokens: max 7.2K on test episodes, 12K on real notebooks, so multi-turn SFT needs 8,192, not 4,096. **Re-run after the fixes (2026-10-12):** every answer valid (was 92%); with tools 51% verdict accuracy, **98% false alarms** (53 of 54 clean items flagged), 100% detection, 3.9 calls, mean reward −1.55, macro F1 0.09; code only 60% accuracy, 41% false alarms, 61% detection, macro F1 0.18; real notebooks 27 of 27 answered (17 flagged). Prompt tokens now max 5.7K on test episodes, 10.4K on real notebooks (8,192 for SFT stands; real notebooks need truncation or 12K at inference). The fixes removed the harness noise; what is left is the model reading the evidence backwards: 31 of 38 missing-cost false alarms come where break-even cost is over 10× the realistic cost (costs cannot matter), 24 of 28 same-bar-fill ones where the two fill timings give Sharpes within 0.1, 17 of 22 look-ahead ones where the truncation test changed nothing. So tools hurt the untrained model (51% vs 60% code only) — the gap multi-turn SFT on the teacher trajectories must close; the evidence-only rule (90%, 0 false alarms) is the bar. One smoke episode failed on a thread race in building the notebook store (threads share a PID, so two workers wrote into one temporary folder); fixed with a unique temporary folder. Results in `runs/kaggle-baseline/` (gitignored; run 1 not kept in the repo).

---

## 7. Data

| Source | Use |
|---|---|
| SEC EDGAR filings (10-K, 10-Q only) | Extractor inputs. 8-Ks dropped: numbers in earnings press releases are mostly not XBRL-tagged, so there is no ground truth to check against |
| SEC XBRL companyfacts / frames APIs | Extractor ground truth (value, unit, period, filing date) **and the point-in-time fundamentals table** (filed dates; first-reported vs restated values) |
| Free price data (yfinance): **US stocks and ETFs only**, daily bars | Running strategies, including the ~250 extractor companies for fundamental strategies; known survivorship gaps (delisted tickers missing) are a documented audit case. Use one price-adjustment setting consistently for all OHLC columns, since the spread estimators in 5.2 use open, high and low as well as close |
| Fama-French factors (Ken French library) | Validator factor regressions |
| Official fee schedules (SEC Section 31, FINRA TAF, one named broker's commission schedule) | Versioned fee table `data/fees/` with effective dates (section 5.2, Layer 3) |
| `data/backtest_notebook_audit.csv` | Held-out real-world test set for the auditor |

**Data integrity rules**
- **Company selection (decided 2026-10-06):** the ~250 extractor companies are drawn from US-listed stocks with continuous yfinance price history over 2011–2025 (XBRL covers nearly all filers from 2011), so the same companies serve the extractor and the fundamental strategies. A list chosen today has survivorship bias (delisted firms are missing from yfinance); document it and use it as a real-world `HINDSIGHT_UNIVERSE` discussion point.
- **Fundamental data is joined on `available_from`, never on `period_end`.** Fundamental strategies run 2011–2025.
- Auditor training data uses XBRL-built fundamentals. The end-to-end pipeline experiment uses extractor outputs on extractor **test** companies and years only, so the error-propagation result is not flattered by training data.
- Strip inline XBRL tags from filing HTML before training (otherwise the answer leaks).
- Split extractor data **by company and time**, never randomly (decided). ~250 companies in total. Proposed (B to confirm): 200 train / 25 val / 25 test companies; cutoff year Y = FY2023. Train uses train companies up to Y. **Main test** uses held-out companies after Y. Train companies' filings after Y never enter training; they form a second, easier test slice (known company, new year).
- **Chunking (decided):** max 4K tokens per chunk, chunked by structure: one financial statement or table per chunk, with its scale line ("in millions, except per-share data") and column headers repeated at the top. Before locking this in, B counts tokens for the statement tables in ~20 real filings; switch to 8K only if many don't fit.
- In companyfacts, `fy`/`fp` describe the *filing*, not the period of the fact, and a 10-K repeats prior-year comparatives. Identify each fact by its `start`/`end` dates and deduplicate by period.
- Split auditor data **by strategy template**, so test strategies are not near-copies of training ones.
- Never train on the 30 audited notebooks.

### 7.1 Extractor concept list (decided: 22 concepts)

| Statement | Concepts |
|---|---|
| Income | Revenues\*, CostOfRevenue, GrossProfit, ResearchAndDevelopmentExpense, SellingGeneralAndAdministrativeExpense, OperatingIncomeLoss, IncomeTaxExpenseBenefit, NetIncomeLoss, EarningsPerShareBasic, EarningsPerShareDiluted, WeightedAverageNumberOfDilutedSharesOutstanding |
| Balance sheet | Assets, AssetsCurrent, Liabilities, LiabilitiesCurrent, StockholdersEquity, LiabilitiesAndStockholdersEquity, CashAndCashEquivalentsAtCarryingValue, LongTermDebtNoncurrent |
| Cash flow | NetCashProvidedByUsedInOperatingActivities, NetCashProvidedByUsedInInvestingActivities, PaymentsToAcquirePropertyPlantAndEquipment |

\*Revenue is tagged inconsistently across companies. Map `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax` and `SalesRevenueNet` to one canonical concept.

**Identity checks:** use `Assets = LiabilitiesAndStockholdersEquity` (many companies don't report a total `Liabilities`) and `GrossProfit = Revenues − CostOfRevenue` where all three are tagged.

---

## 8. Models and training

- **Base model (decided):** `BASE_MODEL = Qwen/Qwen3-4B-Instruct-2507`, `FALLBACK_MODEL = Qwen/Qwen3-1.7B` (run with thinking disabled).
  - Why: plain dense transformer that works on T4/fp16 with Unsloth and vLLM; native tool calling (needed for S1); non-thinking, so outputs stay short and GRPO rollouts are cheap. The fallback shares the tokenizer and chat template, so data, grammar and reward code carry over unchanged.
  - **Rejected: Qwen3.5-4B.** Unsloth supports Qwen3.5 GRPO only with `fast_inference=False` (no vLLM rollouts); the TRL + vLLM colocate bug for text-only Qwen3.5-4B (vllm-project/vllm#36275) is still open; Gated DeltaNet kernels compile slowly on T4 and there are fp16/T4 reports in vLLM. GRPO would be several times slower within our quota. Revisit only if vLLM rollout support lands.
  - Rejected: Gemma 4 E4B (8B total parameters despite the name; Gemma history of fp16 overflow).
- **Larger open baseline (section 9):** Qwen3-14B, AWQ 4-bit, served with vLLM on one T4. Same family, so the comparison isolates the effect of fine-tuning.
- **Fine-tuning:** QLoRA via Unsloth/TRL. Kaggle T4 GPUs have no bf16: use fp16.
- **GPU type (decided): Kaggle "GPU T4 x2" only, never P100.** vLLM and Unsloth require CUDA capability ≥ 7.0; the P100 is 6.0. Use the second T4 either as a vLLM generation server for GRPO (TRL server mode) or to run a second eval job in parallel.

**Compute plan**

| Where | Used for | Notes |
|---|---|---|
| Kaggle, A's account | Auditor SFT/GRPO, auditor eval | Plan on 30 GPU hrs/week per account (guaranteed; bonus hours sometimes). Session cap is reported as 9 or 12 hours: **design every job to checkpoint and resume within 9 hours** |
| Kaggle, B's account | Extractor SFT/GRPO, all evaluation runs, ablations | Same limits; running both quotas in parallel roughly doubles weekly GPU time |
| A's laptop (GTX 1650, 4 GB) | Development, running backtests and diagnostics (CPU), quick model checks, demo | Run a Q4_K_M GGUF (~2.5 GB) of the fine-tuned model with llama.cpp or Ollama; use JSON-schema / grammar-constrained output there too. VRAM is tight: use a q8_0 KV cache or cap context at ~6K tokens |

- **Serving on Kaggle:** vLLM (fast batched generation for GRPO rollouts and evaluation) with JSON-schema constrained decoding; target ≥95% valid outputs.
- **Serving on the laptop:** llama.cpp/Ollama, not vLLM, since 4 GB of VRAM is too tight for vLLM's memory needs.
- **Budget rule:** before each GRPO run, time one step and estimate total hours; if a run won't fit in the remaining weekly quota, shorten it or switch to the fallback model rather than start it.
- **Week-1 timing protocol (B runs it):** SFT: 25 steps at the real sequence length, discard the first 5 as warm-up, log tokens/s and peak VRAM. GRPO: 5 steps with real settings (`num_generations=8`, completion length ~512, real prompt length), log s/step. Estimated hours = steps × s/step × 1.15. Log in `training/runs.md`.
  - Planning numbers until measured: ~1,000 tokens/s for 4B QLoRA SFT on a T4 (≈3.5 h/epoch for ~4K examples × ~2.5K tokens) and 30–60 s per GRPO step (≈2.5–5 h for 300 steps). If measured GRPO time is >2× worse, use the 1.7B fallback for GRPO.

**Auditor rewards (GRPO)**
- \+ correct verdict; + correct flaw type; + correct line (within tolerance)
- − false accusation on a clean control (weighted heavily: calibration is the headline metric)
- Multi-step version (implemented, section 6.5): − 0.05 per tool call (efficient investigation), − 0.5 for a number found nowhere in the episode, "unknown" severity wrong when the code could run

**Extractor rewards (GRPO)**
- \+ schema valid; + value matches XBRL by the match rule in section 6 (exact at printed precision); + correct unit and scale
- \+ `source_span` exists verbatim in the filing **and contains the number**
- − any number not supported by its span

---

## 9. Evaluation

| Component | Metrics | Compared against |
|---|---|---|
| Auditor | Detection F1 per flaw type (incl. `PUBLICATION_LAG`), localization accuracy, **false-alarm rate on clean controls**, accuracy of estimated P&L impact; external test on the rigged-backtest benchmark's 96 items if released | Base 4B, larger open model (Qwen3-14B, prompted), single-step vs. multi-step, with vs. without diagnostics |
| Extractor | Value accuracy, unit/scale error rate, citation-verified hallucination rate | Base 4B, larger open model (Qwen3-14B) |
| Real world | Auditor findings vs. our manual labels on 30 notebooks; prevalence in second sample | Manual labels (with inter-annotator agreement) |
| System | Fraction of generated spurious strategies correctly rejected | Pipeline without auditor |
| **Pipeline** (headline) | Change in strategy return and Sharpe when fundamentals come from the extractor instead of XBRL; fraction of audit verdicts that change; how both scale with the extraction error rate | XBRL ground-truth fundamentals; base-model extractor |

**Ablations:** no diagnostics (read-only auditor), SFT only vs. SFT + GRPO, single-step vs. multi-step, no citation reward.

---

## 10. Team roles

Both people write code (Manish with Claude Code, Arpita with other LLM assistants). The split is by **component ownership**, with A taking the strategy side. Each person also **cross-checks the other's most critical code**, since this project is about bugs that look correct.

**Person A: Manish, Auditor + Strategies owner (Claude Code; laptop with GTX 1650)**
- Strategy templates (all families, incl. fundamental), bug injection + matched clean controls, diagnostics (incl. `publication_lag_test`), validator, sandbox
- Auditor SFT data, auditor training runs on A's Kaggle account
- Multi-turn audit environment, privileged teacher, trajectories (S1)
- Strategy generation agent: JSON DSL, deterministic engine, generator (S3, reduced; section 11)
- End-to-end pipeline run and the error-propagation experiment (with Arpita)
- Demo audit view (red-line highlights, collapsing money curve, trust grade, click-through to filing citations)
- Real-world evidence: impact measurement on audited notebooks (S2)

**Person B: Arpita, Training infra + Extractor owner (other LLM assistants)**
- Kaggle training pipelines: config-driven SFT and GRPO notebooks, vLLM serving with constrained JSON, checkpoint/resume (used by both agents)
- Extractor end to end: XBRL companyfacts pull, filing chunking, inline-tag stripping, company/time splits, reward functions, checks (unit/scale, span verification, accounting identities), training on B's Kaggle account
- **Point-in-time fundamentals table** from XBRL (filed dates, `available_from`, first-reported vs restated); company selection overlapping the price universe; extractor contract v3 (`filing` block from EDGAR metadata)
- Evaluation harness: metrics, baselines (base model, larger open model), ablations (S4)
- Demo app shell + filing view with clickable citations
- Real-world evidence: second-sample audit, Cohen's kappa labels (S2)

**Notes for Arpita from Manish's side (as of 2026-10-10; start here)**
- **New: the auditor is multi-turn** (section 6.5). What the training side needs:
  - **Update 2026-10-18:** Manish wrote the training notebook too (`kaggle/sft/sft.ipynb`, section 6.5), so this is no longer waiting on you; a review of it is welcome.
  - **Data `traj-v2`** (Kaggle Dataset `qa-auditor-traj-data`, 2026-10-17; replaces traj-v1): 736 train / 92 val episodes; one episode per line, `messages` in OpenAI format (assistant turns with `tool_calls`, arguments as JSON strings; `tool` turns with `tool_call_id`), and `tools.json` (the tool specs). **Ready to train:** the dataset includes `multiturn.py` (`load_split`, `tokenize_split(tok, episodes, tools, max_len=8192)` → `input_ids`/`labels`/`attention_mask` with loss on assistant turns only, plus a length report) and a README with the trainer settings (pre-tokenized rows, labels padded with -100, shuffle, no `assistant_only_loss`). Proposed config: `training/configs/auditor-sft-multiturn.yaml`. Please check the report's token max on Kaggle (estimated ≤ ~4K).
  - **Output format change to agree on:** the final answer is the `submit_audit` call (`schemas/auditor_v4_draft.json`): a finding cites the tool call that supports it instead of an evidence object, and severity may be "unknown" for code that cannot run.
  - **Evaluation and GRPO:** the environment is plain Python (`AuditEnv.reset()` gives the first messages, `step(name, arguments)` returns the observation; `auditor.env.score` scores and rewards an episode). Tools run the code on CPU, so they need the repo plus the price cache (`data/cache/prices`, `notebook_store`) in the Kaggle dataset. `scripts/run_agent.py` is a working loop against a vLLM server. For GRPO we need multi-turn rollouts (TRL's environment/tool rollouts or a custom loop); can you check what your pipeline supports?
  - `sft-v2` (2026-10-17, 4,398 / 550 / 890; replaces sft-v1: fill-balanced controls, library-style templates) stays as the single-step ablation; its files are in pair order (control right before its flawed item): shuffle.
- **Auditor SFT data is ready** (section 5.5): `sft-v1` = 4,364 train / 582 val / 888 test examples in the shared format; Manish uploads it as the Kaggle Dataset `qa-auditor-sft-data`. For the SFT notebook: build chat messages with `auditor.sft.messages(example)` (system prompt + user prompt + the target as one line of JSON), or equivalently `system_prompt.txt` + `prompt` + `json.dumps(target, ensure_ascii=False)`; never show `meta`. Evaluate with `auditor.sft.score.parse_output`, `score`, `aggregate` (and decode with `schemas/auditor_v3.json`); `baselines.json` has the numbers to beat. Please run `python scripts/check_token_lengths.py --data <dataset dir>` on Kaggle (needs `transformers`; the Hub is blocked for Manish) and report p95/max against `max_seq_length` 4096.
- **New since 2026-10-07: validator, sandbox and market impact are implemented** (section 6.4; Layer 4 in 5.2). Known-answer tests for them belong in `auditor/verification/` like the diagnostics ones. Suggested hand checks:
  - PSR/DSR/minimum track record: `auditor.validator.sharpe.psr_from_moments`, `expected_max_sharpe`, `min_track_record_length` against your own computation of the formulas (the paper's example is already in A's tests; pick different numbers).
  - Newey–West: `auditor.validator.factors.ols_newey_west(y, x, lag)` on a tiny data set (e.g. 6 rows) computed by hand; `factor_regression` on synthetic factors with known betas.
  - Walk-forward: on a hand-built price series where the best grid point changes in a known year, `auditor.validator.periods.walk_forward` must switch parameters in that year and not before.
  - Impact: `auditor.costs.impact.capacity` on a backtest with one trade of known size, σ and ADV; check impact bps = σ·√(Q/ADV) and the break-even size formula.
  - Sandbox: a notebook that tries to download must fail; a `while True` must time out; outputs must round-trip exactly.
- **Diagnostics are implemented** (`auditor/diagnostics/`, section 6.1): the known-answer tests go in `auditor/verification/` against those signatures. Defaults changed from the first draft: `fill_lag_test` metric is `"sharpe"`; `purge_test`, `universe_test`, `oos_test` take `embargo_days=None`, `universe=None`, `split_date=None` (the strategy's own horizon / a hindsight-free reference universe / its split). New: `truncation_test(strategy, prices, n_cuts=8)` for look-ahead. A strategy for a hand-built test is any `TemplateInstance` (`auditor.templates.TEMPLATES[name].sample(seed)`) on `auditor.data.synthetic_prices`.
- **Auditor output schema for constrained decoding is now `schemas/auditor_v3.json`** (the training configs already point to it); evidence may carry a `z` field. `auditor.contracts.validate_audit_output` checks outputs.
- **Pair review (~50 pairs, cross-check below):** regenerate the pilot with `python scripts/generate_pairs.py --pairs 20 --out data/auditor/pilot-v0` (gitignored; ~65 minutes on 2 cores); each line of `items.jsonl` is one item (code, verdict, findings with line and severity, diagnostics). `summary.json` lists the automatic checks and the slot-text signatures per flaw.
- **For SFT data and evaluation:** keep `injected`, `variant`, `knobs` and `params` out of prompts (they reveal the label); report the evidence-only baseline (section 5.4) next to the trained auditor.

**Notes for Arpita: extractor handover (2026-10-30, Manish is taking over the extractor while you are on placements)**
- **Branch:** your `b` branch is copied to `b-dev` (git cannot have `b/dev` while a branch called `b` exists). Extractor work continues there; please do not push new work to `b` without telling Manish.
- **Please share the built data** (it is only on your machine, `data/` is ignored): `data/extractor/{train,val,test_main,test_known_company}_final.jsonl` (and `_clean` if handy), `companies.csv`, `build_stats.json`, `token_check.md`, `failed.txt`, ideally as the private Kaggle Dataset `qa-extractor-data` shared with Manish's account. Say which command built it (`--forms`, `--all-periods` or not) and whether `data/extractor/work/` was cleared after the tag aliases were added (`common.TAGS_FOR`, "added after the pilot"): the per-filing cache is reused on a re-run, so filings labelled before that change keep the old labels.
- **New check:** `scripts/check_extractor_data.py` (tests `extractor/tests/test_check_extractor_data.py`) checks the built files: company/time splits, inline-XBRL leakage, the contract, spans and the XBRL match rule (`--xbrl data/fundamentals/fundamentals_xbrl.csv.gz`), duplicates, lengths (`--tokenizer` on Kaggle). Your pipeline's output on the synthetic filing passes it.
- **Contract questions from your README, still open:** (1) sign: capex is printed "(9,447)" and stored +9447 in XBRL, so `value` as printed fails the literal match rule; proposal: keep the printed sign in `value` and compare magnitudes in the match rule and the reward; (2) match tolerance: your per-decimal rule (`0.5 x scale x 10^-decimals`) is stricter than the contract's; proposal: adopt it; (3) alias tags (`CostOfGoodsAndServicesSold`, `CostOfGoodsSold`, `StockholdersEquityIncludingPortion...`, `EarningsPerShareBasicAndDiluted`) are used for labels but are not in section 7.1; (4) `period_label` uses the calendar year of the end date: 52/53-week fiscal years ending in the first days of January get the later year, and two consecutive years can get one label (the check reports both).
- **Not built yet:** the extractor training notebook/config, `schemas/extractor_v*.json` for constrained decoding, and the accounting-identity checks (section 7.1).

**Cross-checks (each person verifies the other's critical code)**
- Arpita writes small, hand-computed known-answer tests for each of A's diagnostics (incl. `publication_lag_test` on hand-built filing dates) and reviews ~50 generated flawed/clean pairs ("do they differ in exactly one detail?").
- Arpita writes the cost-model verification tests (simulated known-spread test and truncation test, section 5.2) and checks the fee table against its source links.
- Manish spot-checks ~50 of Arpita's extractor examples against the filings, checks that no company or time period leaks across splits, and checks ~20 `filed_date` / `available_from` values in the fundamentals table against EDGAR.
- Both label a shared subset of notebooks independently for Cohen's kappa.

**Handoff mechanics**
- One GitHub repo; each person works in their own folders and opens a pull request when touching a shared contract (section 6).
- Datasets and LoRA adapters are shared as versioned Kaggle Datasets (or on the Hugging Face Hub).
- Every Kaggle notebook reads a `config.yaml` (model, data version, seed, hyperparameters) and logs results to `training/runs.md`.

**Parallelism rules**
- Arpita ships the config-driven SFT notebook by end of week 1 and GRPO by mid week 2, so A is not blocked on training.
- A builds and fully tests diagnostics without any LLM in week 1.
- Cross-check tests must pass before any component's output is used in training or reported.
- Split GPU work: A's Kaggle quota runs auditor jobs, B's runs extractor and evaluation jobs.
- Weekly 30-minute sync on checkpoint items only.
- Compute is the bottleneck, not coding: keep both Kaggle quotas busy; queue a run before starting the next feature.

---

## 11. Timeline (LLM-assisted coding, with stretch goals 1–4 included)

Stretch goals: **S1** multi-step agentic auditor · **S2** presentation evidence · **S3** strategy generation agent (reduced to make room for the pipeline) · **S4** larger evaluation and ablations.

| Week | Person A: Manish (Auditor + Strategies) | Person B: Arpita (Training infra + Extractor) | Checkpoint |
|---|---|---|---|
| **1** | Repo + config system (6.2); diagnostics interface (6.1); engine ✔; 8 strategy templates (2 per family) ✔ (11 built); cost model ✔ (4 layers); bug injection with matched clean controls for all taxonomy types ✔ (`PUBLICATION_LAG` in week 2); diagnostics + validator + sandbox ✔; A's test suite ✔ | Kaggle setup on both accounts; vLLM + constrained JSON; config-driven SFT notebook; XBRL pull, chunking, tag stripping, splits; extractor concept list and unit/scale rules; **pick ~250 companies with continuous 2011–2025 price history**; **known-answer tests for A's diagnostics**; week-1 timing benchmark; token-length check on ~20 filings | Diagnostics pass both test suites; base model returns valid JSON; extractor dataset ready |
| **2** | Auditor SFT data (diagnostic results + verdicts); remaining templates incl. **fundamental family (value, quality)**, **`PUBLICATION_LAG` + `publication_lag_test`**, walk-forward ML template; auditor SFT on A's Kaggle; **spot-check Arpita's extractor data** | GRPO notebook; extractor SFT on B's Kaggle; extractor reward functions and checks; **point-in-time fundamentals table** (filed dates, first-report flag); extractor contract v3 | Both SFT models beat their base models; fundamentals table passes A's date spot-check |
| **3** | Auditor GRPO on A's Kaggle; run auditor on the 30 audited notebooks vs. manual labels | Extractor GRPO on B's Kaggle; evaluation harness and baselines for both agents; demo app shell with filing view and clickable citations | **Core project complete** (incl. `PUBLICATION_LAG`) |
| **4** | **S1:** multi-turn environment (agent picks diagnostics); privileged teacher; trajectory generation. **Pipeline:** run fundamental strategies on extractor outputs. **S3 (reduced):** strategy JSON DSL (incl. fundamental signals) + deterministic engine + generator | **S4:** ablation runs; multi-turn support in the training pipeline for S1. **Pipeline:** extractor batch run on test companies/years. **S2:** collect and audit second sample (15–20 notebooks, incl. some fundamental strategies) | Multi-turn env runs; pipeline produces strategies on extracted data |
| **5** | **S1:** multi-step rejection-sampling SFT, then GRPO with per-call cost if compute allows. **Pipeline:** error-propagation experiment (with Arpita). S3: small generate → audit loop only (swarm dropped unless time) | **S1/S3 evaluation runs** on B's Kaggle; **S4:** ablation analysis + comparison with the rigged-backtest benchmark setup; **pipeline:** error-propagation analysis | Multi-step vs. single-step results; error-propagation result |
| **6** | **S2:** measure P&L impact on rows 3, 5–8, 10 with fixes applied; demo audit view (red-line highlights, collapsing money curve, trust grade, base vs. fine-tuned side-by-side, click-through from a fundamental number to its filing sentence) | **S2:** independently label 10–15 of the original 30 for Cohen's kappa; add `selection_bias` and `in_sample_reporting` columns; finalize prevalence numbers; integrate demo views (pipeline view: filing → data → strategy → audit) | Demo runs end-to-end; all evidence numbers final |
| **6.5** | Report: auditor, strategies, pipeline, real-world evidence | Report: extractor, fundamentals table, training/system design, evaluation; slides | Rehearse demo together |

**Proposed change (2026-10-10, Manish; to agree with Arpita):** S1 moves into the core because the single-step auditor cannot be used on real notebooks. Week 2 (A): environment, tools, teacher trajectories, data stand-in ✔; prompted multi-turn baseline on Kaggle. Week 3: multi-turn SFT on the teacher trajectories (rejection sampling from the SFT model if time), run on the 30 audited notebooks (code-only where they cannot run). Week 4: GRPO with the per-call cost; fundamental family and `PUBLICATION_LAG` move from week 2 to week 4. B: multi-turn support in the training pipeline moves from week 4 to week 3.

**Fallbacks**
- Behind at end of week 3 → stretch goals shrink; protect core auditor results first. Fundamental family drops to 1 template and `RESTATED_DATA` is dropped; the pipeline experiment stays (it is what joins the two agents).
- GRPO on 4B too slow or unstable on Kaggle → GRPO on Qwen3-1.7B, or keep SFT + rejection sampling.
- S1 multi-turn GRPO unstable → keep rejection-sampling SFT version.
- Extractor GRPO weak → keep extractor at SFT.

---

## 12. Presentation plan (non-finance friendly)

- **Hook:** a "too good to be true" strategy. "Would you invest?"
- **Analogies:** look-ahead = seeing the answer key; publication lag = betting on a match after reading the score in tomorrow's paper; survivorship = interviewing only successful alumni; no costs = road trip budget without fuel; overfitting = picking the lucky coin-flip streak; leakage = studying the exact test questions (familiar to engineering students from ML).
- **Visuals:** money curve (e.g., "₹1 lakh becomes ₹8 lakh… actually ₹1.05 lakh") collapsing one fix at a time; spell-checker-style red underline on the faulty line; time-axis arrow for look-ahead; trust grade A–F.
- **Interactive:** "spot the cheater" vote between two strategies; base vs. fine-tuned on the same code.
- **Extractor:** questions about familiar companies; click a number → highlighted source sentence; base model's unsupported number vs. fine-tuned model's citation.
- **Pipeline:** one flow on screen: filing → extracted numbers (with dates) → a value strategy → audit report; flip the data timing to the filing date and watch the money curve collapse.
- **Opening evidence slide:** "~70% of popular public backtest notebooks we audited have at least one major flaw," with library-defaults finding and caveats.

---

## 13. Related work (must cite)

**Closest prior work (position against these)**
- *Can LLMs Catch a Rigged Backtest? A Clean-Control Calibration Benchmark* (arXiv, Sept 2026): 96 paired flawed/clean backtests; prompted LLMs produce many false alarms on clean controls. We adopt matched clean controls and contribute a trained small model with executed diagnostics.
- *AQuA: Recursively Self-Improving Quantitative Trading Research Agents* (arXiv, Aug 2026): a reviewer agent approved a leaking feature by reasoning about intent instead of the data actually touched. This motivates executed diagnostics.
- `lookahead-audit` (GitHub, lllyp78): a reusable Codex agent skill plus scripts that audit look-ahead and leakage with a static scan and **truncation experiments** (re-running on data cut at different end dates). Closest to our "run experiments, don't just read" idea; differs in being a prompt-based skill for look-ahead only, with no trained model and no evaluation. Cite it and do not claim executed diagnostics alone as new.
- Gençay, *What Survives Honest Evaluation? Leakage-Safe, Search-Aware Assessment of LLM-Driven Trading Strategy Discovery* (arXiv 2608.27734, 2026): prevents look-ahead by construction (registry-validated tools) and deflates for search; prevention, complementary to auditing.
- Terminology note: much "LLM look-ahead bias" work concerns model memorization of future outcomes, not code-level backtest bias: e.g. Gao, Jiang & Yan, *Detecting Lookahead Bias in LLM Forecasts*; *Look-Ahead-Bench: a Standardized Benchmark of Look-ahead Bias in Point-in-Time LLMs for Finance* (arXiv 2601.13770, Jan 2026). State the distinction.

**Backtest methodology**
- Bailey, Borwein, López de Prado & Zhu, *The Probability of Backtest Overfitting* (2017)
- Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014)
- López de Prado, *Advances in Financial Machine Learning* (2018): purging, embargo, leakage
- Harvey, Liu & Zhu, *…and the Cross-Section of Expected Returns* (2016)
- Hou, Xue & Zhang, *Replicating Anomalies* (2020)
- Wiecki et al., *All That Glitters Is Not Gold* (2016)
- White, *A Reality Check for Data Snooping* (2000)

**Point-in-time fundamental data**
- Fama & French, *The Cross-Section of Expected Stock Returns* (1992) and *Common Risk Factors in the Returns on Stocks and Bonds* (1993): accounting data used with a lag (fiscal year t from June of t+1)
- Novy-Marx, *The Other Side of Value: The Gross Profitability Premium* (2013): quality template
- Chen & Zimmermann, *Open Source Cross-Sectional Asset Pricing* (2022): replication conventions, publication lags
- Point-in-time vs restated databases (e.g. Compustat Point-in-Time): why first-reported values matter

**Trading costs**
- Ardia, Guidotti & Kroencke, *Efficient Estimation of Bid–Ask Spreads from Open, High, Low, and Close Prices* (JFE, 2024): EDGE estimator
- Corwin & Schultz, *A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices* (2012)
- Novy-Marx & Velikov, *A Taxonomy of Anomalies and Their Trading Costs* (2016)
- Chen & Velikov, *Zeroing in on the Expected Returns of Anomalies* (2023)
- Frazzini, Israel & Moskowitz, *Trading Costs* (2018)
- Almgren, Thum, Hauptmann & Li, *Direct Estimation of Equity Market Impact* (2005)

**Bug detection, agents, training**
- Allamanis et al., *Self-Supervised Bug Detection and Repair* (BugLab, 2021)
- Chen et al., *Teaching Large Language Models to Self-Debug* (2023)
- Yao et al., *ReAct* (2023)
- Shao et al., *DeepSeekMath* (GRPO, 2024); DeepSeek-AI, *DeepSeek-R1* (2025)
- Dettmers et al., *QLoRA* (2023)

**Financial extraction and grounding**
- Loukas et al., *FiNER* (2022); *FinTagging* (2025); *XBRL Agent* (2024)
- Chen et al., *FinQA* (2021); Zhu et al., *TAT-QA* (2021); Islam et al., *FinanceBench* (2023)
- Gao et al., *Enabling LLMs to Generate Text with Citations* (ALCE, 2023)
- `filing-extraction-benchmark` (GitHub, JAYANSHUBADLANI): 144 10-Ks from 24 companies, 9 fields, inline-XBRL tags stripped and companyfacts used as label-free ground truth; regex rules vs a prompted model (~93% for the model, ~86% for rules). Same evaluation idea as our extractor; no citations, dates or fine-tuning. Cite it; our extractor's novelty is citations + dates + small fine-tuned model + the pipeline.
- *Lessons from Training Grounded LLMs with Verifiable Rewards* (arXiv 2506.15522, 2025): RL with verifiable rewards for grounded generation; related to our citation reward.

---

## 14. Repository structure

```
quant-auditor/
├── context.md                 # this file
├── data/
│   ├── backtest_notebook_audit.csv   # held-out real-world labels
│   ├── xbrl/                  # companyfacts pulls
│   ├── fees/                  # versioned fee schedules with effective dates + source links
│   ├── factors/               # Fama-French daily factors + manifest (scripts/download_ff_factors.py)
│   ├── fundamentals/          # point-in-time fundamentals table (XBRL and extractor builds)
│   ├── cache/                 # downloaded prices (gitignored; shared as a Kaggle Dataset)
│   └── filings/               # raw + cleaned filings
├── auditor/
│   ├── templates/             # strategy templates (code + engine twin), incl. fundamental family
│   ├── inject/                # bug injection + clean controls
│   ├── diagnostics/           # shift, cost, fill-lag, purge, universe, split
│   ├── costs/                 # break-even, spread estimators (EDGE, Corwin–Schultz), fees, impact
│   ├── validator/             # deterministic stats (walk-forward, deflated Sharpe, factors)
│   ├── sandbox/               # isolated runner for untrusted notebook code
│   ├── env/                   # multi-turn audit environment (S1)
│   ├── tests/                 # A's diagnostics test suite on flawed/clean pairs
│   └── verification/          # B's known-answer tests for A's diagnostics (hand-computed)
├── extractor/
│   ├── build_dataset/
│   └── checks/                # unit/scale, span verification, accounting identities
├── strategy_gen/              # JSON DSL + engine + generator (S3)
├── pipeline/                  # filing → extractor → fundamentals → strategies → auditor; error-propagation experiment
├── scripts/                   # one-off data jobs (e.g. download_prices.py)
├── schemas/                   # versioned JSON Schemas for constrained decoding (auditor_v3, extractor_v2)
├── training/                  # shared SFT + GRPO pipelines, configs, runs.md
├── kaggle/                    # config-driven training/eval notebooks (run on either account)
├── eval/                      # metrics, baselines, ablations
├── demo/                      # app
└── report/
```

---

## 15. Rules for working with AI coding assistants

1. **Distrust generated code that touches time.** This project is about subtle temporal bugs; our own pipeline can have them too, including the cost model (rolling estimates must be lagged). Every diagnostic, split and cost estimate must have a test with a known answer.
2. **Never let an LLM produce reported numbers.** Numbers come from the validator or cited text.
3. **Respect the shared contracts** (section 6). Changing a schema requires telling the other person and updating this file.
4. **Fundamental data is used from `available_from` only**, never from `period_end`; first-reported values unless a restatement is the point of the test.
5. **Keep splits clean:** by template (auditor), by company/time (extractor). Never touch the 30 audited notebooks during training.
6. **Log every training run** (config, data version, seed, metrics) in `training/runs.md`.
7. **Prefer simple, deterministic code** for anything evaluated; save cleverness for the agent.
8. **Cross-verification:** no component is used for training or reported results until the other person's known-answer tests pass. Don't let an AI assistant edit the other person's tests (e.g., B's tests in `auditor/verification/`).
9. **Kaggle-ready by default:** every training or eval script must run from `config.yaml`, checkpoint regularly, and resume after a session ends.

---

## 16. Open decisions

- [x] Base model and fallback → `Qwen/Qwen3-4B-Instruct-2507` / `Qwen/Qwen3-1.7B`; Qwen3.5-4B rejected (section 8)
- [x] Kaggle GPU quota and GPU type → 30 h/week/account, design for 9-h sessions, T4 x2 only (section 8)
- [ ] Time one SFT and one GRPO step on Kaggle in week 1, to size runs to the weekly quota (protocol in section 8; **B owns**)
- [x] Concept list for the extractor → 22 concepts, 10-K/10-Q only (section 7.1)
- [x] Number of strategy templates and injected pairs per bug type → 18 templates (16 + 2 fundamental), ~250/30/50 pairs per type (section 5.1)
- [x] Cost model for diagnostics → break-even headline, point-in-time EDGE spreads, dated fee table, impact as capacity only, interval-based severity (section 5.2)
- [x] Contract v2 → approved by B (auditor cost fields; extractor period dates + label, value as printed with scale multiplier)
- [x] Problem statement → one pipeline: extractor → point-in-time fundamentals → strategies → auditor (section 1)
- [ ] Review drafts 6.1 (diagnostics interface), 6.2 (`config.yaml`), 6.3 (naming) and mark them decided (Arpita)
- [ ] Extractor contract v3 (`filing` block attached from EDGAR metadata) and the fundamentals table schema (section 6; Arpita reviews)
- [ ] Add `RESTATED_DATA` as a 10th flaw type? (decide in week 2, once the fundamentals table shows how often restatements occur)
- [x] Walk-forward ML template → built 2026-10-07; the missing purge still has no measurable effect (section 5.4)
- [x] `IN_SAMPLE_REPORT` severity → expected selection inflation (deflated Sharpe ratio's SR0), 2026-10-07
- [x] Look-ahead severity → keep the measured severity (true fix, same one-sided 0.1/0.5 Sharpe rule as the other flaws), 2026-10-09
- [x] Fama–French factor file downloaded and committed (`data/factors/`, data to 2026-08-31), 2026-10-09
- [x] How real notebooks get their data inside the sandbox → a data stand-in for yfinance/pandas-datareader served from local files (section 6.5), 2026-10-10
- [ ] Multi-turn output format (`schemas/auditor_v4_draft.json`) and the timeline change in section 11 (A proposes, B reviews)
- [x] How the auditor uses diagnostics → **multi-turn** (decided 2026-10-09): the model starts from the code and calls diagnostics as tools; prompts with all diagnostics precomputed let an evidence-only rule reach 90% with 0 false alarms, and real notebooks cannot run knob-based diagnostics. Principle: the tools must work on any code, so training and real use go through the same tools. Plan for the environment and the timeline change: to be agreed with Arpita
- [ ] Check whether the rigged-backtest benchmark's 96 items are released; if so, add them as an external auditor test set (section 9)
- [ ] Confirm extractor split counts and cutoff year (section 7)
- [ ] Include or exclude financial companies (banks, insurers) from the ~250: most of the 22 concepts don't apply to them, and factor research usually excludes them from value/quality strategies (B decides; exclusion recommended)
- [ ] Token-length check on ~20 filings to confirm the 4K chunk limit (B)

### Decision log

| Date | Decision |
|---|---|
| 2026-10-04 | Base model Qwen3-4B-Instruct-2507, fallback Qwen3-1.7B; Qwen3.5-4B rejected (no vLLM rollouts for GRPO in Unsloth; open TRL + vLLM bug; T4/fp16 issues) |
| 2026-10-04 | Kaggle: T4 x2 only (P100 unsupported by vLLM/Unsloth); plan 30 GPU-h/week/account; 9-h session design |
| 2026-10-04 | Extractor: 22 concepts, 10-K/10-Q only (8-K dropped) |
| 2026-10-04 | Auditor data: 16 templates in 4 families, two code styles, balanced test set, ~10% double-bug items |
| 2026-10-04 | Costs (revised same day): flat base-case table removed (unsourced, LLM-produced numbers); replaced by four-layer cost model in 5.2 with verification tests; severity based on a cost range, not a point |
| 2026-10-04 | Asset scope: US stocks and ETFs from yfinance, daily bars only; fee table limited to broker commission, SEC Section 31 and FINRA TAF |
| 2026-10-04 | Contract v2 proposed: `evidence.cost_model`, plus `break_even_bps`, `cost_range_bps`, `annual_turnover` for cost findings |
| 2026-10-04 | Contract v2 approved by A and B. Extractor schema: `value` as printed + `scale` multiplier, `period_start`/`period_end` (authoritative) + derived `period_label`; match rule exact at printed precision |
| 2026-10-04 | 8-K drop confirmed by B. B runs the week-1 timing benchmark |
| 2026-10-04 | Extractor data: ~250 companies, split by company and time; 4K-token chunks, one statement/table per chunk with headers repeated |
| 2026-10-04 | Drafts added for review: diagnostics interface (6.1), `config.yaml` (6.2), naming (6.3) |
| 2026-10-04 | A: 6.1 conventions made precise and implemented (`auditor/types.py`, `metrics.py`, `contracts.py`); 6.2 config loader with validation (`training/config.py`); `schemas/auditor_v2.json`. Proposed in PR `a/interface`, pending B's review |
| 2026-10-04 | Engine (`auditor/engine.py`): one engine for every template; fills `same_close` / `next_open` / `next_close`; weights drift between rebalances; costs paid from cash; turnover denominator = previous close's equity |
| 2026-10-06 | Templates: two forms from one source (rendered notebook code + engine twin), comment-free slots, rebalance on change with a 0.10 drift band; clean cross-sectional universes are ETFs; ML `FULL_SAMPLE_FIT` example = full-sample trend fit (scaler rejected: no effect) |
| 2026-10-06 | Real-price effect sizes measured (section 5.3): timing and cost flaws are immaterial on slow templates; week 2 adds fast/high-turnover templates, a walk-forward ML template and effect-based severity in bug injection |
| 2026-10-06 | **Reframed as one pipeline**: extractor → point-in-time fundamentals → strategies → auditor. Added `PUBLICATION_LAG` (+ optional `RESTATED_DATA`), a fundamental template family, the fundamentals table, extractor contract v3 proposal and the pipeline error-propagation experiment; S3 reduced to make room. Team names: A = Manish, B = Arpita |
| 2026-10-06 | Prior-work check: novelty stands but is scoped to (1) a trained auditor that chooses and interprets executed diagnostics, evaluated at scale on clean controls, (2) materiality-based severity, (3) the pipeline (`PUBLICATION_LAG`, error propagation). Executed diagnostics alone and XBRL-scored extraction are not claimed as new; related work added to section 13 |
| 2026-10-06 | Cost model Layer 2 revised: daily-bar spread estimators overstate liquid-asset spreads ~20–40× (data limitation, matches literature). Use EDGE on 1-minute bars (Alpaca, 2016+) and volatility-over-volume (Fong–Holden–Tobek) for every year, with VoV's error measured against 1-minute EDGE; backtest periods not restricted. No WRDS/TAQ access |
| 2026-10-07 | Spread model v1 implemented: 1-minute EDGE (2016+) + VoV calibrated on 2016–2018 (scale 4.712, out-of-time x1.58, 70% within 2x); range from the two estimates or x0.5–2; sensitivity: 10% of strategies change severity at x0.5/x2, only near break-even. Independent review: no look-ahead; fixed cache key, zero-volume gaps, half-day sessions |
| 2026-10-07 | Cost model Layer 3 implemented: fee table `fees-v2026.10` (SEC Section 31, FINRA TAF, IBKR Pro Fixed) with dated official sources, applied by trade date; share counts from traded (unadjusted) prices; default account $100,000. Fees (~0.7–4 bps/side) exceed spreads; with fees, 3% of strategies change severity at spread x0.5/x2 (reversal only). Independent review: sources confirmed; fixed missing-date/NaN handling and splits after the download window |
| 2026-10-07 | Step 5 (bug injection) built: 3 new templates (short-term reversal, z-score reversion, walk-forward ML; 11 total), parameter search + `oos_start` knob for `IN_SAMPLE_REPORT`, `lookahead` knob with per-template forms, 3 missing-cost forms, reported period; matched pairs with one-detail check and line labels; severity from measured effects (one-sided, 0.1/0.5 Sharpe, 2/5 pp accuracy; break-even ≤ 0 → low); low-effect pairs kept as low; `LARGE_CAPS_2005` used as a clean stock universe and as the hindsight control. Pilot 1,135 pairs on real prices. Two independent reviews: fixed no-effect look-ahead forms, tied rankings, a two-detail cost form, the stock-list shortcut, direction-blind severity, generator resume |
| 2026-10-07 | Step 6 (part): diagnostics implemented on the step-5 fixes, plus `truncation_test`; labels computed through the diagnostics (evidence reproduces them); every item carries all applicable diagnostics; `IN_SAMPLE_REPORT` severity = expected selection inflation (option B); contract v3 (truncation_test, `z` in evidence, `"as_written"` cost model; agreed with Arpita); spread fill for new listings; fee function vectorised (identical fees, ~4x faster). Independent review: fixed momentum look-ahead that was not one (SKIP=1), label leaks in the evidence (cost-model strings, search fields only on flawed items, missing realistic cost for late listings), JSON safety, generator hash |
| 2026-10-09 | Week-1 leftovers done: statistical validator (PSR, DSR, minimum track record, yearly/in-out-of-sample stats, anchored walk-forward re-optimisation, Fama–French 5 + momentum regression with Newey–West), sandbox (network/PID namespace, rlimits, timeout, JSON outputs, notebook conversion) and cost model Layer 4 (square-root impact as capacity, Y = 1 with band 0.5–2). Two independent reviews: fixed tz-aware outputs, a result file the notebook could corrupt, orphan processes, magics vs continuation lines, warm-up days in the in-sample Sharpe, DSR on unsearched reports (now `dsr_conservative`), blanking of impact after zero-volume days; walk-forward tests made sensitive to look-ahead |
| 2026-10-09 | `LOOKAHEAD_SHIFT` severity stays measured (flawed vs true fix, one-sided 0.1/0.5 Sharpe), not "high" for every look-ahead: a look-ahead that barely moves the result is labelled low, like any other flaw. The evidence (truncation test) shows that future data are used; the auditor must infer how much from the shift test and the code |
| 2026-10-09 | Fama–French 5 + momentum daily factors committed (`data/factors/`, to 2026-08-31, SHA-256 in the manifest); factor regression checked on ETFs (SPY beta 0.98, R² 0.996). Git: Manish works on one branch, `a/dev`, with descriptive commits |
| 2026-10-09 | Auditor SFT data `sft-v1` built: split by template (test: `rsi_reversion`, `low_vol`, `vol_target`, `ml_random_forest`), val by pair hash, balanced test; prompt = numbered code + result + diagnostics in fixed order; target = contract v3 with templated explanations and a fixed trust-grade rule; scoring and baselines (evidence-only rule 90% / 0 false alarms on test). Independent review: fixed a critical leak (diagnostic order gave away the label), stale-cell reuse, scoring that could be gamed, localization of multi-slot flaws. Evidence-only baseline corrected (76% → 88% on the pilot) |
| 2026-10-09 | The auditor becomes multi-turn (S1 moves into the core): it reads the code and calls diagnostics as tools, which must work on arbitrary notebook code, not only on template knobs. Reason: with every diagnostic precomputed, a rule that never reads the code gets 90% of test verdicts with 0 false alarms, and the intended use (real notebooks) has no knobs. `sft-v1` stays as the single-step ablation |
| 2026-10-10 | Multi-turn environment built (section 6.5): tools that work on any code (truncation, patch-and-run with a paired Sharpe test, positions through our engine with a realistic cost), a market-data stand-in for real notebooks, code-only mode, scripted teacher, reward with a per-call cost and a grounding penalty; teacher trajectories `traj-v1` (656/82); feasibility on 105 real notebooks: 9 run as they are, ~20 more with fetched data or adapters, the rest platform-only or private code, so the auditor must also audit by reading. Proposed output format v4 (draft) and a timeline change (S1 into the core), to agree with Arpita |
| 2026-10-10 | Whole-repo review (three independent reviewers) and fixes: 104 random-forest test pairs reused from the pilot did not reproduce with today's scikit-learn (cells regenerated, `sft-v1` rebuilt, cells without a data version refused, all other 2,818 pairs re-run and identical); negative break-even "high" in the sensitivity table (rule moved into `cost_severity`, table regenerated); weights are end-of-day positions (factor excess return and in-sample start shifted a day; validator v2 also skips warm-up days); Sharpe of constant returns; fee table end date; flat cost names; pairs whose flawed run never trades rejected; `pandas>=2.2`; tool, data stand-in and environment robustness (empty or time-zoned series, `period` under a cut, argument checks, tool errors, a notebook plot written next to our code) |
| 2026-11-10 | **Real-notebook labels final; per-type scoring; runs on the 92 set up.** Labels (`data/real/audited_v2.csv`: 92 new, 54 simulate P&L, 41 flawed on the three strict columns; `data/real/audited29_recheck.csv`: the 29 again; one labeller, Manish; 20 double-label slots unfilled, so no inter-labeller agreement): a scripted consistency check against the guide and the code flagged 6 labels (zipline costs with `set_commission` commented out, pybroker without `fee_mode`, an undefined commission constant, two full-sample hedge-ratio/z-score fits); 4 were changed by the labeller, 2 kept. Recheck vs first audit: costs 26/26 same, fill 24/25 (only one changed: the fill-definition hypothesis explains little of the models' fill false positives), leakage 24/29 (5 now unclear). `merge_labels.py`: n.a. accepted in every flaw column (= not present), missing evidence only a warning. **New scorer `scripts/real_table.py`** (`report/tables/real_v2.md`): per flaw type precision / recall / F1 (all types now labelled), micro F1 with bootstrap CIs, paired differences vs GRPO v6. On the 29 with the new labels: Claude micro F1 64% [51, 75] (precision 89%), rules 43%, **GRPO v6 41% [28, 54] (precision 43%)**, untrained 39%; GRPO v6 minus Claude -23 pts [-39, -6]: on real code our model flags too much. The "any flaw" agreement favours over-flagging (GRPO v6 93%) and is not the headline metric. For the 92: rebuilt as code-only notebooks from the labelled pages (`real2/`, identical code to what was labelled; one notebook differs by trailing blank lines after re-stripping), added to `qa-auditor-baseline` (md5 95d9484e); evaluation notebook `ONLY_REAL2` switch (runs untrained + adapter + rules on the 92, skips the rest), frontier `RUN["real2"]` |
| 2026-11-03 | **Extractor evaluated and pipeline experiment run** (outside this chat; recorded here, not independently checked). Extractor (`runs/kaggle-extractor-eval-new/scores_local.json`): fine-tuned value recall 97% / precision 94% / hallucination 0.1-0.2% on test_main (144 filings, new companies) and test_known_company (1,112), vs base 12-21% / 6-11% / 43-45%; on the pipeline set (1,941 filings) 96% / 92% / 0.6%. Pipeline (`report/tables/pipeline_v1.md`, `runs/pipeline/v1/`, code `pipeline/`, `scripts/run_pipeline.py`, `scripts/run_pipeline_audit.py`, `extractor/build_pipeline_set.py`): 29 companies the extractor never trained on, annual quality_roe / profitability, 2013-2025, 20 settings each, compared with the same setting on the gold table. Extractor table: 2.4% of the facts the strategies read wrong, mean abs change in Sharpe 0.069 [0.047, 0.09], 45% of runs off by more than 0.1, holdings distance 0.049; XBRL company facts: 1.0% wrong, 0.094 [0.071, 0.116], 38%, holdings distance 0.308 (likely later restatements vs as-filed values); injected errors 1% -> 50%: abs change in Sharpe 0.013 -> 0.144, share > 0.1 0% -> 47%. Audit on extracted data (`report/tables/pipeline_audit_v1.md`): PUBLICATION_LAG severity same as gold in 40/40 pairs, truncation fires on 100% of flawed and 0% of controls |
| 2026-11-02 | **GRPO v6 evaluated (final model; traj-v6 SFT + 54 GRPO steps; `runs/kaggle-grpo-v6-eval/`, RUN_BASE True; training log `runs/kaggle-grpo-v6/`).** Held-out templates with tools: accuracy 89% [83, 94], false alarms 6%, detection 83%, macro F1 81%, reward +1.08 [+0.92, +1.23]; no significant difference from GRPO v5 (+0.08 reward) or Claude Sonnet 5.5 (-0.04 reward [-0.22, +0.14]; accuracy -6 pts [-13, 0]). Code only: 83%, false alarms 18%, reward +0.90 (v5 +1.01, Claude +1.09, rules +1.34; differences to v5 and Claude not significant, rules significantly better). Untrained model on the v6 prompt and tools: 50% with tools (100% false alarms), 54% code only. **Pipeline (held-out profitability template):** with tools 96% [90, 100] accuracy, 0% false alarms, reward +1.32 (v5 84%, +1.01; Claude strict 72%, survivorship flags); code only 97%. **PUBLICATION_LAG, all 20 held-out pairs:** 14/20 with tools, 18/20 code only, 0-5% false alarms (v5 0/6; untrained 0/20; Claude 19/20 and 20/20; rules 20/20). Misses are the plain `period_end` dating: with tools 2/8 (code only 6/8) vs `period_end + 30 days` 12/12 in both modes, as seen in the GRPO rollouts (training: plain period_end 3/20 with tools). 29 real notebooks (first-audit labels): agreement 72%, flags 27 notebooks for a reference 21, costs recall 47%; the **untrained model scores 75%** on the same labels, so these 29 with the first audit's labels cannot separate any of the models: the new labels decide the real-code result. Decision: v6 is the last training round (further fixes would be fitted to the test set); report the plain-period_end weakness |
| 2026-10-29 | **Real-notebook labelling pack built** (`data/real/labelling/`, `scripts/build_labelling_pack.py`, `scripts/merge_labels.py`, guide `data/real/labelling_guide.md`, tests `auditor/tests/test_labelling.py`). 92 new notebooks: the 103 unaudited backtest-like notebooks of the feasibility census minus 11 copies (a Quantopian dataset-demo template filled in for 8 datasets, two re-posts of one Markowitz study, a second copy of audited lesson 6; `skipped.csv`); 10 others share code with a sibling and are flagged, not dropped. Each has a page with the code as the auditor sees it (same line numbers), markdown and saved text outputs. Labels: every flaw type yes/no/unclear (n.a. where it cannot apply), costs present/missing/n.a., simulates_pnl, evidence lines, minutes; drop-down sheets per labeller; 20 notebooks (spread over repositories) labelled by both, independently, for Cohen's kappa before settling; 36 each otherwise. **Definition fix found while writing the guide:** the taxonomy (templates, system prompt) calls `weights.shift(1) * close-to-close return` a same-bar fill (the trade is at the close the signal was computed from); the first audit labelled such pandas notebooks "no", so some of the models' fill flags scored as false positives on the 29 may be right. Hence the 29 are re-labelled under the guide as a "recheck" set (14-15 each, blind to model answers and to the old labels) and compared with the first audit (`recheck_vs_first.json`); the two label sets are not mixed. Library defaults in the guide checked in the cloned sources (backtesting.py/backtrader/pybroker next bar and no costs; fastquant `set_coc(True)` and commission 0; vectorbt fills at the bar's close, fees 0; zipline per-share commission and slippage). Load: ~56 new + ~15 recheck notebooks per person at ~8 min |
| 2026-10-29 | **Round v6 prepared: the pipeline flaw.** Cause of GRPO v5's 0/6: 16 of 822 training episodes were PUBLICATION_LAG, one template, one way of writing it (the teacher's notes were already right). (1) `fund-v2`: 30 PUBLICATION_LAG + 15 LOOKAHEAD_SHIFT pairs on the training fundamental template `quality_roe` (seeds after fund-v1's, `--start-index 20`), 0 rejected, 0 check errors, truncation catches 29/30 and 15/15; the lag written four ways (v6 training only, `MORE_LAG_FORMS`: `+ pd.offsets.MonthEnd(1)`, `+ pd.offsets.BDay(15)`, plus period_end and +30 days); the held-out test pairs (fund-v1, profitability) are unchanged. Reading notes for the new forms ("...although a 10-Q is filed up to 45 days..."). (2) Teacher v6: a PUBLICATION_LAG finding from the truncation test names its cause ("...which comes from the fundamentals dating (line n): each fact is dated by the end of the period it describes, so it enters the strategy before it was filed") instead of the look-ahead wording. (3) `traj-v6`: traj-v5 plus `--cell-pairs quality_roe:PUBLICATION_LAG=40/3 quality_roe:LOOKAHEAD_SHIFT=20/2`: 910 train / 108 val episodes, 0 failed, all grounded, verdicts and types match labels, 600/600 truncation calls with `start`, max 10.1K chars; PUBLICATION_LAG 40 train pairs (was 8). (4) Bundles: `qa-auditor-traj-data` (traj-v6) and `qa-auditor-baseline` v6 (test items byte-identical, 4,662 train items for GRPO incl. fund-v2); evaluation and frontier notebooks add `fund_pl_tools` / `fund_pl_code_only`: all 20 held-out PUBLICATION_LAG pairs (40 episodes per mode), in `results_table.py` too; rules get 40/40 there (keyword `period_end`). Note for the paper: this round was motivated by a test result; the test template stays held out and untouched. Plan: SFT on traj-v6 from the base model (~3 h), GRPO 7 h, evaluation ~3.5 h |
| 2026-10-28 | **GRPO v5 evaluated (traj-v5 SFT + 34 GRPO steps; v5 bundle, RUN_BASE False; `runs/kaggle-grpo-v2-eval/`, training log `runs/kaggle-grpo-v2/`).** Held-out templates with tools: accuracy **89%** [82, 94], false alarms **7%**, detection 85%, macro F1 72%, reward **+1.00** [+0.80, +1.17]; vs GRPO run 2 +13 pts accuracy [+5, +21], -15 pts false alarms, +0.37 reward (note: run 2 was evaluated before truncation `start`, so part of the gain is the tool change); vs Claude Sonnet 5.5 -6 pts accuracy [-14, 0], reward -0.12 [-0.34, +0.07] (not significant). Code only: 86% [78, 93], false alarms 11%, detection 83%, reward +1.01 (Claude +1.09, rules +1.34; difference to Claude not significant). 29 real notebooks: 29/29 answered, agreement 79% (GRPO run 2 78%, Claude 72%, rules 52%), but costs recall 53% (precision 90%), fill recall 33% with 61% false positives, leakage recall 67% with 36% false positives. **Pipeline flaw not learned: PUBLICATION_LAG recall 0/6 with tools and code only** on the held-out profitability template. The truncation test caught every flawed item (decisions change from the first month end after the cut) and no control, but the model answered clean (4) or LOOKAHEAD_SHIFT (2); reading code only, it describes `period_end + 30 days` as "after the market could trade on that knowledge: ok". Cause: 8 PUBLICATION_LAG train pairs per split cell (16 episodes of 822) on one template. Training log: start already strong (step 0 accuracy 91%, reward +1.20), reward +0.94 (first 12 steps) -> +1.07 (last 12), many steps with 4-12 trained episodes (flat groups) |
| 2026-10-28 | **Same-bar-fill look: not an advantage of our model.** (1) Every SAME_BAR_FILL in the test sets is labelled low severity (slow templates: Sharpe change -0.10 to +0.13, often the next-bar fill is better). Claude, with tools, ran positions_test on 10 of 12 and saw e.g. 0.815 vs 0.849 or 0.354 vs 0.351, then left the fill out (4 of its 8 misses still say "flawed" for costs; held-out templates 4/12 found with tools, 5/12 code only; fundamental 1/10 and 5/10): it treats an immaterial fill as no finding, while our protocol reports it as low. GRPO run 2 11/12 and 8/12, rules 12/12 (a surface pattern). So the synthetic gap is a reporting convention (report immaterial flaws or not), not detection. (2) 29 real notebooks, fill against the hand audit: Claude TP 2, FN 4, FP 2 (precision 0.50, recall 0.33, F1 0.40); GRPO run 2 TP 4, FN 1, FP 11 (0.27, 0.80, F1 0.40); SFT round 3 F1 0.44; rules 0. Same F1: GRPO flags fills liberally, Claude conservatively. Claim withdrawn; the test sets have no medium/high same-bar fill (needs fast templates) |
| 2026-10-28 | **Rule-based floor: fixed rules on the code, no model** (`auditor/env/rules.py`, `scripts/run_agent.py --policy rules`, tests `auditor/tests/test_rules.py`, runs `runs/rules/rules_*`). One or two text checks per flaw type, written from the system prompt's flaw definitions without reading `auditor/templates/`: no cost term / cost zero or unused / library call without its cost argument; the lag between signal and close-to-close return followed through assignments (0 = look-ahead, 1 = same-bar fill) and `trade_on_close` on an unlagged signal; negative shifts, back-fills and centred windows outside labels; forward labels with a train split that has no gap; shuffled splits; fits and whole-series statistics not restricted to a training window; hand-picked lists of today's winners or a universe picked on full-period returns; a parameter search with no restricted search data and later report; fundamentals dated from the period end. Answers code only: severity "unknown", evidence 0, one submit_audit, no tools. Developed on the train templates' items only (4,584: 100% accuracy, 0 false alarms at the end, which says the injected flaws are textual), then run once on the test items. **Held-out templates, code only (same 108 episodes, items 1acc9bd9): accuracy 95% [91, 99], false alarms 0% [0, 0], detection 91% [81, 98], macro F1 0.91, line 100%, reward +1.34**; the only misses are 5 of 6 FULL_SAMPLE_FIT on `vol_target` (a full-sample z-score of volatility, skipped because the rule leaves statistics of returns/volatility alone to spare report lines); recall 100% on every other type. Paired, rules minus GRPO run 2: accuracy +15 pts [+9, +21], detection +24 pts [+13, +35], reward +0.38 [+0.23, +0.53]; rules minus Claude Sonnet 5.5: accuracy +1 pt [-6, +7] (a tie), false alarms -6 pts [-11, 0], detection -4 pts [-15, +6], reward +0.25 [+0.10, +0.42] (line accuracy and no wrong types). Fundamental held-out template (profitability, 68 episodes, a6d5015c): 100% accuracy, 0 false alarms (Claude: 56% strict / 97% without survivorship findings). **29 hand-audited notebooks: agreement 52% (Claude 72%, GRPO 78%), costs recall 53% / precision 69%, fill recall 0% (0 of 6), leakage recall 100% (3 of 3) with 23% false positives**: the rules do not transfer to real code (library fills, other idioms). Reading: on the generated test templates a fixed rule matches the frontier model code only, so these benchmarks mostly measure pattern-reading; the real-notebook result and tool use (severity) are where learned auditors must show value. The paper must report this floor. Built and run locally (Python 3.12, pytest 8.3) instead of the cloud workspace, which this session did not have |
| 2026-10-27 | **Frontier reference: Claude Sonnet 5.5, prompted, same tools and prompt** (Kaggle model proxy, `runs/kaggle-frontier/`, v5 bundle). Held-out templates: with tools accuracy 95% [92, 99], false alarms 2%, detection 93%, reward +1.12 (GRPO run 2: 76%, 22%, 76%, +0.64); code only 94%, 6%, 94%, +1.09 (GRPO 81%, 6%, 67%, +0.96; reward difference not significant). Its one weak type is SAME_BAR_FILL (recall 33% tools / 42% code only; GRPO 92% / 67%; fundamental items 10% / 50%). 29 real notebooks: agreement 72% (GRPO 78%, a tie at n=29), costs precision 100%, fill recall 33% (GRPO 80%, but GRPO's fill false positives 50% vs 9%). Fundamental items (profitability, 68 episodes/mode): PUBLICATION_LAG 6/6 in both modes; strict scoring gives 50% / 88% false alarms, **all of them HINDSIGHT_UNIVERSE findings on the company list, which are correct**: the fundamentals table's companies were chosen for continuous 2011-2025 prices (survivors), a bias both items share and the labels leave out (the teacher's note "not chosen on later returns" is true but incomplete). `results_table.py` adds `fund_*_nosurv` rows (survivorship findings not counted: Claude 93% / 97% accuracy, 0% false alarms) and a grounded column. **Grounding is not a fair advantage claim**: Claude's "ungrounded" numbers are rounded or derived tool numbers (0.49 = 1.27 - 0.78, 1738% from 1738.2%) and filing-deadline knowledge (10-Q 40-45 days), not inventions; the check is exact string matching, which our models pass by copying numbers verbatim. Decisions: SFT v5 continues as built (same convention as the large-cap controls); report fundamental results both ways and state the survivorship limitation; a tolerance-based grounding check is future work |
| 2026-10-27 | **Improvement round v5 prepared (teacher v5, `traj-v5`, pipeline flaw trained).** (1) `truncation_test` takes an optional `start` (the report start): series are restricted to dates from it and the cuts fall after it, so changes caused by warm-up before the reported period (the main source of GRPO's false alarms, e.g. low_vol 1767665745: 2012/2015 cut changes vanish with `start=2017-01-01`) are no longer shown; an invalid date returns status "invalid". (2) `PUBLICATION_LAG` joins the contract (`FLAW_TO_DIAGNOSTIC` -> truncation_test, schema enums v3 and v4 draft, system prompt), with `pit_date` in the teacher's places, checklist and truncation slots; the fundamental family's `profitability` is held out for test (`quality_roe` trains). (3) Teacher v5: when the code has a report start, the first call is `truncation_test` with `start`. `traj-v5`: 822 train / 102 val episodes (86 / 10 fundamental, 8 PUBLICATION_LAG pairs per split cell); 924/924 verdict lines match the labels, all grounded, 546/546 runnable truncation calls carry `start`, leak audit clean, max 12.1K characters. (4) Answer format: lines outside the code are set to null with a note instead of rejecting the answer. (5) Kaggle: fundamentals go in a separate private dataset `qa-auditor-fundamentals` (fundamentals-v1.parquet + fundamentals_xbrl.csv.gz); `qa-auditor-baseline` v5 (27.6 MB) adds `test_items_fund` (208 items, profitability) and fund-v1 train items (4,584 train items in all); baseline notebook adds fund_test_tools / fund_test_code_only; GRPO notebook asserts the fundamentals are attached when training on the fundamental family. Plan within the remaining 15.75 GPU-h: SFT on traj-v5 (~3 h) -> GRPO 7 h from it -> evaluation (~3 h). Frontier reference: Claude Sonnet 5.5 through Kaggle's model proxy (`kaggle/frontier/frontier.ipynb`, same tools and prompts, temperature omitted), running |
| 2026-10-27 | **Uncertainty and the truncation fix.** `results_table.py` now gives 95% bootstrap intervals (pairs resampled) and paired differences on the same pairs. GRPO vs untrained, with tools: accuracy +28 pts [+19, +36], false alarms -74 pts, reward +2.18; code only: accuracy +21 pts [+12, +31], false alarms -39 pts. GRPO vs SFT round 3, with tools: accuracy +11 pts [+1, +21], detection +35 pts [+20, +50], false alarms +11 pts [-2, +24] (not significant), reward +0.07 [-0.22, +0.34] (not significant); code only: no significant difference from SFT rounds 2-3. Novelty view (shared with Manish): a workshop paper at most as it stands; the missing baseline a reviewer will ask for is a frontier model with the same tools, then a fixed rule with the tools, seeds, more held-out templates; the most reusable contribution is the shortcut failures of agentic SFT/GRPO diagnosed with clean controls. `truncation_test` takes an optional `start` (the first reported day): cuts after it, only values from it compared, so an earlier parameter search no longer shows as look-ahead; on the GRPO false-alarm case (low_vol control, report 2017) the decision change at the 2012/2015 cuts disappears and a real look-ahead is still caught (test). The models must be taught to pass it: teacher v5 / traj-v5 (re-run tools), together with PUBLICATION_LAG if Arpita agrees |
| 2026-10-27 | **GRPO run 2 evaluated: best model so far** (`report/tables/results.md`; same 108 held-out episodes per mode as SFT rounds 2-3). With tools vs SFT round 3: accuracy 65% -> **76%**, detection 41% -> **76%**, macro F1 0.31 -> **0.60**, line 76% -> 93%, severity 67% -> 90%, reward +0.56 -> **+0.64**, tools used in every episode (1.96 calls), but false alarms 11% -> 22%. Code only: accuracy 81%, false alarms 6%, detection 67%, F1 0.67, reward +0.96 (all best). 29 audited notebooks (old answer rule): 27 answered (was 24), verdict agreement 78% (was 71%), costs recall 67% / precision 83%, fill recall 80% / false positives 50%, leakage 1 of 2 with 30% false positives. False alarms with tools: 10 of 12 are LOOKAHEAD_SHIFT on clean items whose positions change only at truncation cuts before the reported period (the parameter search); the model writes e.g. 'cut 2012-12-06, inside the reported period (from 2017-01-01)': it does not compare the dates (10 of the 12 were judged clean code-only). Still weak: hindsight universe 0%, full-sample fit 17%, look-ahead 33% with tools |
| 2026-10-26 | **Results table and answer-format fix.** `scripts/results_table.py` recomputes every row from the episodes (same definitions; rewards match the run summaries) into `report/tables/results.{md,csv}`: with tools and code-only on the held-out templates, recall per flaw type, and the 29 audited notebooks; each row carries a fingerprint of the items scored (SFT round 1 was scored on the gen-v1 test items, so its row is not comparable). Environment: a finding's line outside the code is no longer a reason to reject the answer (a missing cost has no line when there is no cost code; 5 of 29 audited notebooks were lost that way): the line is recorded as none (never a correct line) and the verdict counts. The baseline bundle is rebuilt with it; the GRPO evaluation now running uses the old bundle, so its audited score still has the stricter rule. Next evaluations (GRPO's audited re-run, the untrained model on the 29) use the new one |
| 2026-10-26 | **GRPO run 2 (8 h, 45 steps, from the v4 SFT adapter, no call cost, LR 5e-6)** completed without errors (a few long episodes skipped for memory, `oom_skipped` 0-3 a step; ~10.6 min a step on average, 1-27 min). On the training items it samples (first 10 steps -> last 10, noisy: each step draws different flaw types): tool calls 0.71 -> 1.41 a episode (the collapse of run 1 is gone), detection 60% -> 84%, verdict accuracy 76% -> 85%, reward +0.86 -> +0.95, but false alarms 8% -> 14% (rising with the tool use, as in the v4 evaluation where tool-using episodes raised more false alarms). The held-out evaluation decides; next: evaluate the final adapter (tools, code-only, 29 audited notebooks) |
| 2026-10-25 | **GRPO run 1 failed; notebook fixed.** The 2-step test ran (server, updates, adapter hot-loading all work) but a step took 14 min (8 rollouts + 6 training, GPUs taking turns), so 8 h would give ~34 steps. The 60-step run crashed at step 1: CUDA out of memory in the backward pass of one long sampled episode (full-vocabulary logits over thousands of trained tokens). Both runs also showed the tool calls collapsing after one update (0.63-0.69 -> 0.22-0.34) with detection falling (0.69-0.75 -> 0.44-0.69): with the 0.05 per-call cost, skipping the checks pays on the training templates, where the model reads the code well. Changes: `CALL_COST = 0` in GRPO rollouts (`--call-cost`), `LR` 1e-5 -> 5e-6, the output layer taken 512 trained positions at a time with checkpointing (same values and gradients, tested), an episode that still does not fit is skipped, expandable CUDA segments, errors end the loop with the adapters kept, and the next step's rollouts run while the current one trains (~8 min a step; policy one update behind). CPU dry run of the new loop passes. The baseline bundle is rebuilt with this code (upload a new version before rerunning) |
| 2026-10-25 | **Fundamental pairs `fund-v1`** (Manish's machine, `--pairs 20 --combos 4`: 208 pairs, 0 rejected, 0 check errors, balanced, ~65 min on 4 workers). The twin's truncation test catches PUBLICATION_LAG in 40 of 40 and look-ahead in 40 of 40. Effect on the reported Sharpe (median): PUBLICATION_LAG +0.05 overall (3 of 40 medium), but it depends on the signal: **earnings-based `quality_roe` +0.12 to +0.22** (period_end: +0.22, 62% positive; period_end + 30 days: +0.12, 92% positive), gross profitability +0.03 to +0.05 (gross profit carries little news). IN_SAMPLE_REPORT +0.13 (27 of 40 medium); LOOKAHEAD_SHIFT +0.04; SAME_BAR_FILL ~0 and COSTS_MISSING low (break-even ~600 bps): monthly rebalancing trades little. Reading: the lag matters where the fundamental is news (earnings), as the post-earnings-announcement literature suggests |
| 2026-10-25 | **Fundamentals prices downloaded and first real pilot.** `fundamentals-v1.parquet`: all 250 companies, 2009-2025, 1.06M rows; 13 start in 2010 (IPOs: TSLA, LYB, GNRC, ...). Many are micro-caps with noise prices (e.g. NXPL 77 days of +-50% moves, KUST no volume), so the templates trade only `LIQUID_2010`: median daily dollar volume >= $1M and median price >= $2 over 2009-2010 (before any strategy starts; 163 of 250). Pilot (`generate_fundamental_pairs.py --pairs 6 --combos 2`, 64 pairs, 0 rejected, 0 check errors, ~10 min on 2 cores): PUBLICATION_LAG raises the reported Sharpe by a median ~0.07 (period_end form ~0.13, up to +0.35; the +30-day form smaller), 2 of 12 medium, the rest low; the twin's truncation test catches 12 of 12; look-ahead on these monthly strategies is small and noisy (median +0.07); costs missing are low (break-even ~560 bps: monthly turnover) |
| 2026-10-24 | **Pipeline: fundamental templates and `PUBLICATION_LAG` built** (on Arpita's table; tested on synthetic prices until the real ones are downloaded). `auditor/templates/fundamental.py`: `quality_roe` (quarterly net income / equity) and `profitability` (quarterly gross profit / assets, Novy-Marx), monthly top-K of a random 25-45-company sample of the table, 2011-2024, optional grid search (TOP_K x SMOOTH); hosts PUBLICATION_LAG, COSTS_MISSING, SAME_BAR_FILL, LOOKAHEAD_SHIFT, IN_SAMPLE_REPORT. One slot dates each fact: clean = `available_from` or filing date + 1 business day (equal on trading days, checked on all rows); flawed = `period_end` or `period_end + 30 days`; at each date the newest known period is used (a restatement of an older period does not replace it). Price ratios (book/market, earnings yield) left out on purpose: as-filed per-share numbers against split-adjusted prices would themselves look ahead. Kept apart from the auditor's templates (`FUNDAMENTAL_TEMPLATES`, `ALL_TEMPLATES` for lookups) so existing datasets and tests are unchanged. PUBLICATION_LAG measured against its true fix (like look-ahead). Sandbox: the data stand-in serves the table cut by `available_from` (`_qa_datashim.fundamentals()`, hidden setup cell), so the real `truncation_test` tool catches the lag (checked: fires on flawed, never on clean); stores built from the fundamentals companies' prices; reading notes and teacher checklist have a 'Fundamentals dating' place. **Not in the auditor contract yet** (`contracts.CANDIDATE_FLAW_TYPES`): the trained auditor has never seen it, the environment rejects it as an answer, so no teacher trajectories until the team decides to train on it. `scripts/download_prices.py --fundamentals` (prices for the 250 companies, run on Manish's machine) and `scripts/generate_fundamental_pairs.py` (pairs on real prices, effect sizes, truncation detection rate). 10 new tests; full suite passes. Arpita's 250 include AAPL, MSFT, TSLA (sampled, not chosen on returns: not the hindsight flaw) |
| 2026-10-24 | **SFT round 3 (traj-v4) evaluated** (test templates, 108 episodes each; base model not re-run). With tools: false alarms 80% -> **11%**, accuracy 55% -> 65%, reward -0.46 -> **+0.56** (best with tools so far), but detection 91% -> 41%, macro F1 0.45 -> 0.31, calls 2.3 -> 0.6. Code only (best so far): accuracy 79%, false alarms 11%, detection 69%, macro F1 0.66, reward +0.87. New failure: in 71 of 108 runnable episodes the model skips the tools and opens with the place-by-place verdict (no reading, no checks); those answers are almost always clean (5 of 30 flawed caught, 0 of 41 false alarms); when it uses the tools (37): 17 of 24 flawed caught, 6 of 13 false alarms. Likely cause: 'Going through each place:' opens a message in every training episode, and the model also uses it as its first turn (mostly on the pandas test templates; the library-style RSI uses the tools). **First real-world score** (29 hand-audited notebooks, code only): 24 answered, verdict agrees with the hand audit on 17 (71%); costs missing recall 92% / precision 80%; same-bar fill recall 4 of 5 but flagged on 47% of notebooks without it; leakage 1 of 2 found, 2 of 19 false; noted types 10%. The 5 unanswered were rejected answers (lines outside the code, mostly for costs missing in notebooks with no cost line); 4 of them named the right flaws. Decision: stop SFT iterations; GRPO from this adapter (the policy now both skips and uses the tools on the same items, which group-relative rewards can separate) |
| 2026-10-20 | **SFT round 2 (traj-v3) evaluated, teacher v4 / `traj-v4` built.** Test templates, 108 episodes each, trained (round 1 -> round 2): code only accuracy 51% -> **76%**, false alarms 96% -> **5.6%**, reward -0.64 -> **+0.91**, macro F1 0.27 -> 0.62; with tools accuracy 60% -> 55%, false alarms 26% -> **80%**, detection 46% -> 91%, macro F1 0.06 -> 0.45, localization 60% -> 94%, severity 40% -> 86%, reward +0.16 -> -0.46. Untrained base unchanged (48% / 96% false alarms with tools). Diagnosis: 41 of the 43 false alarms with tools were read as clean on the same item code-only; in traj-v3 the verdict was decided only by the last message's first words ('The evidence is in; submitting.' preceded all 224 flawed answers, a summary every clean one), so the student read correctly and then picked the wrong ending; on real notebooks it wrote 'the backtest runs without trading costs ... None of these is a flaw'. Code-only misses are reading failures on held-out templates (hindsight universes, look-ahead, full-sample fits; notes partly recited from training templates). Teacher v4: after the first checks every episode (and every code-only answer) goes through each place it read, one line each ('ok' or the flaw type, with the tool numbers for it: truncation cuts next to the report start, break-even vs realistic cost, Sharpe at the two fills), ending 'Flaws: TYPE (line n)' or 'No flaw.', then patches / answers (`auditor.env.teacher.checklist`). On all 2,921 gen-v2 pairs the flawed and clean lists differ exactly at the flaw. `traj-v4` (736 / 92, all grounded, all verdict lines match the labels) was written from traj-v3's recorded tool observations by `scripts/rewrite_trajectories.py` (the same calls; 322 episodes re-run from scratch were identical). Next: retrain (Kaggle Dataset qa-auditor-traj-data v4), re-evaluate including the 29 audited notebooks (that cell did not run in round 2), then GRPO from the v4 adapter |
| 2026-10-20 | **Fundamentals table received from Arpita** (`data/fundamentals/fundamentals_xbrl.csv.gz`, 922,307 facts; `fundamentals_dropped.csv`, 72 rows dropped): 250 companies, all 22 concepts, from XBRL company facts (`source_span` empty: extractor output not yet in). Checked: `available_from` is 1–5 days after `filed_date` on every row (no fact usable before it was filed), no duplicate keys, 45.6% of facts are first reports (`is_first_report`), 8.7% are later restatements of an earlier value, so `RESTATED_DATA` has real cases to inject. Gap: only 10 of the 250 tickers are in our price cache; prices must be downloaded on Manish's machine (Yahoo is not reachable from the cloud workspace) before the fundamental templates and `PUBLICATION_LAG` can be built on it |
| 2026-10-20 | **GRPO ready to run** (`auditor/rl/grpo.py`, `scripts/grpo_rollouts.py`, `kaggle/grpo/grpo.ipynb`): per step, 4 training pairs × both items × 4 episodes at temperature 1 with the real tools, scored by `auditor.env.score.reward`; group-normalised advantages (flat groups dropped); one AdamW step on the auditor's tokens (assistant-only mask, token-averaged, grad clip 1; one update per batch, so the clipped GRPO objective is a plain policy gradient), optional KL to the SFT adapter; log-probs only at trained positions (`logits_to_keep`) to fit the T4; vLLM on T4 #2 serves the current adapter and hot-loads each new one (`/v1/load_lora_adapter`); trainer = 4-bit base + SFT LoRA with peft on T4 #1; stops at 8 h. Bundle now carries the train items (diagnostics stripped, 0.7 MB). CPU dry run of the whole loop (tiny Qwen3, fake model server, mocked adapter loading) passes; 8 unit tests (advantages, schedule, the gradient moves an episode's probability with its advantage, KL). Also removed a stale Bokeh file written into `auditor/sandbox/` by a notebook before the sandbox fix of 11 Oct |
| 2026-10-20 | **Real-world test set ready:** the 30 hand-audited notebooks located in the cloned repos and labelled for scoring (`data/real/audited30.csv`): the audit's three columns are the strict reference (costs missing: 18 of 27 that simulate profits; same-bar fill: 6; look-ahead/leakage: 3 yes, 4 unclear), and flaw types read from the audit's notes are a separate, to-be-confirmed column (in-sample reporting #1, #4, #8, #24; hindsight universe #14–#17; full-sample fit #28, #29; forward-label overlap and shuffled split #3); #30 (not a backtest) is excluded, so 29 are scored. `scripts/score_real_audit.py` scores a run per notebook and per category (recall, false-positive rate, precision; noted types as recall only; other findings listed, not counted). The baseline bundle now carries them (`audited/`, outputs stripped, evaluation only) and `baseline.ipynb` runs both models on them code-only and scores them |
| 2026-10-19 | **Teacher v3 and `traj-v3`** (736 / 92 episodes, 0 failed, all grounded): every episode starts with the same reading of the code (`auditor/env/reading.py`: one sentence per place the template could hold a flaw — fill, costs, signal window, parameter search, universe, fitted parameter, train/test split — with its line; on all 2,921 pairs flawed and clean notes differ exactly at the flaw), then `truncation_test` and `positions_test` on every runnable item; patches follow only where the notes point to a flaw (172 flawed episodes, 0 clean); the flaw is named even when truncation fires; truncation changes only before the reported period are explained as the parameter search. Code-only episodes state the same reading. Estimated max ~4.4K tokens. Also found: the 19 Oct evaluation ran on the old (gen-v1) test bundle (no library-style items); the notebook now refuses an old bundle |
| 2026-10-19 | **SFT evaluation** (gen-v2 test templates, 108 episodes each, same server, trained vs untrained). With tools: verdict accuracy 50% → 60%, **false alarms 98% → 26%**, but detection 98% → 46%; grounded 57% → 100%, calls 3.9 → 1.2, reward −1.58 → +0.16, all answers valid. Code only: 57% → 51%, false alarms 44% → 96% (it flags almost every clean item, at the right line on flawed ones: localization 96%). Real notebooks: 24 of 27 flagged (untrained 16). Diagnosis: (1) in 90 of 108 tool episodes the model calls `truncation_test` and submits; it rarely patches (12) or checks positions (6), because the teacher chose its checks from the label (154 patches on flawed items, 0 on controls), which the student cannot see: it learned 'clean unless truncation fires'; (2) when truncation fires on full-sample fit or shuffled splits it names LOOKAHEAD_SHIFT (right verdict, wrong type); (3) 8 false alarms read position changes at cuts before the reported period (a parameter search) as look-ahead; the tool is right (checked). Evidence-only rule: 90%. Next: a teacher whose checks do not depend on the label (the same checks on both items of a pair), retrain, re-evaluate |
| 2026-10-18 | **First multi-turn SFT run** (Unsloth, 2 epochs, 92 steps, 146 min on one T4): all 736 / 92 episodes kept (real token lengths: p50 2.5K, p95 3.5K, max 4.4K; prefix masking worked on Qwen's template; 5.8% of tokens trained on); train loss 1.59 → 0.014, val loss 0.078 → 0.018; first turn on a val episode identical to the teacher's. Low val loss is expected (val = seen templates, templated teacher text) and says little about held-out templates: next is the environment evaluation on the gen-v2 test items next to the base model |
| 2026-10-18 | Manish writes the multi-turn SFT notebook (`kaggle/sft/sft.ipynb`, Unsloth QLoRA on one T4, fallback without Unsloth) since Arpita is on the extractor; the baseline notebook evaluates a trained adapter next to the base model. CPU dry run passes; first GPU run pending |
| 2026-10-17 | Data v2: library code style (backtesting.py) for MA crossover (train) and RSI (test, so the held-out strategy is tested in both styles); same-bar-fill controls keep the clean fill (removes the fill-mode cue; the teacher's fix and the severity still fill one bar later); gen-v2 (2,921 pairs, 762 new), sft-v2 (4,398 / 550 / 890), traj-v2 (736 / 92, rebuilt with the current tools); multi-turn SFT made ready to train: `auditor/sft/multiturn.py` (assistant-only loss mask), Kaggle Dataset builder `kaggle/sft/`, proposed config. The baseline (2026-10-12) ran on gen-v1 test items; re-run on gen-v2 for the final comparison |
| 2026-10-12 | Prompted multi-turn baseline on Kaggle (untrained Qwen3-4B, vLLM 0.31 on a T4): 44% verdict accuracy with tools and 96% false alarms (it reads tool output as evidence of a flaw), 52% / 46% code only; prompts up to 7.2K tokens (12K on real notebooks), so multi-turn SFT uses 8,192. Fixed the harness problems it exposed: the environment sets the trust grade, unparseable tool calls and text answers are recovered or explained. Re-run: all answers valid, 51% / 98% false alarms with tools, 60% / 41% code only — the model inverts the evidence (flags costs when break-even is >10× realistic cost, fill timing when Sharpes match); tools hurt the untrained model, SFT must fix it. Fixed a thread race in building the notebook store |
