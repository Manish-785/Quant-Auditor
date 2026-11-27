# Quant Auditor: project guide

This guide explains the whole project: the problem, the two models, how the data was built,
how the auditor works, how it was trained and evaluated, what happened in each round, and what
every folder and file does.

Contents

1. The problem
2. The two models and how they connect
3. The filing extractor in detail
4. Building the auditor's training data
5. The audit environment
6. The teacher
7. Training: SFT and GRPO
8. Evaluation: tests, baselines, metrics
9. What happened, round by round
10. Why the small model hit a ceiling
11. Robustness: what if hindsight is not counted?
12. Takeaways and future work
13. Folder by folder, file by file
14. How to reproduce the main results
15. Headline numbers
16. Glossary

---

## 1. The problem

A **backtest** replays a trading strategy on past prices to estimate how it would have done.
It is the main evidence people use to decide whether a strategy works. The trouble is that a
backtest can look excellent only because of how it was written, with returns that real money
could never have earned.

We focus on six families of methodology flaws (nine scored types):

| Family | Scored type(s) | What it looks like in code | Why it inflates results |
|---|---|---|---|
| No trading costs | COSTS_MISSING | `ret = pos * close.pct_change()` and nothing subtracted, or a cost defined but never applied | every trade pays fees and the bid-ask spread; a strategy that trades often can lose most of its profit to costs |
| Same-bar fill | SAME_BAR_FILL | the signal uses today's close and the position earns today's close-to-close return | you cannot decide on a price and also trade at that same price; in reality you trade at the next bar |
| Lookahead | LOOKAHEAD_SHIFT, FWD_LABEL_OVERLAP, SHUFFLED_CV, FULL_SAMPLE_FIT | `signal.shift(-1)`; ML labels that overlap future returns; shuffled cross-validation on a time series; a z-score or hedge ratio fitted on the whole sample | the strategy uses information that did not exist at decision time |
| In-sample tuning | IN_SAMPLE_REPORT | grid search over parameters, then the best result reported on the same data | the reported number is the luckiest of many tries |
| Survivorship / hindsight | HINDSIGHT_UNIVERSE | `tickers = ["AAPL", "MSFT", "NVDA"]` in a backtest that starts in 2010 | the stocks were chosen because we know they did well later |
| Publication lag | PUBLICATION_LAG | a quarterly revenue figure dated by the end of the quarter, though it was filed weeks later | the strategy trades on numbers before anyone could see them |

How common is this? We labelled public notebooks by hand. Of the 80 that actually trade,
**91% have at least one flaw** (missing costs 70%, hindsight 41%, in-sample 18%, same-bar fill
18%). Many come from library defaults: for example `backtesting.py` and `vectorbt` charge zero
commission unless told otherwise. Most of these notebooks are tutorials; excluding the
hindsight type, the share is 79% (63 of 80).

Checking a backtest is tedious and needs care, but it is well defined: there are known flaw
types, and many can be tested by running the code. That makes it a good job for an agent.

## 2. The two models and how they connect

**The auditor** (Manish) reads backtest code, runs experiments on it with tools, and submits
an audit: a verdict (flawed or clean), findings (type, line, severity, evidence, explanation)
and a trust grade from A to F.

**The filing extractor** (Arpita) reads SEC 10-K and 10-Q filings and produces financial facts
that are **point-in-time**: each fact carries the date it became public.

They connect through strategies that trade on fundamentals (revenue, earnings, assets…):

```
SEC filings ──► extractor ──► point-in-time fundamentals ──► fundamental strategy ──► auditor
                                                                     (is each fact used only after it was filed?)
```

Free fundamentals databases often date a number by the end of the period it describes, not by
when it was filed. A backtest built on them has publication lag built in. The extractor fixes
the data; the auditor checks the code. We also measured how extraction errors propagate into
backtest results (section 3).

Both models are **Qwen3-4B-Instruct-2507** fine-tuned with QLoRA. Why this model: it is dense
(simple to fine-tune), supports tool calling natively, has no "thinking" mode (answers stay
short), and fits on a free 16 GB Kaggle T4 in 4-bit with room for long episodes.

## 3. The filing extractor in detail

**Goal.** For 22 standard concepts (revenue, net income, total assets, operating cash flow…),
read each financial statement and write: the value as printed, its scale and unit, the period
it covers, and the verbatim text it came from.

**Steps** (files in `extractor/`):

1. **Universe** (`build_universe.py`): about 250 non-financial US companies with continuous
   2011–2025 price history and usable XBRL data. Companies, not filings, are split into
   train / validation / test, so the test companies are never seen in training.
2. **Ground truth** (`build_fundamentals.py`, `xbrl.py`): SEC's XBRL "companyfacts" are the
   machine-readable numbers companies file. They are the gold labels.
3. **Chunking** (`filings.py`, `token_check.py`): each filing's HTML becomes plain-text chunks,
   one financial statement per chunk, with the scale line ("in millions") and column headers
   kept. Inline XBRL tags are stripped first, so the answer can't leak through the markup.
4. **Labelling** (`labels.py`, `build_examples.py`, `filter_mixed.py`): each chunk is labelled
   by matching the printed numbers to the XBRL facts; chunks that mix statements are dropped.
5. **Training data** (`sft_data.py`, `finalize_extractor_data.py`): chat-format examples,
   with the loss only on the answer.
6. **Scoring** (`extractor_eval.py`): a fact counts as correct if its value matches XBRL at
   the printed precision and its source text really contains the number.

**Dates are never generated.** The form type, filing date and accession number come from
EDGAR's metadata. A fact is usable from the first trading day after filing. So the model can
get a value wrong, but it cannot invent when it became public.

**Results.** On held-out companies: **97% recall and 94% precision**, against 21% and 11% for
the untrained model.

**The pipeline experiment** (`pipeline/`, `scripts/run_pipeline.py`). We ran fundamental
strategies twice, once on extracted facts and once on the official XBRL facts, for 29
companies the extractor never trained on. Mean |ΔSharpe| was 0.069, and 45% of runs moved by
more than 0.1. Small extraction errors do reach backtest results. We also injected controlled
errors (`pipeline/inject.py`) to see how results degrade as error rates rise, and checked
whether the auditor's publication-lag evidence changes on extracted data (`pipeline/audit.py`).

## 4. Building the auditor's training data

No dataset of "backtests with labelled flaws" exists, so we built one.

### 4.1 Prices and costs

- Daily prices for fixed lists of US stocks and ETFs (`scripts/download_prices.py`,
  `auditor/universe.py`, `auditor/data.py`).
- A realistic cost model (`auditor/costs/`), needed to judge "costs missing":
  - **spread** (Layer 2): an estimate of each stock's daily bid-ask spread from price data,
    point-in-time (each day uses data up to the day before), calibrated against estimates from
    1-minute bars (`scripts/download_minute_spreads.py`, `scripts/calibrate_spread_model.py`);
  - **fees** (Layer 3): official fee schedules with their dates (SEC fee, FINRA TAF);
  - **impact** (Layer 4): market impact, reported only as a statement of capacity;
  - **sensitivity** (`scripts/cost_sensitivity.py`): halving or doubling the spread estimate
    rarely changes a severity label, so the labels don't hinge on one guess.

### 4.2 Strategy templates

`auditor/templates/` holds about a dozen strategy types, each written once:

- single asset: MA crossover, RSI mean reversion;
- cross-sectional: momentum ranking, low volatility, short-term reversal;
- stat-arb: pairs z-score, volatility targeting, z-score reversion;
- ML: a classifier predicting the sign of forward returns;
- library style: the same ideas written with `backtesting.py`, so the model sees a second code
  style that matches many real notebooks;
- fundamental: stock selection on point-in-time fundamentals (e.g. `quality_roe`).

Each template has **slots**: how fills are timed, whether costs are applied, whether parameters
are searched, how fundamentals are dated, and so on. Each template renders two things from one
source: readable notebook-style code for the model, and a runnable twin for the tools.

### 4.3 Matched pairs

For each template instance we make **two versions that differ in exactly one detail**: a
flawed one and a clean control (`auditor/inject/flaws.py`, `pairs.py`).

Why pairs? If flawed examples were mostly, say, momentum strategies, the model could learn
"momentum = flawed". With pairs, the only thing separating flawed from clean is the flaw itself.

### 4.4 Severity is measured

`auditor/inject/effects.py`: run the flawed version, apply the fix, run again, and test whether
the Sharpe ratio changed significantly. The size of the change sets the label: **high, medium
or low**. Labels therefore come from the effect on results, not from our opinion.

`scripts/generate_pairs.py` and `scripts/generate_fundamental_pairs.py` produce the pairs
(about 2,900 on real prices); `auditor/inject/checks.py` and `scripts/verify_items.py` check
balance, duplicates and reproducibility.

### 4.5 Splits

Templates, not items, are split into train / validation / test (`auditor/sft/splits.py`). The
synthetic test uses **templates the model never saw**, so it measures more than memorising one
template's code.

## 5. The audit environment

`auditor/env/` is where an audit happens. It works like a reviewer with a terminal.

### 5.1 One episode

1. The model receives the code with numbered lines, what it printed and the variables it left.
2. It may call up to **6 tools**. Each really runs the code in a sandbox.
3. It ends with `submit_audit`.

The tools (`auditor/env/tools.py`):

| Tool | What it does | What it reveals |
|---|---|---|
| `truncation_test(start)` | cuts the data after a date and re-runs; compares decisions made before that date | if earlier decisions change, the code used future data (lookahead, full-sample fit, publication lag) |
| `patch_and_run(lines)` | edits suspect lines (e.g. adds a one-bar lag or a cost) and re-runs; compares Sharpe with a paired test | how much a given line inflates the result |
| `positions_test` | takes the strategy's positions and re-prices them: same-bar vs next-bar fill, zero vs realistic cost | same-bar fill, missing costs |
| `submit_audit` | ends the episode | – |

The audit has:

- **verdict**: flawed or clean;
- **findings**: per flaw, its type, line, severity, the tool call that supports it, and a short
  explanation;
- **trust grade**: A no flaws · B only low severity · C one medium · D two or more medium ·
  F any high.

An illustrative episode:

```
code:   12| signal = close > close.rolling(50).mean()
        13| ret = signal * close.pct_change()
call 1: positions_test  →  next-bar fill: Sharpe 1.8 → 0.4
submit: flawed; SAME_BAR_FILL, line 13, high, evidence call 1,
        "the position earns the return of the bar that produced the signal"; grade F
```

### 5.2 Why tools

In the hand audit, reading the code was often not enough to decide, and models that only read
tend to raise false alarms. A tool result is evidence anyone can check. On top of that, every
number in an explanation must appear somewhere in the episode (`grounded` in `score.py`), so
the model can't invent statistics.

### 5.3 The sandbox

`auditor/sandbox/` runs the code in a separate process with time and memory limits and no
network. Calls like `yf.download` are served by a stand-in (`datashim.py`) that reads our local
price store, so notebooks behave as if online. `notebook.py` turns a Jupyter notebook into the
code cells to run.

### 5.4 Code-only audits

Most real notebooks can't run in our sandbox: other data sources, missing libraries, broken
code (`scripts/notebook_feasibility.py` measured this). These are audited **code only**: the
model reads and submits without tools. Every model is tested in both settings.

### 5.5 Parsing and scoring

`parsing.py` reads the tool calls and final audit out of the model's text. `score.py` compares
the audit with the label (verdict, false alarm, types, lines, severity, grounding) and computes
the GRPO reward (section 7.2).

## 6. The teacher

SFT needs examples of good audits. `auditor/env/teacher.py` is a **scripted teacher** that
knows each pair's label and writes a full episode:

- it walks through a checklist of every place a flaw could be (costs line, fill timing, how
  data is dated, parameter search, universe), using the notes in `reading.py`;
- it calls the relevant tools **on clean code as well as flawed code**, so "which check was
  run" never gives the answer away;
- it writes short reasoning and the final audit.

`scripts/build_trajectories.py` runs the teacher over the pairs and writes
`data/auditor/traj-vN/` (train/val JSONL). `scripts/rewrite_trajectories.py` re-writes old
trajectories with new teacher text without re-running the tools.

The teacher evolved:

- **v4**: the checklist;
- **v5**: `truncation_test` gets a `start` argument, so the teacher can cut at the right date;
- **v6**: for publication lag, the teacher names the exact line that dates the fundamentals
  ("each fact is dated by the end of the period it describes, so it enters the strategy before
  it was filed");
- **v7**: adds code-only "clean" episodes (section 9).

## 7. Training

### 7.1 Step 1: SFT with QLoRA

- **QLoRA**: the base model is loaded in 4-bit and frozen; only small low-rank adapter matrices
  are trained (`W = W₀ + (α/r)·BA`, rank 16, α 16, on all attention and MLP layers). This is
  what fits 8,192-token episodes on a T4.
- **Loss on the agent's turns only**: ordinary next-token cross-entropy, masked so the prompt
  and tool outputs are not learned (`auditor/sft/multiturn.py`). Those are for reading, not
  for learning to write.
- **Settings**: batch 1 × 16 gradient accumulation (effective batch 16), 2 epochs, cosine
  schedule, AdamW 8-bit, fp16 (the T4 has no bf16). Episodes longer than 8,192 tokens are
  dropped, not cut, since cutting would remove the final audit.
- **Where**: `kaggle/sft/sft.ipynb` on Kaggle (v1–v6); `training/cluster/train_sft.py` on the
  professor's cluster (v7).

SFT teaches the **format and the procedure**: which tool to call, how to read its result, how
to write an audit.

### 7.2 Step 2: GRPO

**Idea.** For each training item, sample a group of episodes (4 or 8) from the current model,
with real tools. Score each with the reward. Each episode's **advantage** is its reward minus
the group mean, divided by the group's standard deviation. Then update the model to make
above-average episodes more likely and below-average ones less likely.

**Why GRPO.** It needs no separate value network (saves memory), and comparing episodes of the
same item removes the difficulty of the item from the signal.

**Our simplification.** One gradient step per batch of rollouts. The next rollouts run while the
update happens, so they come from a policy one update behind; we approximate the probability
ratio as 1, and the loss becomes a policy gradient weighted by the advantage. Optional KL
penalty to the SFT model (β = 0.03 in v7b/v8).

**Reward** (`auditor/env/score.py`):

| Part | Value | Why |
|---|---|---|
| correct verdict | +1 | the main goal |
| false alarm on clean code | −2 | the failure we care most about: an auditor that cries wolf is useless |
| each right / wrong flaw type | +0.5 / −0.5 | naming the right flaw matters |
| each correct line / severity | +0.25 | precise findings |
| any number not found in the episode | −0.5 | no invented statistics |
| invalid or missing audit | −1 | the format must hold |
| tool-call cost | 0 | with a cost, the model stopped using tools after one update |

Some optional terms used in later rounds: a miss penalty (−1 for missing a flaw, v7b/v8). For
real notebooks in v8, a flaw type labelled "unclear" is neither rewarded nor penalised.

**Lessons from running it.**

- Learning rate 1e-5 was too high; 5e-6 was used from then on.
- Groups where every episode gets the same reward carry no signal and are dropped. In v7a this
  was 65% of groups, so much of the compute taught nothing.
- **Where**: `kaggle/grpo/grpo.ipynb` (v2–v6, 7-hour runs); `training/cluster/train_grpo.py` (v7–v8).

## 8. Evaluation

### 8.1 Two tests

**Synthetic test.** Pairs from templates never seen in training, run **with tools** and
**code only**. Also a fundamentals test and a 20-pair publication-lag test.

**Real test.** 121 public notebooks from 9 repositories (backtesting.py, backtrader, vectorbt,
pybroker, fastquant, zipline, Quantopian research, QuantConnect, the ML4T book, plus a few
others), labelled by hand:

- a written guide (`data/real/labelling_guide.md`) defines each type, with a table of library
  defaults verified in each library's source code (e.g. vectorbt fills at the close with zero
  fees; zipline charges a small commission and slippage by default);
- every type is marked **yes / no / unclear / n.a.** per notebook, with evidence;
- 29 notebooks first audited earlier were labelled again under the same guide; agreement with
  the first pass was checked (`recheck_vs_first.json`);
- **no LLM produced labels**, so we're not grading a model with a model.

Real notebooks are audited code only.

### 8.2 Baselines

| Baseline | What it is | Question it answers |
|---|---|---|
| Fixed rules (`auditor/env/rules.py`) | one or two text checks per flaw type, no model | is a model needed at all? |
| Untrained Qwen3-4B | same model, prompt and tools, no fine-tuning | what does our training add? |
| Claude Sonnet 5.5 (`kaggle/frontier/`) | frontier model with the same prompt and tools | how close can a 4B model get? |

### 8.3 Metrics

**Synthetic:**

- **verdict accuracy**: share of items where flawed/clean is right;
- **false-alarm rate**: share of clean items called flawed or given findings;
- **detection rate**: share of flawed items called flawed;
- **mean reward** and macro F1 over types.

**Real (`scripts/real_table.py`):**

- for each flaw type and notebook, a model either names the type or not, and the label says
  yes or no;
- **precision**: of the flaws a model names, how many are real;
- **recall**: of the real flaws, how many it names;
- **micro F1**: pools all (notebook, type) decisions, then combines precision and recall. It
  weights common types more, which matches how often they occur;
- "unclear" labels are left out of that type; "n.a." counts as not present.

**Uncertainty.** 121 notebooks is small, so every number has a **95% bootstrap interval**
(resample notebooks with replacement 2,000 times). To compare two models we use **paired
differences**: resample the same notebooks for both and look at the difference. That is fairer
and tighter than comparing two separate intervals. A difference whose interval excludes 0 is
called significant.

## 9. What happened, round by round

### v5 and v6: strong on synthetic code

- v5 added the truncation `start`; v6 added publication lag written four ways and the teacher
  naming the dating line. The earlier model found 0 of 6 publication-lag cases; v6 finds 14 of
  20 with tools and 18 of 20 code only.
- Synthetic test with tools: **89% accuracy, 6% false alarms**, not significantly different
  from Claude (95%).
- But the **fixed rules reach 95% code only**. The synthetic test mostly rewards recognising
  patterns.

### Real notebooks: v6 fails

- Micro F1 on all 121: Claude 65%, untrained 43%, rules 41%, **GRPO v6 32%**, worse than no
  training at all.
- Cause: **over-flagging**. v6 called 34 of 38 non-trading notebooks flawed, reported same-bar
  fill 47 times for 7 real cases and publication lag 15 times for 0.
- Why: every training example was a template backtest and about half were flawed. The model
  learned that there is always something to find.

### v7: teach it what clean looks like

- `scripts/build_negatives.py` generated about 300 code-only snippets that are correctly
  "clean": data exploration, return statistics, factor analysis without trading, models fitted
  but never traded, portfolio maths, data engineering, and clean backtests written unlike our
  templates. Snippets similar to any test notebook were dropped.
- `scripts/build_traj_v7.py` made them into episodes: traj-v7 = traj-v6 + 270 negatives
  (1,184 training episodes).
- SFT v7 on the cluster with the same settings as v6, then two GRPO runs (v7a, v7b).
- Results (all re-scored with `real_table.py --set v7`):
  - non-trading notebooks flagged: **34 of 38 → 9 of 41**; held-out negatives: 0 of 32;
  - SFT v7 micro F1 **45%**, significantly better than v6 (+13 [+3, +22]) and level with the
    untrained model (+2 [−7, +10]);
  - GRPO after v7 improved the synthetic test (v7b: 91% accuracy, 13% false alarms, 94%
    detection) but lost real-notebook recall (43% → 30–33%).
- Caveat: designed after seeing the real-notebook result, so not a blind test.

### v8: train on real code, test on unseen repositories

- `training/cluster/make_split_v8.py` split the 121 notebooks **by repository**, so a test repository
  is never seen in training: 65 train, 15 validation, 41 test (vectorbt, pybroker,
  backtesting.py, finmarketpy, plus 6 Quantopian notebooks because that repository was too big
  to keep on one side). The rules were written before any v8 result.
- GRPO v8 trained on 57 real training notebooks mixed with templates and negatives; the
  checkpoint was picked on the 15 validation notebooks (`select_ckpt_v8.py`), never on test.
- On the 41 test notebooks: **Claude 77%, untrained 36%, rules 35%, SFT v7 34%, GRPO v8 34%,
  GRPO v7b 21%**. GRPO v8 stopped the recall loss of v7b but gained nothing over SFT v7 or the
  untrained model.

## 10. Why the small model hit a ceiling

Counting per type on the 41 test notebooks (found / real, plus false flags):

| Type (real cases) | Claude | Untrained | SFT v7 | GRPO v8 |
|---|---|---|---|---|
| Hindsight universe (19) | 6 | 0 | 1 | 1 |
| Costs missing (18) | 17, +0 | 13, +9 | 12, +5 | 9, +9 |
| Same-bar fill (3) | 3, +1 | 0, +9 | 1, +17 | 3, +19 |
| In-sample report (7) | 5 | 3 | 3 | 5 |

- **Hindsight needs world knowledge.** Knowing that a ticker list was chosen with hindsight
  means knowing market history. Templates can't teach that; the training side had only 9 cases.
- **Same-bar fill depends on library defaults.** Whether a fill happens on the signal bar
  depends on each library (backtesting.py fills at the next open; vectorbt at the close). Our
  models flag it as a code pattern learned from templates; the test libraries were never in
  training. Claude knows these libraries.
- **Too little real data and a weak signal.** 57 notebooks, about two passes, single-digit
  examples for most types; code-only rewards check only the type; the 15-notebook validation
  set has intervals of about ±20 points, so its "+12 at step 20" was noise.

In short: fine-tuning changed **how** the model behaves (format, procedure, when to say "no
flaw") but could not add **knowledge** of libraries and markets that the training data never
contained.

## 11. Robustness: what if hindsight is not counted?

Most real notebooks are tutorials, and a tutorial using famous tickers for illustration isn't
claiming the strategy makes money. So we also scored everything with HINDSIGHT_UNIVERSE left
out of labels and predictions:

| Micro F1 | All 121 | 41 test |
|---|---|---|
| Claude | 71% | 89% |
| SFT v7 | 53% | 42% |
| GRPO v8 | 50% | 40% |
| Untrained | 48% | 45% |
| Rules | 47% | 41% |
| GRPO v6 | 37% | 33% |

Our scores rise, but the ranking and conclusions are unchanged (SFT v7 vs untrained: +5
[−5, +14] on all 121, −4 [−18, +12] on test), and the gap to Claude widens. The flaw rate among
trading notebooks becomes 79% instead of 91%. We keep hindsight in the main results because
the labelling guide defined it in advance; the same "it's a tutorial" argument would also
excuse missing costs.

## 12. Takeaways and future work

1. **Synthetic tests can mislead.** When simple rules score 95%, the test isn't measuring
   auditing skill.
2. **Hand-labelled real code was the most valuable part.** It exposed over-flagging that the
   synthetic test hid.
3. **Each fix solved what it targeted.** Clean examples fixed over-flagging (v7); the repository
   split gave an honest test (v8). Neither closed the knowledge gap to Claude.
4. **The extractor clearly works**: 97% recall, 94% precision, and the pipeline shows its
   errors matter downstream.

Limits: one labeller; 121 notebooks; training mostly synthetic; v7 and v8 were designed after
seeing real-notebook results; the test split shares one repository (6 notebooks) with training.

Future work:

- give the auditor library documentation or default-behaviour notes at audit time (retrieval);
- a tool that checks a ticker list against index membership at the backtest's start date;
- many more real notebooks from more libraries, with a second labeller;
- let the model answer "unclear" with its own reward and a matching metric.

## 13. Folder by folder, file by file

Kaggle and cluster bundles (`kaggle/*/build/`, the cluster `bundle/`) are packed snapshots,
built by the `build_dataset.py` / `pack_bundle.py` scripts and not kept in the repository.

### `auditor/`: the auditor package

**Top level**

| File | What it does |
|---|---|
| `contracts.py` | constants and validation for the shared audit format (flaw types, verdicts, grades) |
| `types.py` | core data types for strategies and diagnostics |
| `data.py` | loads daily prices as a (date, ticker) MultiIndex OHLCV table |
| `universe.py` | fixed ticker lists the templates trade |
| `engine.py` | the one backtest engine: target weights → returns, costs, Sharpe (`BacktestResult`) |
| `metrics.py` | shared metric definitions (Sharpe, drawdown…) |
| `fundamentals.py` | loads the point-in-time fundamentals table and its companies' prices |

**`templates/`**

| File | What it does |
|---|---|
| `base.py` | template machinery: slots, rendering to notebook code, the runnable twin |
| `blocks.py` | shared code blocks: data loading, optional parameter search, the backtest cell (fill timing and costs as slots), report cell |
| `single_asset.py` | MA crossover, RSI mean reversion |
| `cross_sectional.py` | momentum ranking, low volatility, short-term reversal |
| `stat_arb.py` | pairs z-score, volatility targeting, z-score reversion |
| `ml.py` | classifier predicting the sign of forward returns, traded in the test period |
| `library.py` | strategies written with `backtesting.py` (a second code style) |
| `fundamental.py` | stock selection on fundamentals; the publication-lag dating forms (`MORE_LAG_FORMS`) |

**`inject/`**

| File | What it does |
|---|---|
| `flaws.py` | per flaw type: how to inject it into a clean instance and how to fix it |
| `pairs.py` | builds a flawed item and its clean control, with line labels and severity |
| `effects.py` | measures the flaw's effect on results and maps it to high/medium/low |
| `checks.py` | dataset-level checks (balance, duplicates, label sanity) |

**`costs/`**

| File | What it does |
|---|---|
| `spreads.py`, `spread_model.py` | point-in-time daily bid-ask spread estimate per asset |
| `intraday.py` | spread estimates from 1-minute bars, for calibration |
| `fees.py` | fixed fees from dated official schedules |
| `impact.py` | market impact, as a capacity statement |
| `model.py` | cost-model names, per-side cost, cost range and severity |
| `sensitivity.py` | does the costs severity change if the spread is halved or doubled? |

**`sandbox/`**

| File | What it does |
|---|---|
| `__init__.py` | starts a separate process with time/memory limits and no network |
| `_child.py` | the code that runs inside that process |
| `datashim.py` | stand-in for data downloads: serves local prices instead of the internet |
| `data.py` | the local market-data store |
| `notebook.py` | turns a Jupyter notebook into runnable code cells |

**`env/`**

| File | What it does |
|---|---|
| `env.py` | the episode loop: prompt, tool calls, observations, submit; max 6 calls |
| `tools.py` | the three tools and the `Case` they act on |
| `cases.py` | builds cases from template items and real notebooks |
| `parsing.py` | reads tool calls and the final audit from the model's text |
| `reading.py` | the teacher's reading notes for each place a flaw could be |
| `teacher.py` | the scripted teacher that writes trajectories |
| `score.py` | scores an audit against its label and computes the GRPO reward |
| `rules.py` | the fixed-rules baseline |

**`sft/`**

| File | What it does |
|---|---|
| `format.py` | prompt and target for a single-turn example (early version) |
| `multiturn.py` | trajectories → token ids with the loss mask on agent turns (copied into the Kaggle and cluster bundles) |
| `splits.py` | train/val/test split by template, and the generation plan |
| `score.py` | synthetic metrics (accuracy, false alarms, detection, macro F1) |
| `baselines.py` | trivial baselines (always flawed, always clean…) |

**Other**

| Path | What it does |
|---|---|
| `rl/grpo.py` | GPU-free GRPO parts: group advantages, dropping zero-variance groups, training statistics |
| `validator/` (`sharpe.py`, `periods.py`, `factors.py`) | statistics from the original plan (Sharpe confidence, walk-forward, Fama-French); built early, not in the final results |
| `verification/`, `diagnostics/` | small early-development checks |
| `tests/` | pytest unit tests |

### `extractor/`

| File | What it does |
|---|---|
| `common.py` | shared constants and a polite, cached SEC client |
| `build_universe.py` | step 1: company list and company-level splits |
| `build_fundamentals.py`, `xbrl.py` | step 2: XBRL companyfacts → the point-in-time fundamentals table |
| `token_check.py` | step 3: token counts, to choose the chunk length limit |
| `filings.py` | filing HTML → plain-text statement chunks, XBRL tags stripped |
| `labels.py` | labels chunks from XBRL by matching printed numbers |
| `build_examples.py` | step 4: SFT/eval examples (resumable) |
| `filter_mixed.py` | drops chunks with more than one statement |
| `finalize_extractor_data.py`, `sft_data.py` | final training files and token masks |
| `extractor_eval.py` | scoring against gold, and the extractor's reward |
| `check_splits.py`, `check_fundamentals.py`, `verify_fundamentals.py` | leakage and integrity checks |
| `inspect_pilot.py`, `sample_for_review.py` | packs for checking labels by hand |
| `build_pipeline_set.py` | all 10-Ks of the 50 held-out companies, for the pipeline experiment |

### `pipeline/`

| File | What it does |
|---|---|
| `tables.py` | extractor output → fundamentals table in the templates' format |
| `strategies.py` | annual fundamental strategies run on a chosen table |
| `inject.py` | controlled extraction errors |
| `audit.py` | does the auditor's publication-lag evidence change on extracted facts? |

### `scripts/`

**Data and costs**: `download_prices.py`, `download_minute_spreads.py`,
`calibrate_spread_model.py`, `download_ff_factors.py`, `fetch_notebook_data.py`,
`cost_sensitivity.py`.

**Training data**

| File | What it does |
|---|---|
| `generate_pairs.py` | matched pairs on real prices |
| `generate_fundamental_pairs.py` | pairs for fundamental templates (`--flaws`, `--lag-forms`) |
| `verify_items.py` | checks stored pairs still reproduce |
| `build_sft_data.py` | the early single-turn SFT dataset |
| `build_trajectories.py` | teacher trajectories → `data/auditor/traj-vN` |
| `rewrite_trajectories.py` | re-writes trajectories with new teacher text |
| `build_negatives.py` | v7 clean snippets |
| `build_traj_v7.py` | v7 episodes from the snippets |
| `check_token_lengths.py` | token lengths with the real tokenizer |

**Running and scoring**

| File | What it does |
|---|---|
| `run_agent.py` | runs a model through the environment on test items or notebooks |
| `grpo_rollouts.py` | GRPO rollouts and scoring |
| `results_table.py` | synthetic results with bootstrap CIs → `report/tables/results.md` |
| `score_real_audit.py` | scores the first 29 hand-audited notebooks (earlier labels) |
| `real_table.py` | real-notebook results per type, micro F1, CIs, paired differences; `--set v7` adds the cluster models → `real_v2.md`, `real_v7.md` |
| `notebook_feasibility.py` | which real notebooks can run in the sandbox |
| `run_pipeline.py`, `run_pipeline_audit.py` | the pipeline experiment |

**Labelling and presentation**: `build_labelling_pack.py` (HTML pack and Excel sheets),
`merge_labels.py` (sheets → `audited_v2.csv`, `audited29_recheck.csv`), `build_demo_data.py`
(replay demo).

### `kaggle/`

Each folder has a `build_dataset.py` that packs data and code as a private Kaggle Dataset, and
the notebook that uses it.

| Folder | What it does |
|---|---|
| `sft/` | QLoRA SFT of the auditor |
| `grpo/` | GRPO on the SFT adapter (vLLM rollouts + update); `README.md` explains the method |
| `baseline/` | evaluation of the untrained model (`RUN_BASE`) and/or an adapter on all tests (`ONLY_REAL2` for the 92 new notebooks only); also runs the rules |
| `frontier/` | the same evaluation with Claude via API; saves `runs.zip` after every cell |
| `extractor_sft/`, `extractor_eval/` | the extractor's training and evaluation |

### `training/cluster/`

| File | What it does |
|---|---|
| `pack_bundle.py` | packs code and data for the cluster |
| `setup_env.sh`, `setup_envs.sh`, `requirements.txt` | environments |
| `cluster_common.py` | shared paths, clean subprocess env, vLLM server with LoRA endpoints |
| `train_sft.py`, `run_sft.sh` | SFT v7 |
| `train_grpo.py`, `run_grpo.sh` | GRPO v7a / v7b / v8 |
| `eval_auditor.py`, `run_eval.sh` | evaluation |
| `v7_report.py` | v7 gate checks |
| `make_split_v8.py`, `select_ckpt_v8.py`, `score_split_v8.py` | v8 split, checkpoint choice on validation, test scoring |
| `run_pipeline.sh` | SFT → GRPO → eval as one job |
| (results) | all v7/v8 numbers are in `report/results/cluster_v7_v8.json`; the v8 test-split scores in `report/results/v8_split/` |

### `data/` (not in git)

| Folder | Contents |
|---|---|
| `prices/`, `cache/`, `costs/` | prices, spread estimates, the fitted spread model |
| `auditor/` | pairs, `fund-v2/`, `traj-v1 … traj-v7`, `neg-v1/` |
| `fundamentals/` | the XBRL point-in-time table |
| `extractor/` | companies, filings, extractor examples |
| `real/` | labels (`audited_v2.csv`, `audited29_recheck.csv`), `labelling_guide.md`, labelling pack, `split_v8.json` |

### `runs/` (not in git)

One folder per evaluation; files `<prefix><test set>_<mode>.jsonl` (one line per episode) and
`.summary.json`. Prefix `sft_` = with the adapter, none = untrained, `rules_` = rules,
`frontier_` = Claude.

- `kaggle-grpo-v6-eval/`, `kaggle-real2-eval/`: v6 and untrained
- `kaggle-frontier/`: Claude; `rules/`: rules
- `cluster-sft-v7-eval/`, `cluster-grpo-v7-eval/`, `cluster-grpo-v7b-eval/`, `cluster-grpo-v8-eval/`
- `pipeline/v1/`: the pipeline experiment

### Other

| Path | What it is |
|---|---|
| `report/tables/` | tables for the report and slides |
| `report/pre_project/`, `report/final_report/` | reports |
| `report/demo/` | replay demo page and `data.json` |
| `schemas/` | JSON schemas of model outputs, by version |
| `training/` | validated run configs |
| `docs/` | this guide |
| `pyproject.toml`, `.env.example` | package setup; API keys go in `.env`, never committed |

## 14. How to reproduce the main results

1. Prices and costs: `python scripts/download_prices.py`, then the spread scripts.
2. Pairs: `python scripts/generate_pairs.py` and `python scripts/generate_fundamental_pairs.py`.
3. Trajectories: `python scripts/build_trajectories.py` (v6); for v7 also
   `python scripts/build_negatives.py` and `python scripts/build_traj_v7.py`.
4. Pack and train: `python kaggle/sft/build_dataset.py --traj data/auditor/traj-v7`, then
   `kaggle/sft/sft.ipynb` (or `training/cluster/train_sft.py`), then `kaggle/grpo/grpo.ipynb` (or
   `training/cluster/train_grpo.py`).
5. Evaluate: `kaggle/baseline/baseline.ipynb` (or `training/cluster/eval_auditor.py`); Claude with
   `kaggle/frontier/frontier.ipynb`. Put the outputs under `runs/`.
6. Tables: `python scripts/results_table.py`, `python scripts/real_table.py`,
   `python scripts/real_table.py --set v7`; v8 test split with `training/cluster/score_split_v8.py`.

## 15. Headline numbers

| What | Number |
|---|---|
| Trading notebooks with at least one flaw | 91% of 80 (79% without hindsight) |
| Synthetic, with tools (GRPO v6) | 89% accuracy, 6% false alarms; Claude 95% |
| Fixed rules, synthetic, code only | 95% |
| Publication lag (20 pairs) | v6 14/20 with tools, 18/20 code only; earlier version 0/6 |
| Real, all 121, micro F1 | Claude 65% · SFT v7 45% · untrained 43% · rules 41% · GRPO v6 32% |
| Real, 41 test (unseen repositories) | Claude 77% · untrained 36% · rules 35% · SFT v7 34% · GRPO v8 34% |
| Non-trading notebooks flagged | v6 34/38 → SFT v7 9/41 |
| Extractor vs XBRL | 97% recall / 94% precision (base 21% / 11%) |
| Pipeline | mean \|ΔSharpe\| 0.069; 45% of runs move > 0.1 |

## 16. Glossary

| Term | Meaning |
|---|---|
| Sharpe ratio | mean return divided by its volatility, annualised; the standard risk-adjusted performance measure |
| Point-in-time | a value as it was known on a given date, not as revised later |
| XBRL | the machine-readable tags companies file with the SEC |
| EDGAR | the SEC's filing system; source of filing dates |
| Bid-ask spread | the gap between buying and selling prices; part of every trade's cost |
| Matched pair | a flawed item and a clean control differing in one detail |
| Trajectory / episode | one full audit: messages, tool calls, results, final answer |
| SFT | supervised fine-tuning: imitate example episodes |
| LoRA / QLoRA | train small low-rank adapters on a frozen model; QLoRA keeps the model in 4-bit |
| GRPO | group relative policy optimisation: compare sampled episodes within a group and reinforce the better ones |
| Advantage | an episode's reward relative to its group's mean, scaled by the group's spread |
| KL penalty | keeps the trained model close to the SFT model |
| vLLM | fast inference server used for rollouts and evaluation |
| Precision / recall / F1 | share of reported flaws that are real / share of real flaws found / their harmonic mean |
| Micro F1 | F1 over all (notebook, flaw type) decisions pooled together |
| Bootstrap interval | range from resampling notebooks with replacement; shows how much a number could move |
| Paired difference | difference between two models on the same resampled notebooks |
