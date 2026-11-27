# Extractor data pipeline (week 1, Arpita)

Goal: ~250 companies -> XBRL ground truth + point-in-time fundamentals -> chunked, tag-stripped, labelled
filing excerpts split by company AND time. Repo location: `extractor/` (copy these files in; data goes to `data/`).

## Setup (once)
```bash
pip install requests pandas beautifulsoup4 lxml yfinance transformers   # Kaggle: most are preinstalled
export SEC_USER_AGENT="Arpita <your.email@domain.com>"                 # SEC blocks requests without this
export QA_DATA=data                                                    # on Kaggle: /kaggle/working/data
python tests/test_extractor.py                                         # 9 offline tests, should print PASS x9
```
Network-only steps (1-4) run on a CPU notebook (Accelerator: None) or your laptop. No GPU needed.

## Run order
| Step | Command | Output | Rough time* |
|---|---|---|---|
| 1 | `python build_universe.py` | `data/extractor/companies.csv` (+ `data/spy_dates.csv`) | 10-25 min |
| 2 | `python build_fundamentals.py` | `data/fundamentals/fundamentals_xbrl.csv.gz` | 3-5 min |
| 3 | `python token_check.py` | `data/extractor/token_check.md` (4K vs 8K decision) | 3-5 min |
| 4a | `python build_examples.py --limit-companies 6` | pilot: eyeball `build_stats.json` + a few examples | 5 min |
| 4a' | `python inspect_pilot.py` | coverage per concept, unlabelled-but-concept-like rows, scale-line check (no network) | seconds |
| 4b | `python build_examples.py` (10-K only) | `train/val/test_main/test_known_company.jsonl`, `build_stats.json` | 30-90 min, resumable |

*Estimates, not measurements: SEC is capped at ~8 requests/s, which is the bottleneck. Re-running is cheap (responses
cached; step 4 skips finished filings). Run step 3 on Kaggle with Internet on so the real Qwen3 tokenizer loads;
otherwise counts are a conservative estimate (digits count 1 token each; the report says so).

## Decisions baked in (change in `common.py`)
- Financials excluded (SIC 6000-6799). Split 200/25/25 by company, seed 3407. Cutoff FY2023.
- Splits: train = train cos <= FY2023; val = val cos <= FY2023; test_main = test cos > FY2023;
  test_known_company = train cos > FY2023. Test cos <= FY2023 and val cos > FY2023 are dropped.
- 10-K and 10-Q only (10-K/A excluded). Step 4 defaults to 10-K only; add `--forms 10-K,10-Q` later if you need more data.
- Inline XBRL is stripped by rendering to plain text and deleting `ix:header` + hidden elements.
- Raw filing HTML is not stored (only chunks), so Kaggle's 20 GB limit is not a concern.

## Decided 2026-10-30 (Manish; the design notes sections 6 and 7.1)
1. **Sign:** `value` keeps the printed sign ("(9,447)" -> -9447). XBRL often stores the magnitude (capex +9447), so the
   match rule compares magnitudes: `|abs(value) x scale - abs(XBRL)| <= 0.5 x scale x 10^-decimals`. A span supports a
   prediction only if it prints the number with the same sign (`extractor_eval.supported`).
2. **Tolerance:** at the printed precision (`0.5 x scale x 10^-decimals`), as `labels.py` already did; stricter than the old
   `0.5 x scale` for per-share values.
3. **Tags:** the cost-of-sales and EPS aliases in `common.TAGS_FOR` are accepted. Total equity incl. noncontrolling
   interests is used only for companies that never report `StockholdersEquity`, for labels too (`xbrl.extract_facts`).
4. **Years ending Jan 1-7** (52/53-week years) count as the previous fiscal year, in `period_label` and in the split year
   (`xbrl.fiscal_end`); fiscal years ending later in January keep the year they end in.
5. `unit` for EPS / share counts comes from XBRL (`USD/shares`, `shares`); the `filing` block is in `meta.filing`, attached
   from EDGAR metadata, never generated; `source_span` is the rendered table row, verbatim in the chunk text.
6. **Labelling (`labels.py`)** has a second pass: a statement concept whose XBRL value is printed in exactly one row
   (>= 3 digits, row not labelled and not looking like another concept, value not fitting another period) is labelled
   there, so company-specific wordings are no longer skipped. More scale wordings are read ("(millions except per share
   data)", "millions of dollars", "$000s omitted"; "shares in thousands" sets only the share scale). Dropped: chunks whose
   numbers are in thousands/millions without a scale in the excerpt, chunks whose labels are of an earlier year (quarterly,
   guarantor, restatement tables), flow facts tagged without a start date.
7. **Re-runs:** every saved per-filing result carries a build version and its chunks; when the labelling code changes,
   `build_examples.py` relabels the stored chunks without downloading (results from before chunks were stored are rebuilt
   from their examples' text; filings that had no example are downloaded again). `--refetch` downloads everything.
8. **Fiscal-year line (2026-10-31):** every prompt states the filing's fiscal year from EDGAR metadata, between the
   instruction and the excerpt ("Fiscal year of this filing: 2023-12-31 to 2024-12-28."; end = reportDate, start = the
   day after the previous annual report's reportDate, `build_examples.fiscal_periods`). Without it the model had to guess
   dates for statements headed only by years (12-21% of test excerpts). Examples whose target dates disagree with the
   line are dropped (56), and a 10-K's quarter / 6-month facts (Q4 columns) are dropped (2,542 facts).

Run from the repo root (`python extractor/build_examples.py ...`, so `data/` is the repo's). Check the built files with
`python scripts/check_extractor_data.py --data data/extractor --xbrl <fundamentals_xbrl.csv.gz>`.

## Known limits (expect to iterate on the first real run)
- **Not yet run against live EDGAR** (built and tested offline on synthetic filings). Statement detection is keyword
  scoring on row labels; the first thing to read is `token_check.md` ("statements found") and the pilot `build_stats.json`.
- Statements that span several HTML tables, or a "parenthetical" table that outscores the real one, will be missed or
  partial. Rows whose XBRL tag is not in the 22-concept list (e.g. a company tags cost of sales as
  `CostOfGoodsAndServicesSold`) get NO label even though they are visible, which would teach the model to omit them.
  The `no_match` counter in `build_stats.json` is inflated by loose label hints (it counts every non-matching number in any row that resembles a concept), so do NOT use it as a miss rate; use `inspect_pilot.py` ("NOT labelled" list) instead, and add tag aliases in `xbrl.py` (like the revenue mapping) if it is high.
- Ambiguous cells (same printed number matching two periods) are skipped, not guessed (`ambiguous` counter).
