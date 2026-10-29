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

## Things to check / tell Manish (not settled by context.md)
1. **Match rule at printed precision.** The contract's `|value x scale - XBRL| <= 0.5 x scale` is too loose for per-share
   values (scale 1 allows $0.50 error on EPS). The code uses `0.5 x scale x 10^-decimals`. Same result for whole numbers.
2. **Sign.** Capex is printed "(9,447)" but XBRL stores +9447; the contract says value = as printed (-9447), so the literal
   match rule can never match it. Code matches on absolute value, keeps the printed sign, and counts these in
   `sign_differs_from_xbrl`. Reward code must do the same.
3. **`unit`** for EPS / share counts comes from XBRL (`USD/shares`, `shares`), the contract example only shows `USD`.
4. **`period_label`** is calendar-based from dates (end-year for FY; "Q2 2024" by calendar quarter of the end date).
   Fiscal years ending in Jan get the later year. Confirm this is what you want.
5. **`filing` block** is stored in `meta.filing`, not in `target` (contract v3: attached after extraction, never generated).
6. `source_span` is the rendered table row ("Net sales | 391,035 | 383,285"), a verbatim substring of the chunk text,
   not of the raw HTML.

## Known limits (expect to iterate on the first real run)
- **Not yet run against live EDGAR** (built and tested offline on synthetic filings). Statement detection is keyword
  scoring on row labels; the first thing to read is `token_check.md` ("statements found") and the pilot `build_stats.json`.
- Statements that span several HTML tables, or a "parenthetical" table that outscores the real one, will be missed or
  partial. Rows whose XBRL tag is not in the 22-concept list (e.g. a company tags cost of sales as
  `CostOfGoodsAndServicesSold`) get NO label even though they are visible, which would teach the model to omit them.
  The `no_match` counter in `build_stats.json` is inflated by loose label hints (it counts every non-matching number in any row that resembles a concept), so do NOT use it as a miss rate; use `inspect_pilot.py` ("NOT labelled" list) instead, and add tag aliases in `xbrl.py` (like the revenue mapping) if it is high.
- Ambiguous cells (same printed number matching two periods) are skipped, not guessed (`ambiguous` counter).
