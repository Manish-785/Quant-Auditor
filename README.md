# Quant Auditor

IE624 course project (IIT Bombay). Two fine-tuned Qwen3-4B models:

- **Backtest auditor**: reads trading backtest code, runs diagnostic experiments on it with
  tools (truncation test, patch-and-run, positions test) and submits an audit: verdict,
  findings (flaw type, line, severity, evidence) and a trust grade A–F.
- **Filing extractor**: reads SEC 10-K/10-Q filings and produces point-in-time financial facts,
  each with its source text and filing date.

## Where to start

- **Final report:** [`report/final_report/quant_auditor_report.pdf`](report/final_report/quant_auditor_report.pdf)
- **Project guide** (what everything is, why it was done that way, how to reproduce):
  [`docs/project_guide.md`](docs/project_guide.md)
- **Result tables:** [`report/tables/`](report/tables/) (synthetic: `results.md`; real
  notebooks: `real_v2.md`, `real_v7.md`; pipeline: `pipeline_v1.md`); v7/v8 cluster runs:
  [`report/results/`](report/results/)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[auditor,dev]"
pytest            # ~900 tests, no network
ruff check .
```

About 110 tests are skipped on a fresh clone: they need price data from Yahoo Finance
(`python scripts/download_prices.py`) or generated datasets (`scripts/`). Tests that call
the internet are marked `network` and run only with `pytest -m network`.

Training and evaluation ran on Kaggle (`kaggle/`) and on a GPU cluster (`training/cluster/`).
Large data, model adapters and raw evaluation runs are not in the repository; the scripts in
`scripts/` regenerate the data, and the project guide lists the steps.

## Layout

| Folder | Contents |
|---|---|
| `auditor/` | templates, flaw injection, cost model, sandbox, audit environment, teacher, scoring |
| `extractor/` | SEC filing extractor: data building, labelling, scoring |
| `pipeline/` | extractor → fundamentals table → strategies → auditor |
| `scripts/` | data generation, training-data building, evaluation and result tables |
| `kaggle/` | training and evaluation notebooks (SFT, GRPO, baselines, Claude baseline) |
| `training/cluster/` | cluster versions of SFT, GRPO and evaluation; the v8 repository split |
| `data/real/` | hand labels for the 121 real notebooks and the labelling guide |
| `schemas/` | output formats: `auditor_v3.json` (SFT target, constrained decoding), `auditor_v4_draft.json` (audit-environment submissions, evidence citations), `extractor_v3.json` (extractor); `auditor_v2.json` kept for the earlier runs |
| `report/` | final report, pre-project report, result tables (`tables/`), v7/v8 cluster results (`results/`), replay demo |

## Team

Manish Singh: backtest auditor. Arpita: filing extractor.

## Use of AI tools

We used AI assistants (Claude) for help with code, data analysis and drafting text. Claude
Sonnet 5.5 is also one of the evaluated baselines. All labels for the real-notebook test set
were made by hand, without LLMs.
