# Quant Auditor

IE624 course project: a locally fine-tuned multi-agent system that audits trading backtests
(by running diagnostic experiments) and extracts grounded facts from SEC filings.

**Read [`context.md`](context.md) first.** It is the single source of truth for scope,
contracts (section 6), data rules and team roles.

## Setup

```bash
uv venv && source .venv/bin/activate        # or python -m venv .venv
uv pip install -e ".[auditor,dev]"          # or pip install -e ".[auditor,dev]"
pytest                                      # A's tests + B's verification tests
ruff check .
```

## Layout

See `context.md` section 14. Ownership: `auditor/`, `strategy_gen/` = A; `extractor/`,
`training/` pipelines, `eval/`, `kaggle/` = B. `auditor/verification/` holds B's known-answer
tests for A's code; A (and A's coding assistant) does not edit them.

## Conventions

- Branches: `a/<feature>`, `b/<feature>`. Changes to `schemas/` or `context.md` section 6 go
  through a pull request reviewed by the other person.
- Every training/eval run reads a config (`training/configs/*.yaml`) and is logged in
  `training/runs.md`.
