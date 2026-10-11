# Prompted multi-turn baseline on Kaggle

The untrained `Qwen/Qwen3-4B-Instruct-2507` as a multi-turn auditor (context.md 6.5), to see
before any training whether it can use the tools, how often it raises false alarms, and how
long episodes are in tokens.

Files:
- `build_dataset.py` builds the private Kaggle Dataset `qa-auditor-baseline` into `build/`
  (gitignored): code, the price and spread caches, the test-template items, a set of real
  development notebooks (never the 30 audited ones) and the pinned library versions. It copies
  an explicit list of paths only; `.env` never goes in.
- `baseline.ipynb` is the Kaggle notebook: two Python environments (tools with the pinned
  versions, vLLM), the model server on one T4, then four runs: a 2-episode smoke test; the
  test pairs with tools; the same pairs code-only; the real notebooks code-only.

## Steps

1. Build the bundle (needs the cloned notebook repositories for the real notebooks; without
   `--repos` it builds without them):

       python kaggle/baseline/build_dataset.py --repos <notebook repos dir> --kaggle-user <you>

2. Upload `build/qa-auditor-baseline.zip` as a new **private** Kaggle Dataset named
   `qa-auditor-baseline` (kaggle.com → Datasets → New Dataset; Kaggle unzips it), or
   `kaggle datasets create -p kaggle/baseline/build/qa-auditor-baseline`.
3. New notebook → File → Import notebook → `baseline.ipynb`. Settings: Accelerator
   **GPU T4 x2**, Internet **on**; Add data → your `qa-auditor-baseline`. Run all.
4. Download `/kaggle/working/runs.zip` and unzip it into `runs/kaggle-baseline/` in the repo
   (`runs/` is for local results).

## Knobs (first code cell)

- `PAIRS_PER_TYPE` (default 6): 9 flaw combinations × 6 pairs × 2 items = 108 episodes per run.
- `WORKERS` (default 4): episodes in parallel; the tools run the code on the CPU.
- `VLLM_VERSION` (default latest): if vLLM fails on the T4, pin the version Arpita's training
  notebook uses.

Runs resume: re-running a cell skips the episodes already written to `/kaggle/working/runs`.
