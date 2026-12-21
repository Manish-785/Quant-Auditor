"""Pipeline experiment, audit side: PUBLICATION_LAG evidence on gold / extractor / XBRL fundamentals (pipeline.audit).

    python scripts/run_pipeline_audit.py --outputs runs/kaggle-extractor-pipeline/sft_pipeline.jsonl --seeds 0:10
    python scripts/run_pipeline_audit.py --merge

Per template and seed: one PUBLICATION_LAG pair per table. Reports, per table, the share of pairs whose severity label
equals gold's, the mean |change| in the measured effect, and how often the truncation test fires on the flawed item
(and never on the control). Writes runs/pipeline/<name>/audit_*.csv and report/tables/pipeline_audit_<name>.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "extractor")]

from auditor.fundamentals import LIQUID_2010, load_fund_prices  # noqa: E402
from pipeline.audit import lag_pair, restricted  # noqa: E402
from pipeline.strategies import PIPELINE_TEMPLATES  # noqa: E402
from pipeline.tables import facts_table, load_examples, load_outputs, xbrl_table  # noqa: E402

START, END = "2013-01-01", "2025-12-31"
_S = {}


def _init(tables, prices, universe):
    _S.update(tables=tables, prices=prices, templates={n: restricted(t, universe, START, END)
                                                        for n, t in PIPELINE_TEMPLATES.items()})


def _job(job):
    name, seed = job
    rows = []
    for cond, table in _S["tables"].items():
        r = lag_pair(_S["templates"][name], seed, _S["prices"], table)
        rows.append({"template": name, "seed": seed, "condition": cond, **r})
    return rows


def report(df, name):
    ok = df[df["error"].isna()] if "error" in df else df
    gold = ok[ok["condition"] == "gold"].set_index(["template", "seed"])
    lines = ["# Pipeline audit: PUBLICATION_LAG evidence on extracted vs gold fundamentals", "",
             f"{gold.shape[0]} pairs per table (annual quality_roe / profitability, {START[:4]}-{END[:4]}). "
             "Severity = the auditor's label (measured lag effect vs its true fix); truncation = share of cut dates "
             "whose earlier decisions change (the tool that shows the lag).", "",
             "| table | pairs | same severity as gold | mean abs change in effect (Sharpe) | severity counts (high/medium/low) "
             "| truncation fires on flawed | fires on control |", "|---|---|---|---|---|---|---|"]
    for cond, g in ok.groupby("condition", sort=False):
        g = g.set_index(["template", "seed"])
        both = g.index.intersection(gold.index)
        same = (g.loc[both, "severity"] == gold.loc[both, "severity"]).mean()
        d = (g.loc[both, "delta"] - gold.loc[both, "delta"]).abs().mean()
        sev = g["severity"].value_counts()
        lines.append(f"| {cond} | {len(g)} | {same:.0%} | {d:.3f} | {sev.get('high', 0)}/{sev.get('medium', 0)}/{sev.get('low', 0)} "
                     f"| {(g['trunc_flawed'] > 0).mean():.0%} | {(g['trunc_control'] > 0).mean():.0%} |")
    if "error" in df:
        lines += ["", f"Degenerate pairs (skipped): {int(df['error'].notna().sum())}"]
    path = ROOT / "report" / "tables" / f"pipeline_audit_{name}.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/extractor/pipeline_final.jsonl")
    ap.add_argument("--outputs", default="runs/kaggle-extractor-pipeline/sft_pipeline.jsonl")
    ap.add_argument("--seeds", default="0:10")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    out = ROOT / "runs" / "pipeline" / a.name
    out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        df = pd.concat([pd.read_csv(p) for p in sorted(out.glob("audit_[0-9]*.csv"))], ignore_index=True)
        df.to_csv(out / "audit_results.csv", index=False)
        return report(df, a.name)
    t0 = time.time()
    prices = load_fund_prices()
    days = pd.DatetimeIndex(sorted(prices.index.get_level_values("date").unique()))
    cos = pd.read_csv(ROOT / "data/extractor/companies.csv", dtype={"cik": str})
    tickers = dict(zip(cos["cik"], cos["ticker"]))
    examples = load_examples(ROOT / a.data)
    gold = facts_table(examples, days, tickers)
    tables = {"gold": gold, "extractor": facts_table(examples, days, tickers, outputs=load_outputs(ROOT / a.outputs)),
              "xbrl": xbrl_table(accessions=gold["accession"].unique())}
    universe = sorted(set(gold["ticker"]) & set(LIQUID_2010))
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(t, s) for t in PIPELINE_TEMPLATES for s in range(lo, hi)]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(tables, prices, universe)) as ex:
        for i, r in enumerate(ex.map(_job, jobs), 1):
            rows += r
            print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out / f"audit_{lo:03d}_{hi:03d}.csv", index=False)
    print(f"written; when all parts are done: --merge --name {a.name}")


if __name__ == "__main__":
    main()
