"""The pipeline experiment (the design notes section 9, headline): fundamental strategies on facts read by the extractor vs
facts read without error, and how injected extraction errors propagate into backtest results.

    python scripts/run_pipeline.py --outputs runs/kaggle-extractor-pipeline/extractor_runs/sft_pipeline.jsonl
    python scripts/run_pipeline.py --instances 4 --quick            # development: gold vs injected only

Tables (same 10-Ks: every 10-K of the 50 companies the extractor never trained on, data/extractor/pipeline_final.jsonl):
  gold       an error-free extractor: the XBRL values printed in the excerpts (the targets)
  extractor  the fine-tuned extractor's outputs (--outputs; a base-model run can be added with --outputs-base)
  xbrl       Arpita's XBRL table (one preferred tag per concept) for the same filings: the pipeline without extraction
  inj/<kind>/<rate>/<rep>  gold with controlled errors (pipeline.inject)
Strategies: annual quality_roe / profitability (pipeline.strategies) on the companies of that set that were liquid in
2010, 2013-2025, --instances sampled settings each. Every run is compared with the same instance on gold: change in
net Sharpe (reported period), annual return, and holdings distance (half the mean absolute weight difference).
Writes runs/pipeline/<name>/{results.csv,summary.json,fact_errors.json} and report/tables/pipeline.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "extractor")]

from auditor.fundamentals import LIQUID_2010, load_fund_prices  # noqa: E402
from auditor.metrics import sharpe  # noqa: E402
from pipeline.inject import KINDS, inject  # noqa: E402
from pipeline.strategies import PIPELINE_TEMPLATES, instance, run  # noqa: E402
from pipeline.tables import facts_table, load_examples, load_outputs, xbrl_table  # noqa: E402

USED = ["NetIncomeLoss", "StockholdersEquity", "GrossProfit", "Assets"]       # what the two strategies read
RATES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
START, END = "2013-01-01", "2025-12-31"
_STATE = {}


def _init(tables, prices, universe):
    _STATE.update(tables=tables, prices=prices, universe=universe)


def _metrics(inst, res):
    rs = inst.report_start()
    r = res.net_returns[rs:]
    return {"sharpe": float(sharpe(r)), "ann_return": float((1 + r).prod() ** (252 / max(1, len(r))) - 1)}, res.weights


def _one(job):
    tname, seed = job
    st = _STATE
    inst = instance(PIPELINE_TEMPLATES[tname], seed, st["universe"], START, END)
    out, gold_w, gold_m = [], None, None
    for cond, table in st["tables"].items():
        m, w = _metrics(inst, run(inst, st["prices"], table))
        if cond == "gold":
            gold_w, gold_m = w, m
        dist = float(0.5 * (w.reindex(index=gold_w.index, columns=gold_w.columns).fillna(0) - gold_w).abs().sum(axis=1).mean())
        out.append({"template": tname, "seed": seed, "condition": cond, **m, "d_sharpe": m["sharpe"] - gold_m["sharpe"],
                    "d_ann_return": m["ann_return"] - gold_m["ann_return"], "holdings_distance": dist,
                    "top_k": inst.params["TOP_K"], "smooth": inst.params["SMOOTH"], "fill": inst.default_knobs["fill"],
                    "cost_model": inst.default_knobs["cost_model"]})
    return out


def fact_errors(gold, other):
    """Fact-level differences on the concepts the strategies read: missing, wrong value, wrong sign, extra."""
    k = ["accession", "concept", "period_end"]
    annual = lambda t: t[t["concept"].isin(USED) & (t["duration_days"].isna() | t["duration_days"].between(350, 380))]
    g = annual(gold)[k + ["value"]].drop_duplicates(k)                     # flows: the full year (10-K XBRL also has Q4)
    o = annual(other)[k + ["value"]].drop_duplicates(k)
    j = g.merge(o, on=k, how="outer", suffixes=("_gold", "_other"), indicator=True)
    both = j[j["_merge"] == "both"]
    rel = (both["value_other"] - both["value_gold"]).abs() / both["value_gold"].abs().clip(lower=1)
    out = {"gold_facts": int(len(g)), "missing": int((j["_merge"] == "left_only").sum()),
           "extra": int((j["_merge"] == "right_only").sum()), "matched": int(len(both)),
           "wrong_value": int((rel > 1e-6).sum()), "wrong_sign_only": int(((both["value_other"] + both["value_gold"]).abs() < 1e-6).sum() - (both["value_gold"] == 0).sum()),
           "scale_off_1000": int(((rel > 1e-6) & (np.isclose((both["value_other"] / both["value_gold"].replace(0, np.nan)).abs(), 1000, rtol=1e-3)
                                                  | np.isclose((both["value_other"] / both["value_gold"].replace(0, np.nan)).abs(), 0.001, rtol=1e-3))).sum())}
    out["error_rate"] = round((out["missing"] + out["wrong_value"]) / max(1, out["gold_facts"]), 4)
    return out


def summarize(df):
    rng = np.random.default_rng(0)
    rows = []
    for cond, g in df.groupby("condition", sort=False):
        d = g["d_sharpe"].to_numpy()
        boots = [np.abs(rng.choice(d, len(d))).mean() for _ in range(1000)]
        rows.append({"condition": cond, "runs": len(g), "mean_sharpe": round(g["sharpe"].mean(), 3),
                     "mean_d_sharpe": round(d.mean(), 3), "mean_abs_d_sharpe": round(np.abs(d).mean(), 3),
                     "abs_d_ci": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                     "share_abs_d_over_0.1": round(float((np.abs(d) > 0.1).mean()), 3),
                     "mean_holdings_distance": round(g["holdings_distance"].mean(), 3)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/extractor/pipeline_final.jsonl")
    ap.add_argument("--outputs", help="extractor outputs (eval run file) on the pipeline set")
    ap.add_argument("--outputs-base", help="optional: base model outputs on the pipeline set")
    ap.add_argument("--instances", type=int, default=20, help="sampled settings per template")
    ap.add_argument("--reps", type=int, default=3, help="injection seeds per rate")
    ap.add_argument("--quick", action="store_true", help="injection curve with mixed errors only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--seeds", help="a:b: only these instance seeds (to split a run); --merge combines the parts")
    ap.add_argument("--merge", action="store_true", help="summarise runs/pipeline/<name>/part_*.csv")
    a = ap.parse_args()
    t0 = time.time()
    prices = load_fund_prices()
    days = pd.DatetimeIndex(sorted(prices.index.get_level_values("date").unique()))
    cos = pd.read_csv(ROOT / "data/extractor/companies.csv", dtype={"cik": str})
    tickers = dict(zip(cos["cik"], cos["ticker"]))
    examples = load_examples(ROOT / a.data)
    gold = facts_table(examples, days, tickers)
    universe = sorted(set(gold["ticker"]) & set(LIQUID_2010))
    tables = {"gold": gold}
    errors = {}
    if a.outputs:
        tables["extractor"] = facts_table(examples, days, tickers, outputs=load_outputs(ROOT / a.outputs))
        errors["extractor"] = fact_errors(gold, tables["extractor"])
    if a.outputs_base:
        tables["base"] = facts_table(examples, days, tickers, outputs=load_outputs(ROOT / a.outputs_base), source="base")
        errors["base"] = fact_errors(gold, tables["base"])
    tables["xbrl"] = xbrl_table(accessions=gold["accession"].unique())
    errors["xbrl"] = fact_errors(gold, tables["xbrl"])
    for kind in ["mix"] + ([] if a.quick else list(KINDS)):
        for rate in (RATES if kind == "mix" else (0.1,)):
            for rep in range(a.reps):
                tables[f"inj/{kind}/{rate}/{rep}"] = inject(gold, rate, kind, seed=1000 * rep + int(rate * 1000), concepts=USED)
    print(f"{len(examples)} examples, {gold['accession'].nunique()} filings, {len(universe)} liquid companies, "
          f"{len(tables)} tables; fact errors: {json.dumps(errors)}", flush=True)
    out = ROOT / "runs" / "pipeline" / a.name
    out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        df = pd.concat([pd.read_csv(p) for p in sorted(out.glob("part_*.csv"))], ignore_index=True)
    else:
        lo, hi = (map(int, a.seeds.split(":")) if a.seeds else (0, a.instances))
        jobs = [(t, s) for t in PIPELINE_TEMPLATES for s in range(lo, hi)]
        rows = []
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(tables, prices, universe)) as ex:
            for i, res in enumerate(ex.map(_one, jobs), 1):
                rows += res
                print(f"  {i}/{len(jobs)} instances ({time.time() - t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows)
        if a.seeds:
            df.to_csv(out / f"part_{lo:03d}_{hi:03d}.csv", index=False)
            print(f"part written; when all parts are done: --merge --name {a.name}")
            return
    df["group"] = df["condition"].str.replace(r"/\d+$", "", regex=True)       # injection reps pooled
    df.to_csv(out / "results.csv", index=False)
    summary = {"universe": universe, "period": [START, END], "instances_per_template": a.instances,
               "fact_errors": errors, "by_condition": summarize(df.assign(condition=df["group"])),
               "by_template": {t: summarize(g.assign(condition=g["group"])) for t, g in df.groupby("template")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["# Pipeline experiment: extraction errors -> backtest results", "",
             f"{len(universe)} companies (the extractor never trained on them), annual quality_roe / profitability, "
             f"{START[:4]}-{END[:4]}, {a.instances} settings each. Differences are against the same setting on the "
             "gold table (an error-free extractor). Injected rates apply to the facts the strategies read.", "",
             "| condition | runs | mean Sharpe | mean dSharpe | mean abs dSharpe [95% CI] | abs dSharpe > 0.1 | holdings distance |",
             "|---|---|---|---|---|---|---|"]
    for r in summary["by_condition"]:
        lines.append(f"| {r['condition']} | {r['runs']} | {r['mean_sharpe']} | {r['mean_d_sharpe']} | {r['mean_abs_d_sharpe']} "
                     f"[{r['abs_d_ci'][0]}, {r['abs_d_ci'][1]}] | {r['share_abs_d_over_0.1']:.0%} | {r['mean_holdings_distance']} |")
    lines += ["", "Fact-level differences from gold (concepts the strategies read):", "", "```", json.dumps(errors, indent=1), "```"]
    (ROOT / "report" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "report" / "tables" / f"pipeline_{a.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:len(summary["by_condition"]) + 6]))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
