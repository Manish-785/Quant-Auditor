"""Pipeline extraction set (the design notes sections 4, 7, 9): every 10-K (FY2011-2025) of the 50 companies the extractor
never trained on (the 25 validation and 25 test companies), as extractor examples, for the error-propagation
experiment (`pipeline/`). Same chunks, labels, fiscal-year line and finalising as the training data
(`build_examples.label_filing`, `filter_mixed`, `finalize_extractor_data.finalize`), so the gold targets measure the
extractor's errors and the extractor's outputs become a second fundamentals table.

Validation companies are never trained on (only their loss is watched) and test companies never at all, so no year
of these companies leaks. Their pre-2024 test filings and post-2023 validation filings were skipped by the main build,
so their tables are downloaded here (resumable; tables of filings the main build stored are reused).

    SEC_USER_AGENT="Name email" python extractor/build_pipeline_set.py [--workers 6]
Writes data/extractor/pipeline_final.jsonl (+ pipeline_stats.json); per-filing results in data/extractor/pipeline_work/.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from build_examples import MAX_TOKENS, fiscal_periods, label_filing
from common import (
    DATA,
    FY_END,
    FY_START,
    SEC,
    filing_url,
    list_filings,
    make_token_counter,
    pad_cik,
)
from filings import chunk_from_record, chunk_record, extract_statements, split_to_fit
from filter_mixed import foreign_concepts
from finalize_extractor_data import finalize
from xbrl import extract_facts, fiscal_year

SPLIT = "pipeline"


def chunks_for(sec, co, filing, main_work, work, count):
    """Stored chunks (this run's or the main build's), else download the filing."""
    for p in (work / f"{co['cik']}_{filing['accession']}.json", main_work / f"{co['cik']}_{filing['accession']}.json"):
        if p.exists():
            r = json.loads(p.read_text())
            if r.get("chunks") is not None:
                return [chunk_from_record(d) for d in r["chunks"]], "stored"
    html = sec.get(filing_url(co["cik"], filing["accession"], filing["primary_doc"]), cache=False)
    return [part for ch in extract_statements(html) for part in split_to_fit(ch, MAX_TOKENS, count)], "download"


def one(sec, co, filing, facts_all, count, main_work, work):
    fy = fiscal_year(filing["report_date"])
    if not (FY_START <= fy <= FY_END):
        return {"skipped": "out of time range"}
    facts = facts_all[facts_all["accn"] == filing["accession"]]
    if facts.empty:
        return {"skipped": "no xbrl facts for accession"}
    try:
        chunks, source = chunks_for(sec, co, filing, main_work, work, count)
    except Exception as e:                                    # a re-run retries it
        return {"failed": f"{co['cik']} {filing['accession']}: {e!r}"[:300]}
    stats = Counter()
    examples = label_filing(chunks, facts, co, filing, SPLIT, fy, count, stats)
    res = {"source": source, "examples": examples, "stats": dict(stats), "chunks": [chunk_record(c) for c in chunks]}
    (work / f"{co['cik']}_{filing['accession']}.json").write_text(json.dumps(res, default=str))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sec, (count, _) = SEC(), make_token_counter()
    cos = pd.read_csv(DATA / "extractor" / "companies.csv", dtype={"cik": str})
    cos = cos[cos["split"].isin(["val", "test"])]
    main_work, work = DATA / "extractor" / "work", DATA / "extractor" / "pipeline_work"
    work.mkdir(parents=True, exist_ok=True)
    jobs = []
    for _, co in cos.iterrows():
        fl = list_filings(sec, co["cik"])
        periods = fiscal_periods(fl)
        fl = fl[(fl["form"] == "10-K") & (fl["filed_date"] >= f"{FY_START}-01-01")]
        fl = fl.assign(fy_start=[periods.get(x, (None, None))[0] for x in fl["accession"]],
                       fy_end=[periods.get(x, (None, None))[1] for x in fl["accession"]])
        facts = extract_facts(sec.json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{pad_cik(co['cik'])}.json"),
                              keep_all_tags=True)
        jobs += [(co.to_dict(), f, facts) for f in fl.to_dict("records")]
    print(len(jobs), "filings of", len(cos), "companies")
    results, counts, stats, failed = [], Counter(), Counter(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(lambda j: one(sec, j[0], j[1], j[2], count, main_work, work), jobs), 1):
            counts[r.get("source") or r.get("skipped") or "failed"] += 1
            if "failed" in r:
                failed.append(r["failed"])
            stats.update(r.get("stats", {}))
            results += r.get("examples", [])
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} {dict(counts)}", flush=True)
    kept = [finalize(e, True) for e in results if not foreign_concepts(e)]
    out = DATA / "extractor" / "pipeline_final.jsonl"
    out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept), encoding="utf-8")
    summary = {"filings": dict(counts), "examples": len(kept), "dropped_mixed": len(results) - len(kept),
               "companies": len({e["meta"]["group"] for e in kept}), "label_stats": dict(stats), "failed": failed[:20]}
    (DATA / "extractor" / "pipeline_stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("filings", "examples", "dropped_mixed", "companies")}, indent=1))
    if failed:
        print(len(failed), "filings failed; re-run the same command to retry them")


if __name__ == "__main__":
    main()
