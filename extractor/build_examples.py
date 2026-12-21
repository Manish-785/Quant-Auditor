"""Step 4: build extractor SFT/eval examples. Resumable (one small JSON per filing under data/extractor/work/).

Per filing: download -> strip inline XBRL -> best table per statement -> split to <=4K tokens ->
label by matching printed numbers to that filing's XBRL facts -> examples.
Splits (by company AND time, the design notes section 7):
  train               train companies, fiscal year <= CUTOFF_FY
  val                 val companies,   fiscal year <= CUTOFF_FY
  test_main           test companies,  fiscal year >  CUTOFF_FY   (new company, new year)
  test_known_company  train companies, fiscal year >  CUTOFF_FY   (known company, new year)
  (test companies <= CUTOFF_FY and val companies > CUTOFF_FY are dropped)

    SEC_USER_AGENT="Name email@x.com" python build_examples.py [--forms 10-K] [--limit-companies 5] [--workers 6]
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from common import (
    CONCEPTS,
    CUTOFF_FY,
    DATA,
    FY_END,
    FY_START,
    SEC,
    filing_url,
    list_filings,
    make_token_counter,
    pad_cik,
)
from filings import (
    chunk_from_record,
    chunk_from_text,
    chunk_record,
    extract_statements,
    split_to_fit,
)
from labels import label_chunk, scale_not_in_excerpt
from xbrl import extract_facts, fiscal_year

MAX_TOKENS = 4096
PROCESS_VERSION = 4          # bump when process() changes what it writes
SOURCES = ["common.py", "filings.py", "labels.py", "xbrl.py"]


def build_version(tok_name: str) -> str:
    """Identifies the code that labels a filing. A saved per-filing result is reused only if its version matches, so a
    change to chunking or labelling can never leave stale examples behind (2026-10-30)."""
    h = hashlib.sha256()
    here = pathlib.Path(__file__).resolve().parent
    for f in SOURCES:
        h.update((here / f).read_bytes().replace(b"\r\n", b"\n"))
    h.update(f"{INSTRUCTION}|{MAX_TOKENS}|{PROCESS_VERSION}|{tok_name}".encode())
    return h.hexdigest()[:16]
INSTRUCTION = (
    "Extract financial facts from this excerpt of an SEC filing. Return JSON: {\"facts\": [...]}. "
    "Allowed concepts: " + ", ".join(CONCEPTS) + ". For each fact give concept, value, scale, unit, period_start, "
    "period_end, period_label, source_span. value is the number as printed (commas removed, parentheses become a minus). "
    "scale is the multiplier from the scale line. source_span must be copied exactly from the excerpt. "
    "period_start and period_end are ISO dates; the fiscal-year line gives them for the filing's own year. "
    "Omit any concept that is not in the excerpt; never compute or infer a value.\n\n")
ANNUAL_DAYS = (350, 380)
_10K_FAMILY = re.compile(r"^10-K(T|405)?$")


def fiscal_periods(filings) -> dict:
    """accession -> (start, end) of each annual report's fiscal year, from EDGAR metadata only: end = the filing's
    reportDate, start = the day after the previous annual report's reportDate (10-K, 10-KT, 10-K405; amendments are
    not reports of a new period). start is None for a first report or when the gap is not about a year (a transition
    period). Many statements head their columns with years only ("2024 | 2023"), so without this line the model would
    have to guess the exact dates (2026-10-31: 12-21% of test excerpts show no end date)."""
    k = filings[filings["form"].astype(str).str.match(_10K_FAMILY) & (filings["report_date"].astype(str).str.len() == 10)]
    k = k.sort_values("report_date")
    out, prev = {}, None
    for acc, end in zip(k["accession"], k["report_date"]):
        start = None
        if prev is not None:
            gap = (datetime.date.fromisoformat(end) - datetime.date.fromisoformat(prev)).days
            if ANNUAL_DAYS[0] <= gap <= ANNUAL_DAYS[1]:
                start = (datetime.date.fromisoformat(prev) + datetime.timedelta(days=1)).isoformat()
        out[acc] = (start, end)
        prev = end
    return out


def prompt_text(chunk_text: str, filing: dict) -> str:
    end, start = filing.get("fy_end"), filing.get("fy_start")
    line = (f"Fiscal year of this filing: {start} to {end}.\n\n" if start else
            f"Fiscal year of this filing ends {end}.\n\n" if end else "")
    return INSTRUCTION + line + "Excerpt:\n" + chunk_text


def split_of(company_split: str, fy: int):
    after = fy > CUTOFF_FY
    return {("train", False): "train", ("val", False): "val", ("test", True): "test_main",
            ("train", True): "test_known_company"}.get((company_split, after))


def label_filing(chunks, facts, co, filing, split, fy, count, stats) -> list:
    """Label every chunk of one filing; keep chunks with >= 1 verified fact that show the filing's own year."""
    examples = []
    for part in chunks:
        stats["chunks"] += 1
        stats["scale_missing"] += "scale_missing" in part.flags
        stats[f"kind_{part.kind}"] += 1
        if scale_not_in_excerpt(part, facts):
            stats["dropped: scale not in the excerpt"] += 1
            continue
        labelled = label_chunk(part, facts, filing["form"], stats)
        if filing["form"] == "10-K":                   # a 10-K reports years: drop quarter / 6-month facts (Q4 columns)
            annual = [f for f in labelled if f["period_start"] is None or ANNUAL_DAYS[0] <=
                      (datetime.date.fromisoformat(f["period_end"]) - datetime.date.fromisoformat(f["period_start"])).days
                      <= ANNUAL_DAYS[1]]
            stats["dropped facts: not a full year"] += len(labelled) - len(annual)
            labelled = annual
        if not labelled:
            stats["chunks_with_no_labels"] += 1
            continue                                   # keep only chunks with >=1 verified fact
        latest = max(f["period_end"] for f in labelled)
        if fiscal_year(latest) != fy:
            # quarterly-data, parent/guarantor or restatement tables of an earlier year (2026-10-30)
            stats["dropped: not the filing's own year"] += 1
            continue
        if filing.get("fy_end"):                       # the fiscal-year line must describe the target's own dates
            if latest != filing["fy_end"]:
                stats["dropped: period end differs from EDGAR reportDate"] += 1
                continue
            starts = {f["period_start"] for f in labelled if f["period_end"] == latest and f["period_start"]}
            if starts and starts != {filing.get("fy_start")}:
                stats["dropped: period start differs from EDGAR (or unknown)"] += 1
                continue
        examples.append({
            "id": f"extract-{co['cik']}-{filing['accession']}-{part.kind}-{len(examples)}",
            "task": "extract", "prompt": prompt_text(part.text, filing), "target": {"facts": labelled},
            "meta": {"split": split, "group": co["cik"], "fy": fy, "kind": part.kind, "tokens": count(part.text),
                     "filing": {"form": filing["form"], "filed_date": filing["filed_date"], "accession": filing["accession"]}}})
    return examples


def stored_chunks(old: dict):
    """Chunks saved by an earlier run, so a labelling change needs no new download. Results written before chunks
    were stored are rebuilt from their examples' text (chunks that had no label then are not in them)."""
    if old.get("chunks") is not None:
        return [chunk_from_record(d) for d in old["chunks"]]
    if old.get("examples"):
        return [chunk_from_text(e["meta"]["kind"], e["prompt"].split("Excerpt:\n", 1)[1]) for e in old["examples"]]
    return None


def process(sec, co, filing, facts_all, count, work, version, refetch=False):
    out_path = work / f"{co['cik']}_{filing['accession']}.json"
    old = None
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old.get("build_version") == version:
            return old
    fy = fiscal_year(filing["report_date"])          # Jan 1-7 period ends count in the previous year (xbrl.fiscal_end)
    split = split_of(co["split"], fy)
    res = {"examples": [], "stats": {}, "skipped": None, "build_version": version}
    facts = facts_all[facts_all["accn"] == filing["accession"]]
    if split is None or not (FY_START <= fy <= FY_END):
        res["skipped"] = "out of split/time range"
    elif facts.empty:
        res["skipped"] = "no xbrl facts for accession"
    else:
        chunks = None if (old is None or refetch) else stored_chunks(old)
        res["source"] = "download" if chunks is None else "stored chunks"
        if chunks is None:
            try:
                html = sec.get(filing_url(co["cik"], filing["accession"], filing["primary_doc"]), cache=False)
            except FileNotFoundError:
                html = None
            if html is not None:
                chunks = [part for ch in extract_statements(html) for part in split_to_fit(ch, MAX_TOKENS, count)]
        if chunks is None:
            res["skipped"] = "no document"
        else:
            stats = Counter()
            res["examples"] = label_filing(chunks, facts, co, filing, split, fy, count, stats)
            res["chunks"] = [chunk_record(c) for c in chunks]
            res["stats"] = dict(stats)
    out_path.write_text(json.dumps(res, default=str))
    return res


def safe_process(sec, co, filing, facts_all, count, work, version, refetch=False):
    """One bad filing must not kill a multi-hour run: record the failure and move on (a re-run retries it)."""
    try:
        return process(sec, co, filing, facts_all, count, work, version, refetch)
    except Exception as e:
        return {"failed": f"{co['cik']} {filing['accession']} {filing['primary_doc']}: {e!r}"[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", default="10-K", help="comma list: 10-K,10-Q (start with 10-K only)")
    ap.add_argument("--limit-companies", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refetch", action="store_true", help="download filings again instead of relabelling stored chunks")
    a = ap.parse_args()
    sec, (count, tok_name) = SEC(), make_token_counter()
    version = build_version(tok_name)
    print("token counter:", tok_name, "| build version:", version)
    cos = pd.read_csv(DATA / "extractor" / "companies.csv", dtype={"cik": str})
    if a.limit_companies:
        cos = cos.groupby("split").head(max(1, a.limit_companies // 3)).head(a.limit_companies)
    work = DATA / "extractor" / "work"
    work.mkdir(parents=True, exist_ok=True)
    forms = set(a.forms.split(","))
    jobs = []
    for _, co in cos.iterrows():
        fl = list_filings(sec, co["cik"])
        periods = fiscal_periods(fl)
        fl = fl[fl["form"].isin(forms) & (fl["filed_date"] >= f"{FY_START}-01-01")]
        fl = fl.assign(fy_start=[periods.get(a, (None, None))[0] for a in fl["accession"]],
                       fy_end=[periods.get(a, (None, None))[1] for a in fl["accession"]])
        facts = extract_facts(sec.json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{pad_cik(co['cik'])}.json"), keep_all_tags=True)
        jobs += [(co, f, facts) for f in fl.to_dict("records")]
    print(len(jobs), "filings to process")
    done, failed = 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(lambda j: safe_process(sec, j[0], j[1], j[2], count, work, version, a.refetch), jobs):
            done += 1
            if "failed" in res:
                failed.append(res["failed"])
            if done % 100 == 0:
                print(f"{done}/{len(jobs)}  failed so far: {len(failed)}")
    (DATA / "extractor" / "failed.txt").write_text("\n".join(failed))
    print(f"{len(failed)} filings failed (listed in failed.txt). Re-run the same command to retry only those." if failed else "no failures")
    summary = merge(work, DATA / "extractor", version, {f"{j[0]['cik']}_{j[1]['accession']}" for j in jobs})
    print(json.dumps(summary, indent=2))


def merge(work, outdir, version, wanted=None) -> dict:
    """Split files from the per-filing results of THIS build version (and, if given, of this run's filings only)."""
    files = {k: open(outdir / f"{k}.jsonl", "w") for k in ["train", "val", "test_main", "test_known_company"]}
    tot, counts = Counter(), Counter()
    for p in sorted(work.glob("*.json")):
        if wanted is not None and p.stem not in wanted:
            counts["ignored: not in this run"] += 1
            continue
        r = json.loads(p.read_text())
        if r.get("build_version") != version:
            counts["ignored: other build version"] += 1
            continue
        tot.update(r.get("stats", {}))
        if r.get("skipped"):
            counts["skipped: " + r["skipped"]] += 1
        for ex in r["examples"]:
            files[ex["meta"]["split"]].write(json.dumps(ex) + "\n")
            counts[ex["meta"]["split"]] += 1
    for f in files.values():
        f.close()
    summary = {"build_version": version,
               "examples_per_split": {k: v for k, v in counts.items() if not k.startswith(("skipped", "ignored"))},
               "skipped": {k: v for k, v in counts.items() if k.startswith("skipped")},
               "ignored": {k: v for k, v in counts.items() if k.startswith("ignored")}, "label_stats": dict(tot)}
    (outdir / "build_stats.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()