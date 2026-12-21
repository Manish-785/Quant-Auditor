"""Tests for scripts/check_extractor_data.py: the clean output of Arpita's pipeline (on the synthetic filing of
test_extractor.py) passes; every check fails on a defect planted on purpose.

    python extractor/tests/test_check_extractor_data.py      (or pytest)
"""
import copy
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                 # extractor/
sys.path.insert(0, str(HERE.parents[2] / "scripts"))     # scripts/
sys.path.insert(0, str(HERE.parent))                     # extractor/tests/ (synthetic filing)

import check_extractor_data as C
import pandas as pd
from build_examples import prompt_text
from filings import extract_statements, split_to_fit
from finalize_extractor_data import finalize
from labels import label_chunk
from test_extractor import FACTS, HTML

# one filing per split: (split, cik, accession, years back, filed)
PLAN = [("train", "0000000001", "0000000001-23-000001", 1, "2023-11-03"),
        ("test_known_company", "0000000001", "0000000001-24-000002", 0, "2024-11-01"),
        ("val", "0000000002", "0000000002-23-000003", 1, "2023-11-03"),
        ("test_main", "0000000003", "0000000003-24-000004", 0, "2024-11-01")]


def shift(x, years):
    return None if x is None or pd.isna(x) else (pd.Timestamp(x) - pd.DateOffset(years=years)).strftime("%Y-%m-%d")


def build():
    """Examples exactly as build_examples.process + finalize_extractor_data.finalize write them; XBRL rows to match."""
    data, xbrl_rows = {s: [] for s in C.SPLITS}, []
    for split, cik, acc, back, filed in PLAN:
        facts = FACTS.assign(start=FACTS["start"].map(lambda x, back=back: shift(x, back)),
                             end=FACTS["end"].map(lambda x, back=back: shift(x, back)), accn=acc)
        for ch in extract_statements(HTML):
            for part in split_to_fit(ch, 4096, lambda t: len(t) // 3):
                lab = label_chunk(part, facts, "10-K", {})
                if lab:
                    ex = {"id": f"extract-{cik}-{acc}-{part.kind}-{len(data[split])}", "task": "extract",
                          "prompt": prompt_text(part.text, {"fy_start": shift("2023-10-01", back), "fy_end": shift("2024-09-28", back)}),
                          "target": {"facts": lab},
                          "meta": {"split": split, "group": cik, "fy": 2024 - back, "kind": part.kind, "tokens": 0,
                                   "filing": {"form": "10-K", "filed_date": filed, "accession": acc}}}
                    data[split].append(finalize(ex, True))
        xbrl_rows += [{"cik": cik, "concept": r.concept, "value": r.val, "period_start": r.start, "period_end": r.end,
                       "accession": acc, "tag": r.concept} for r in facts.itertuples()]
    return data, xbrl_rows


def xbrl_index(rows):
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t) / "f.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return C.load_xbrl(p)


def results(data, xbrl_rows=None, **kw):
    rep = C.run(data, xbrl=xbrl_index(xbrl_rows) if xbrl_rows else None, **kw)
    return {r["check"]: r for r in rep.rows}


def st(res, start):
    hits = [r for k, r in res.items() if k.startswith(start)]
    assert len(hits) == 1, (start, [k for k in res])
    return hits[0]["status"]


def fails(res):
    return sorted(k for k, r in res.items() if r["status"] == "FAIL")


def first(data, split="train", concept=None):
    for e in data[split]:
        for f in e["target"]["facts"]:
            if concept is None or f["concept"] == concept:
                return e, f
    raise AssertionError(concept)


# ------------------------------------------------------------------------------------------------ tests
def test_printed_number():
    p = C.printed_number
    assert p("(1,234)") == (-1234.0, 0) and p("$ 6.11") == (6.11, 2) and p("−5") == (-5.0, 0) and p("1234") == (1234.0, 0)
    assert p("12%") is None and p("—") is None and p("(1,234") is None and p("1,23") is None and p("Net sales") is None


def test_clean_pipeline_output_passes():
    data, xr = build()
    assert all(data[s] for s in C.SPLITS)
    res = results(data, xr)
    assert fails(res) == [], fails(res)
    assert st(res, "values match XBRL") == "PASS"
    assert st(res, "printed sign differs from XBRL") == "INFO"    # capex printed (9,447), XBRL +9447: allowed (magnitudes)
    assert st(res, "token counts") == "SKIP" and st(res, "company split agrees") == "SKIP"


def test_company_in_two_splits_and_csv_disagreement():
    data, _ = build()
    for e in data["val"]:
        e["meta"]["group"] = "0000000001"                        # val example from a train company
    res = results(data)
    assert st(res, "no CIK in more than one company split") == "FAIL"
    data, _ = build()
    res = results(data, companies={"0000000001": "train", "0000000002": "test", "0000000003": "test"})
    assert st(res, "company split agrees with companies.csv") == "FAIL"


def test_time_split_violations():
    data, _ = build()
    data["train"].append(copy.deepcopy(data["test_known_company"][0]))   # a FY2024 filing of a train company in train
    data["train"][-1]["meta"]["split"] = "train"
    data["train"][-1]["id"] += "-moved"
    res = results(data)
    assert st(res, "train/val end at FY2023") == "FAIL"
    assert st(res, "post-cutoff filings of train companies only in test_known_company") == "FAIL"
    assert st(res, "no filing in more than one split") == "FAIL"
    data, _ = build()
    data["train"][0]["meta"]["fy"] = 2022                       # meta.fy disagrees with the dates
    assert st(results(data), "meta.fy agrees") == "WARN"


def test_leakage_patterns():
    for planted, check in [('<ix:nonFraction name="us-gaap:Revenues" contextRef="c-1" decimals="-6">391,035</ix:nonFraction>', "no ix: element"),
                           ('Net sales contextref="c1"', "no xbrl attribute"), ("us-gaap:Revenues", "no xbrl prefix"),
                           ("dei EntityRegistrantName Apple --09-28", "no dei / hidden-header field"),
                           ("<td>391,035</td>", "no html tag"), ('style="display:none"', "no hidden style")]:
        data, _ = build()
        data["val"][0]["prompt"] += "\n" + planted
        res = results(data)
        assert st(res, check) == "FAIL", (planted, check)
    data, _ = build()
    assert all(st(results(data), k) == "PASS" for k in ["no ix: element", "no xbrl attribute", "no html tag"])


def test_contract_defects():
    cases = [
        (lambda e, f: e["target"].update(filing={"form": "10-K"}), None, "target is only {facts}"),
        (lambda e, f: f.update(period_start="2023-01-01"), "Assets", "period_start null for balance-sheet facts"),
        (lambda e, f: f.update(period_label="FY2022"), "Revenues", "period_label derived from the dates"),
        (lambda e, f: f.update(concept="SalesRevenueNet"), "Revenues", "revenue tags mapped"),
        (lambda e, f: f.update(concept="Goodwill"), "Revenues", "concept is one of the 22"),
        (lambda e, f: f.update(scale=1000), "Revenues", "scale matches the excerpt's scale line"),
        (lambda e, f: f.update(scale=1000000), "EarningsPerShareBasic", "per-share scale is 1"),
        (lambda e, f: f.update(unit="USD"), "EarningsPerShareDiluted", "unit"),
        (lambda e, f: f.update(value=-f["value"]), "PaymentsToAcquirePropertyPlantAndEquipment", "value keeps the printed sign"),
        (lambda e, f: f.update(value="391035"), "Revenues", "value is a finite number"),
        (lambda e, f: f.update(filed_date="2024-01-01"), "Revenues", "fact keys are exactly"),
        (lambda e, f: e["meta"]["filing"].update(filed_date="2023-09-01"), "Revenues", "period_end not after the filing date"),
    ]
    for mutate, concept, check in cases:
        data, _ = build()
        e, f = first(data, "train", concept)
        mutate(e, f)
        res = results(data)
        assert st(res, check) == "FAIL", (check, res[[k for k in res if k.startswith(check)][0]])


def test_label_clash_from_52_53_week_years():
    data, _ = build()
    e1, f1 = first(data, "train", "Revenues")
    e2 = copy.deepcopy(e1)
    e2["id"] += "-b"
    e2["meta"]["filing"]["accession"] = "0000000001-23-000009"
    for f, (s, t) in zip([f1, e2["target"]["facts"][0]], [("2022-01-03", "2023-01-01"), ("2023-01-02", "2023-12-31")]):
        f.update(period_start=s, period_end=t, period_label="FY2023")
    e2["target"]["facts"] = e2["target"]["facts"][:1]
    data["train"].append(e2)
    res = results(data)
    assert st(res, "one period per label within a company") == "FAIL"
    assert st(res, "one period tagged with end dates a few days apart") == "INFO"
    assert st(res, "periods ending Jan 1-7") == "INFO"
    assert st(res, "period_label derived from the dates") == "FAIL"     # 2023-01-01 is FY2022 under the rule


def test_grounding_defects():
    data, xr = build()
    e, f = first(data, "train", "Revenues")
    f["source_span"] = "Net sales | 391,035 | 999"
    assert st(results(data), "every source_span is a whole row") == "FAIL"
    data, xr = build()
    e, f = first(data, "train", "Revenues")
    f["source_span"] = "Net sales | 391,035"                     # a substring of the row, not the row
    assert st(results(data), "every source_span is a whole row") == "FAIL"
    data, xr = build()
    e, f = first(data, "train", "Revenues")
    f["value"] = 391036
    assert st(results(data), "every source_span contains the printed number") == "FAIL"
    data, xr = build()
    for r in xr:
        if r["concept"] == "Revenues" and r["accession"].endswith("000001"):
            r["value"] += 2e6                                    # 2 million off at scale 1e6: outside 0.5 x scale
    assert st(results(data, xr), "values match XBRL") == "FAIL"
    data, xr = build()
    xr = [r for r in xr if r["concept"] != "Assets"]
    assert st(results(data, xr), "no XBRL fact") == "WARN"
    data, xr = build()
    for r in xr:
        if r["concept"] == "EarningsPerShareBasic":
            r["value"] = 6.12                                    # printed 6.11: inside 0.5 x scale, outside printed precision
    res = results(data, xr)
    assert st(res, "values match XBRL") == "FAIL"
    assert res[[k for k in res if k.startswith("mismatches that would pass")][0]]["detail"] == "4"


def test_nci_equity_match_only_where_the_filing_lacks_the_main_tag():
    nci = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    data, xr = build()
    e, f = first(data, "train", "Assets")
    f2 = dict(f, concept="StockholdersEquity")
    e["target"]["facts"].append(f2)
    acc = e["meta"]["filing"]["accession"]
    xr.append(dict(cik="0000000001", concept="StockholdersEquity", value=f["value"] * 1e6, period_start=None,
                   period_end=f["period_end"], accession=acc, tag=nci))
    assert st(results(data, xr), "equity matched through the total-equity-incl.-NCI tag") == "PASS"   # no parent tag: fallback ok
    xr.append(dict(cik="0000000001", concept="StockholdersEquity", value=1.0, period_start=None, period_end="2015-12-31",
                   accession="0000000001-16-000001", tag="StockholdersEquity"))                     # another filing: still ok
    assert st(results(data, xr), "equity matched through the total-equity-incl.-NCI tag") == "PASS"
    xr.append(dict(cik="0000000001", concept="StockholdersEquity", value=1.0, period_start=None, period_end="2015-12-31",
                   accession=acc, tag="StockholdersEquity"))                                      # this filing tags it
    assert st(results(data, xr), "equity matched through the total-equity-incl.-NCI tag") == "FAIL"


def test_duplicate_defects():
    data, _ = build()
    e, f = first(data, "train", "Revenues")
    e["target"]["facts"].append(dict(f))
    assert st(results(data), "no repeated (concept, period_start, period_end) within an example") == "FAIL"
    data, _ = build()
    e, f = first(data, "train", "Revenues")
    g = dict(f, period_start="2021-10-01", period_end="2022-09-30")      # another period, same label
    e["target"]["facts"].append(g)
    res = results(data)
    assert st(res, "no two periods under one (concept, period_label)") == "FAIL"
    assert st(res, "targets are the filing's latest period only") == "WARN"
    data, _ = build()
    e, f = first(data, "train", "NetIncomeLoss")
    e2 = next(x for x in data["train"] if x is not e)
    e2["target"]["facts"].append(dict(f, value=f["value"] + 1))
    assert st(results(data), "one amount per (concept, period) within a filing") == "FAIL"
    data, _ = build()                                        # same amount, other statement in thousands: not a conflict
    e, f = first(data, "train", "NetIncomeLoss")
    e2 = next(x for x in data["train"] if x is not e)
    e2["target"]["facts"].append(dict(f, value=f["value"] * 1000, scale=1000))
    res = results(data)
    assert st(res, "one amount per (concept, period) within a filing") == "PASS"
    data, _ = build()                                        # same amount printed with the other sign: presentation
    e, f = first(data, "train", "NetIncomeLoss")
    e2 = next(x for x in data["train"] if x is not e)
    e2["target"]["facts"].append(dict(f, value=-f["value"]))
    res = results(data)
    assert st(res, "one amount per (concept, period) within a filing") == "PASS"
    assert res[[k for k in res if k.startswith("same amount printed with opposite signs")][0]]["detail"] == "1"
    data, _ = build()
    data["train"][0]["meta"]["filing"]["filed_date"] = "2024-06-01"      # filed 8 months after the period end
    assert st(results(data), "latest target period ends <= 120 days") == "WARN"


def test_lengths():
    data, _ = build()
    res = results(data, max_len=50)
    assert st(res, "estimated tokens") == "WARN" and st(res, "token counts") == "SKIP"


class FakeTokenizer:
    """Stands in for a Hugging Face tokenizer: one token per character of the rendered chat."""
    def apply_chat_template(self, msgs, tokenize=False):
        assert tokenize is False
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}


def test_token_counts_with_a_tokenizer():
    data, _ = build()
    longest = max(len(FakeTokenizer().apply_chat_template([{"role": "user", "content": e["prompt"]},
                                                           {"role": "assistant", "content": C.compact(e["target"])}]))
                  for exs in data.values() for e in exs)
    assert st(results(data, max_len=longest, tokenizer=FakeTokenizer()), "token counts") == "PASS"
    res = results(data, max_len=longest - 1, tokenizer=FakeTokenizer())
    assert st(res, "token counts") == "FAIL"


def test_cli_on_files_and_exit_code():
    data, xr = build()
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        for s, exs in data.items():
            (t / f"{s}_final.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exs), encoding="utf-8")
        pd.DataFrame(xr).to_csv(t / "x.csv.gz", index=False)
        pd.DataFrame([{"cik": p[1], "split": {"train": "train", "test_known_company": "train", "val": "val",
                                               "test_main": "test"}[p[0]]} for p in PLAN]).drop_duplicates().to_csv(t / "companies.csv", index=False)
        assert C.main(["--data", str(t), "--xbrl", str(t / "x.csv.gz"), "--json-out", str(t / "r.json")]) == 0
        rows = json.loads((t / "r.json").read_text())
        assert any(r["check"].startswith("company split agrees") and r["status"] == "PASS" for r in rows)
        bad = data["val"][0]
        bad["target"]["facts"][0]["period_label"] = "nonsense"
        (t / "val_final.jsonl").write_text("".join(json.dumps(e) + "\n" for e in data["val"]), encoding="utf-8")
        assert C.main(["--data", str(t)]) == 1


def test_companyfacts_folder_loader():
    from test_extractor import cf_json
    with tempfile.TemporaryDirectory() as d:
        (pathlib.Path(d) / "CIK0000000042.json").write_text(json.dumps(cf_json()))
        idx = C.load_xbrl(d)
    assert idx[("0000000042", "Revenues", "2022-01-01", "2022-12-31", "A1")] == [(100.0, "Revenues"), (100.0, "SalesRevenueNet")]
    assert idx[("0000000042", "Assets", "", "2022-12-31", "A1")] == [(500.0, "Assets")]



def test_leap_day_tagging_is_not_a_label_clash():
    data, _ = build()
    e1, f1 = first(data, "train", "Revenues")
    e2 = copy.deepcopy(e1)
    e2["id"] += "-b"
    e2["meta"]["filing"]["accession"] = "0000000001-23-000009"
    e2["target"]["facts"] = [dict(e2["target"]["facts"][0], period_start="2015-03-01", period_end="2016-02-29", period_label="FY2016")]
    f1.update(period_start="2015-03-01", period_end="2016-02-28", period_label="FY2016")
    data["train"].append(e2)
    res = results(data)
    assert st(res, "one period per label within a company") == "PASS"
    assert st(res, "one period tagged with end dates a few days apart") == "WARN"


def test_scale_line_earliest_mention_wins():
    head = "Instruction\n\nExcerpt:\n(In millions, except number of shares, which are reflected in thousands, and per-share amounts)\n2017 | 2016"
    assert C.expected_scales(head) == (1_000_000, 1_000)
    assert C.expected_scales("x\n\nExcerpt:\n(in thousands, except per share data)\nA | B") == (1_000, None)
    assert C.expected_scales("x\n\nExcerpt:\n(Dollars in millions; shares in thousands)\nA") == (1_000_000, 1_000)


def test_sec_cache_loader():
    import hashlib

    from test_extractor import cf_json
    with tempfile.TemporaryDirectory() as d:
        url = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000042.json"
        (pathlib.Path(d) / hashlib.sha1(url.encode()).hexdigest()).write_text(json.dumps(cf_json()))
        idx = C.load_xbrl(d, {"0000000042", "0000000043"})
    assert idx[("0000000042", "Assets", "", "2022-12-31", "A1")] == [(500.0, "Assets")]



def test_label_recall_flags_a_printed_but_unlabelled_fact():
    data, xr = build()
    assert st(results(data, xr), "label recall") == "PASS"
    e, f = first(data, "train", "Revenues")
    e["target"]["facts"].remove(f)                            # "Net sales | 391,035 | ..." stays in the prompt
    res = results(data, xr)
    assert st(res, "label recall") == "WARN" and res[[k for k in res if k.startswith("label recall")][0]]["detail"].startswith("1 of")



def test_fiscal_year_line_checked():
    data, _ = build()
    data["val"][0]["prompt"] = data["val"][0]["prompt"].replace("Fiscal year of this filing: 2022-10-01 to 2023-09-28.",
                                                                "Fiscal year of this filing: 2022-10-01 to 2023-09-30.")
    assert st(results(data), "fiscal-year line matches the latest target period") == "FAIL"
    data, _ = build()
    data["val"][0]["prompt"] = data["val"][0]["prompt"].replace("Fiscal year of this filing: 2022-10-01 to 2023-09-28.\n\n", "")
    assert st(results(data), "prompt has the fiscal-year line") == "FAIL"


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
