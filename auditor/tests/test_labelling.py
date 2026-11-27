"""The real-notebook labelling pack's merge (scripts/merge_labels.py): agreement, settling
disagreements, and the label files in the format score_real_audit reads."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("openpyxl")

NO = {"simulates_pnl": "yes", "costs": "present", "same_bar_fill": "no", "lookahead_shift": "no",
      "fwd_label_overlap": "n.a.", "shuffled_cv": "n.a.", "full_sample_fit": "no",
      "in_sample_report": "no", "hindsight_universe": "no", "publication_lag": "n.a."}  # fmt: skip


def _pack(tmp: Path, answers: dict[str, dict[str, dict]]) -> None:
    from build_labelling_pack import write_sheet

    rows = [
        {"id": 101, "set": "new", "repo": "r", "notebook": "both1", "path": "r/b1.ipynb", "double_label": "yes"},
        {"id": 102, "set": "new", "repo": "r", "notebook": "both2", "path": "r/b2.ipynb", "double_label": "yes"},
        {"id": 103, "set": "new", "repo": "r", "notebook": "solo", "path": "r/s.ipynb", "double_label": "no"},
        {"id": 5, "set": "recheck", "repo": "enzoampil/fastquant", "notebook": "x",
         "path": "enzoampil_fastquant/examples/2020-05-10-backtest_multi_strategy.ipynb", "double_label": "no"},
    ]  # fmt: skip
    for r in rows:
        r["page"] = f"notebooks/{r['id']}.html"
    with (tmp / "assignment.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "set", "repo", "notebook", "path", "page",
                                           "labeller", "double_label", "similar_to"],
                           extrasaction="ignore")  # fmt: skip
        w.writeheader()
        w.writerows(rows)
    for who, by_id in answers.items():
        mine = [dict(r, labeller=who, **by_id[str(r["id"])]) for r in rows if str(r["id"]) in by_id]
        write_sheet(tmp / f"labels_{who}.xlsx", mine)


def _run(tmp: Path) -> dict:
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_labels.py"), "--pack",
                          str(tmp), "--out", str(tmp)], capture_output=True, text=True, check=True)  # fmt: skip
    return json.JSONDecoder().raw_decode(out.stdout)[0]


def test_agreement_disagreements_and_reference_files(tmp_path):
    fill = dict(NO, same_bar_fill="yes", evidence="l.40")
    _pack(tmp_path, {
        "a": {"101": dict(NO), "102": dict(fill), "103": dict(NO, costs="missing")},
        "b": {"101": dict(NO), "102": dict(NO), "5": dict(fill, costs="missing")},
    })  # fmt: skip
    s = _run(tmp_path)
    assert s["errors"] == 0 and s["double_labelled_complete"] == "2/2"
    assert s["disagreements"] == 1 and s["unsettled"] == 1
    agree = json.loads((tmp_path / "agreement.json").read_text())["columns"]
    assert agree["same_bar_fill"]["agree"] == 0.5 and agree["costs"]["agree"] == 1.0
    new = list(csv.DictReader((tmp_path / "audited_v2.csv").open()))
    assert [r["id"] for r in new] == ["101", "103"]  # 102 waits for its disagreement
    assert new[1]["ref_costs_missing"] == "True" and new[0]["ref_leakage"] == "no"
    # settle it: fill is yes
    dis = list(csv.DictReader((tmp_path / "disagreements.csv").open()))
    dis[0]["agreed"] = "yes"
    with (tmp_path / "disagreements.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dis[0]))
        w.writeheader()
        w.writerows(dis)
    s = _run(tmp_path)
    assert s["unsettled"] == 0 and s["audited_v2"] == 3
    new = {r["id"]: r for r in csv.DictReader((tmp_path / "audited_v2.csv").open())}
    assert new["102"]["ref_same_bar_fill"] == "True" and new["102"]["note_types"] == "SAME_BAR_FILL"
    recheck = json.loads((tmp_path / "recheck_vs_first.json").read_text())
    assert recheck["ref_same_bar_fill"]["same"] == 1  # audited 5: fastquant cheat-on-close


def test_check_catches_bad_values_and_missing_evidence():
    from merge_labels import check

    bad = dict(NO, id="1", costs="maybe", lookahead_shift="yes", evidence="")
    warnings = []
    errors = check([bad], "a", warnings)
    assert any("costs" in e for e in errors) and not any("evidence" in e for e in errors)
    assert any("evidence" in w for w in warnings)
    assert check([dict(NO, id="2", lookahead_shift="n.a.", full_sample_fit="n.a.")], "a") == []


def test_one_labeller_with_an_empty_second_sheet(tmp_path):
    """One person labels everything; the second labeller's sheet (the double-labelled
    notebooks only) stays empty: no agreement, no errors, the one set of labels is used."""
    blank = {c: "" for c in NO}
    _pack(tmp_path, {
        "manish": {"101": dict(NO), "102": dict(NO, costs="missing"), "103": dict(NO), "5": dict(NO)},
        "second": {"101": blank, "102": blank},
    })  # fmt: skip
    s = _run(tmp_path)
    assert s["errors"] == 0 and s["double_labelled_complete"] == "0/2" and s["audited_v2"] == 3
    assert json.loads((tmp_path / "agreement.json").read_text())["columns"] == {}
