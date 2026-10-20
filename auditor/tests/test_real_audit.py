"""Scoring against the hand audit (scripts/score_real_audit.py) and its label file."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from score_real_audit import _safe, score  # noqa: E402

LABELS = [
    {"id": "1", "notebook": "costs and fill", "path": "repo a/x & y.ipynb", "simulates_pnl": "True",
     "ref_costs_missing": "True", "ref_same_bar_fill": "True", "ref_leakage": "no",
     "note_types": "", "in_eval": "True"},
    {"id": "2", "notebook": "clean", "path": "repo/clean.ipynb", "simulates_pnl": "True",
     "ref_costs_missing": "False", "ref_same_bar_fill": "False", "ref_leakage": "no",
     "note_types": "HINDSIGHT_UNIVERSE", "in_eval": "True"},
    {"id": "3", "notebook": "leak, no pnl", "path": "repo/leak.ipynb", "simulates_pnl": "False",
     "ref_costs_missing": "", "ref_same_bar_fill": "False", "ref_leakage": "yes",
     "note_types": "", "in_eval": "True"},
    {"id": "4", "notebook": "unclear", "path": "repo/u.ipynb", "simulates_pnl": "True",
     "ref_costs_missing": "False", "ref_same_bar_fill": "False", "ref_leakage": "unclear",
     "note_types": "", "in_eval": "True"},
    {"id": "5", "notebook": "excluded", "path": "repo/n.ipynb", "simulates_pnl": "False",
     "ref_costs_missing": "", "ref_same_bar_fill": "False", "ref_leakage": "no",
     "note_types": "", "in_eval": "False"},
]  # fmt: skip


def _rec(path, verdict, *types):
    return {"id": f"/kaggle/input/b/audited/{_safe(path)}",
            "answer": {"verdict": verdict, "findings": [{"flaw_type": t} for t in types]}}  # fmt: skip


def test_strict_reference_and_categories():
    records = [
        _rec("repo a/x & y.ipynb", "flawed", "COSTS_MISSING"),  # finds costs, misses the fill
        _rec("repo/clean.ipynb", "flawed", "HINDSIGHT_UNIVERSE"),  # a noted type, not strict
        _rec("repo/leak.ipynb", "flawed", "FULL_SAMPLE_FIT"),  # leakage family
        _rec("repo/u.ipynb", "clean"),
    ]
    rows, s = score(records, LABELS)
    assert s["notebooks"] == 4 and s["found"] == 4 and s["answered"] == 4  # excluded row dropped
    assert s["ref_flawed"] == 2 and s["flagged"] == 3
    assert s["verdict_agreement"] == 0.75  # the clean one was flagged (for a noted type)
    assert s["costs"]["positives"] == 1 and s["costs"]["recall"] == 1.0
    assert s["fill"]["recall"] == 0.0
    assert s["leakage"]["scored"] == 3 and s["leakage"]["recall"] == 1.0  # unclear left out
    assert s["note_types_recall"] == 1.0 and s["other_findings"] == 0
    assert rows[1]["note_found"] == ["HINDSIGHT_UNIVERSE"]


def test_missing_answers_are_reported_not_scored():
    rows, s = score([_rec("repo/clean.ipynb", None)], LABELS)
    assert s["found"] == 1 and s["answered"] == 0 and s["verdict_agreement"] is None


def test_label_file_covers_the_audit():
    path = ROOT / "data" / "real" / "audited30.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 30 and len({r["path"] for r in rows}) == 30
    assert sum(r["in_eval"] == "True" for r in rows) == 29  # #30 is not a backtest
