"""The teacher's reading notes (auditor.env.reading): written alike for flawed and clean
items, they differ only where the flaw is, and never name a flaw type."""

import re

import numpy as np
import pytest

from auditor.contracts import FLAW_TYPES
from auditor.env.reading import reading_notes
from auditor.inject import COMBINATIONS, fix, inject, prepare
from auditor.templates import TEMPLATES

HEAD = {"COSTS_MISSING": "Costs", "SAME_BAR_FILL": "Fill", "LOOKAHEAD_SHIFT": "Signal",
        "IN_SAMPLE_REPORT": "Parameter search", "FULL_SAMPLE_FIT": "Fit",
        "FWD_LABEL_OVERLAP": "Train/test split", "SHUFFLED_CV": "Train/test split",
        "HINDSIGHT_UNIVERSE": "Universe"}  # fmt: skip
CELLS = [(n, (f,)) for n, t in sorted(TEMPLATES.items()) for f in t.bug_types] + [
    (n, c) for n, t in sorted(TEMPLATES.items()) for c in COMBINATIONS if set(c) <= set(t.bug_types)
]


def _item(name, inst, knobs, role):
    code = inst.render(**knobs).text
    return {"id": f"{name}:{role}", "template": name, "params": inst.params, "knobs": knobs,
            "code": code}  # fmt: skip


def _no_lines(s):
    return re.sub(r"lines? \d+(-\d+)?", "line N", s)


@pytest.mark.parametrize("name, flaws", CELLS)
def test_notes_differ_only_where_the_flaw_is(name, flaws):
    for seed in range(4):
        inst = prepare(TEMPLATES[name].sample(seed), flaws, np.random.default_rng(seed))
        fk = inject(inst, flaws)
        ck = fix(inst, fk, flaws)
        a = [_no_lines(x) for x in reading_notes(_item(name, inst, fk, "flawed"))]
        b = [_no_lines(x) for x in reading_notes(_item(name, inst, ck, "control"))]
        assert len(a) == len(b)
        changed = sorted(x.split(" (")[0] for x, y in zip(a, b, strict=True) if x != y)
        assert changed == sorted(HEAD[f] for f in flaws), (seed, changed)


def test_notes_never_name_a_flaw_type_and_cite_real_lines():
    for name, t in sorted(TEMPLATES.items()):
        inst = t.sample(1)
        item = _item(name, inst, inst.default_knobs, "control")
        n_lines = len(item["code"].splitlines())
        for note in reading_notes(item):
            assert not any(f in note for f in FLAW_TYPES), note
            for m in re.finditer(r"lines? (\d+)(?:-(\d+))?", note):
                assert all(1 <= int(g) <= n_lines for g in m.groups() if g), note


def test_notes_refuse_code_that_does_not_match_the_item():
    inst = TEMPLATES["ma_crossover"].sample(0)
    item = _item("ma_crossover", inst, inst.default_knobs, "control")
    with pytest.raises(ValueError, match="differs"):
        reading_notes({**item, "code": item["code"] + "x = 1\n"})
