"""Train / val / test split for the auditor SFT data, and the generation plan that fills it
(the design notes section 5.1).

**Split by template**, so the test set measures auditing code the model has never seen:
one test strategy per family (the single-asset one in both code styles), the rest train.
Validation is a held-out ~11% of the train templates' pairs (by a hash of the pair id), so
it measures new parameter draws of seen templates; once every family has 4 templates this
becomes 2 train / 1 val / 1 test templates as planned. The test templates are chosen so that
every flaw type is in the test set (``SHUFFLED_CV`` needs a non-walk-forward ML template,
``HINDSIGHT_UNIVERSE`` a cross-sectional one).

**Plan.** The generator makes pairs per (template, flaw type) cell. To reach the per-type
targets of section 5.1 (~250 train + ~30 val, 50 test pairs per flaw type), each cell gets
``ceil(target / number of templates hosting that flaw in the split)`` pairs; a flaw hosted by
few templates (``SHUFFLED_CV``: one train template) gets more pairs per template. Two-flaw
pairs (``COSTS_MISSING`` + ``SAME_BAR_FILL``) add about 10% of the items.
"""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from typing import Any

from auditor.contracts import FLAW_TYPES

PLAN_VERSION = "sft-v2"  # v2 (2026-10-17): library-style templates, fill-balanced controls
# per family; the RSI strategy is held out in both code styles (pandas and library)
TEST_TEMPLATES = {
    "single_asset": ("rsi_reversion", "rsi_reversion_lib"),
    "cross_sectional": ("low_vol",),
    "stat_arb": ("vol_target",),
    "ml": ("ml_random_forest",),
    # the pipeline's fundamental templates (2026-10-27, traj-v5): ROE trains, gross
    # profitability is held out
    "fundamental": ("profitability",),
}
TEST_TEMPLATE_NAMES = frozenset(n for names in TEST_TEMPLATES.values() for n in names)
VAL_PERCENT = 11  # of the train templates' pairs, by pair-id hash
TARGET_PAIRS = {"train": 280, "test": 50}  # per flaw type; "train" includes val
COMBO_SHARE = 0.10  # two-flaw pairs, as a share of single-flaw pairs per split


def template_split(template: str, family: str) -> str:
    """``"test"`` for the family's test templates, else ``"train"`` (val is chosen per pair)."""
    return "test" if template in TEST_TEMPLATES.get(family, ()) else "train"


def split_of(item: dict[str, Any]) -> str:
    """Split of an item (both items of a pair always land in the same split)."""
    if template_split(item["template"], item["family"]) == "test":
        return "test"
    h = zlib.crc32(item["pair_id"].encode()) % 100
    return "val" if h < VAL_PERCENT else "train"


def hosts(templates: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    """``{split: {flaw: [templates hosting it]}}`` for split in train/test."""
    out: dict[str, dict[str, list[str]]] = {"train": defaultdict(list), "test": defaultdict(list)}
    for name, t in templates.items():
        for flaw in t.bug_types:
            out[template_split(name, t.family)][flaw].append(name)
    return out


def check_coverage(templates: dict[str, Any]) -> None:
    """Every flaw type these templates host must have at least one train and one test
    template (a plan over ``TEMPLATES`` alone does not host the pipeline's PUBLICATION_LAG)."""
    h = hosts(templates)
    hosted = {f for t in templates.values() for f in t.bug_types}
    for split in ("train", "test"):
        missing = [f for f in FLAW_TYPES if f in hosted and not h[split].get(f)]
        if missing:
            raise ValueError(f"no {split} template hosts {missing}")
    families = {t.family for t in templates.values()}
    unknown = {n for fam, names in TEST_TEMPLATES.items() if fam in families for n in names}
    unknown -= set(templates)
    if unknown:
        raise ValueError(f"unknown test templates {sorted(unknown)}")


def plan_cells(
    templates: dict[str, Any], combinations: tuple[tuple[str, ...], ...]
) -> dict[tuple[str, tuple[str, ...]], int]:
    """Pairs to generate per (template, flaws) cell to reach :data:`TARGET_PAIRS`."""
    check_coverage(templates)
    h = hosts(templates)
    plan: dict[tuple[str, tuple[str, ...]], int] = {}
    n_single = {"train": 0, "test": 0}
    for name, t in templates.items():
        split = template_split(name, t.family)
        for flaw in t.bug_types:
            n = math.ceil(TARGET_PAIRS[split] / len(h[split][flaw]))
            plan[(name, (flaw,))] = n
            n_single[split] += n
    for split in ("train", "test"):
        combo_hosts = [
            (name, combo)
            for name, t in templates.items()
            for combo in combinations
            if set(combo) <= set(t.bug_types) and template_split(name, t.family) == split
        ]
        if combo_hosts:
            per = math.ceil(COMBO_SHARE * n_single[split] / len(combo_hosts))
            plan.update({cell: per for cell in combo_hosts})
    return plan
