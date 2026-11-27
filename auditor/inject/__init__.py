"""Bug injection with matched clean controls (the design notes sections 5 and 5.1).

* :mod:`.flaws`: how each flaw type is injected into a clean template instance and fixed;
* :mod:`.pairs`: flawed item + matched control, one-detail check, line labels;
* :mod:`.effects`: effect of each flaw on the reported result, and the severity label;
* :mod:`.checks`: dataset-level checks (duplicates, contradictions, label balance).
"""

from auditor.inject.flaws import COMBINATIONS, FLAWS, fix, inject, is_clean, prepare
from auditor.inject.pairs import Degenerate, Finding, Pair, changed_slots, make_pair

__all__ = [
    "COMBINATIONS",
    "FLAWS",
    "Degenerate",
    "Finding",
    "Pair",
    "changed_slots",
    "fix",
    "inject",
    "is_clean",
    "make_pair",
    "prepare",
]
