"""Controlled extraction errors on a fundamentals table (the error-propagation curve, the design notes section 9).

Each fact is corrupted with probability ``rate``, by one of the kinds the extractor evaluation measures:
``scale`` (wrong multiplier: x1000 or /1000), ``sign`` (sign flipped), ``value`` (off by 5-50%, either way),
``missing`` (fact not extracted), or ``mix`` (one of the four at random). Deterministic for a seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ("scale", "sign", "value", "missing")


def inject(table: pd.DataFrame, rate: float, kind: str = "mix", seed: int = 0, concepts=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = table.copy()
    eligible = t["concept"].isin(concepts) if concepts is not None else pd.Series(True, index=t.index)
    hit = eligible & (rng.random(len(t)) < rate)
    kinds = np.where(kind == "mix", rng.choice(KINDS, len(t)), kind)
    v = t["value"].to_numpy(dtype=float).copy()
    scale = np.where(rng.random(len(t)) < 0.5, 1000.0, 0.001)
    size = rng.uniform(0.05, 0.5, len(t)) * np.where(rng.random(len(t)) < 0.5, 1, -1)
    v = np.where(hit & (kinds == "scale"), v * scale, v)
    v = np.where(hit & (kinds == "sign"), -v, v)
    v = np.where(hit & (kinds == "value"), v * (1 + size), v)
    t["value"] = v
    return t[~(hit & (kinds == "missing"))].reset_index(drop=True)
