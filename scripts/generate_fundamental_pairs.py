"""Matched flawed/clean pairs for the fundamental templates (the pipeline, the design notes 5.3).

    python scripts/generate_fundamental_pairs.py --pairs 20 --out data/auditor/fund-v1 [--workers 4]
    # v6 training pairs: more PUBLICATION_LAG and look-ahead on the training template, all
    # four ways of writing the lag, seeds after fund-v1's
    python scripts/generate_fundamental_pairs.py --templates quality_roe \
        --flaws PUBLICATION_LAG:30 LOOKAHEAD_SHIFT:15 --combos 0 --start-index 20 \
        --lag-forms v6 --out data/auditor/fund-v2

For each fundamental template (``auditor.templates.FUNDAMENTAL_TEMPLATES``) and each flaw it
hosts (PUBLICATION_LAG, COSTS_MISSING, SAME_BAR_FILL, LOOKAHEAD_SHIFT, IN_SAMPLE_REPORT),
``--pairs`` pairs, plus ``--combos`` COSTS_MISSING + SAME_BAR_FILL pairs, on real prices
(``data/cache/prices/fundamentals-v1.parquet``: run ``scripts/download_prices.py
--fundamentals`` first) and Arpita's point-in-time table. Seeds as in
``scripts/generate_pairs.py`` (a hash of template, flaws, index; the next attempt if an
instance is degenerate). PUBLICATION_LAG is measured against its true fix (the facts dated by
filing), like look-ahead.

Writes ``<out>/items.jsonl.gz`` and ``<out>/summary.json`` (dataset checks, evidence checks,
how often the twin's truncation test catches each look-ahead kind, effect sizes and severity
counts per flaw type, the form signatures). Not part of the auditor's SFT plan: these items
are for measuring the pipeline flaw and, if the team decides, for training on it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_ATTEMPTS = 8
COMBO = ("COSTS_MISSING", "SAME_BAR_FILL")
_PRICES = None


def seed_for(template: str, flaws: tuple[str, ...], index: int, attempt: int) -> int:
    key = f"{template}|{'+'.join(flaws)}|{index}|{attempt}"
    return zlib.crc32(key.encode()) % (2**31 - 1)


def load_all_prices() -> pd.DataFrame:
    """The fundamentals companies' prices (and the template universe's, when present)."""
    from auditor.fundamentals import load_fund_prices
    from auditor.universe import UNIVERSE_PATH, load_universe_prices

    frames = [load_fund_prices()]
    if UNIVERSE_PATH.exists():
        frames.append(load_universe_prices())
    prices = pd.concat(frames).sort_index()
    return prices[~prices.index.duplicated(keep="first")]


def _init(prices: pd.DataFrame | None = None) -> None:
    global _PRICES
    _PRICES = load_all_prices() if prices is None else prices


def with_lag_forms(t, forms: tuple[str, ...]):
    """The template with its PUBLICATION_LAG form drawn from ``forms`` (v6 training pairs:
    more ways of writing the lag than the held-out test pairs use)."""
    import dataclasses

    def sample_params(rng, data_start, data_end):
        p = t.sample_params(rng, data_start, data_end)
        p["LAG_FORM"] = str(rng.choice(forms))
        return p

    return dataclasses.replace(t, sample_params=sample_params)


def run_cell(template: str, flaws: tuple[str, ...], n: int, evidence: bool, start: int = 0,
             lag_forms: tuple[str, ...] | None = None) -> tuple[list, list]:  # fmt: skip
    from auditor.inject import Degenerate, make_pair
    from auditor.templates import FUNDAMENTAL_TEMPLATES

    t = FUNDAMENTAL_TEMPLATES[template]
    if lag_forms:
        t = with_lag_forms(t, lag_forms)
    items, rejected = [], []
    for i in range(start, start + n):
        for attempt in range(MAX_ATTEMPTS):
            seed = seed_for(template, flaws, i, attempt)
            try:
                pair = make_pair(t, flaws, seed, _PRICES, evidence=evidence)
            except (Degenerate, ValueError, KeyError) as e:
                rejected.append({"index": i, "seed": seed, "reason": f"{type(e).__name__}: {e}"[:300]})
                continue
            items += pair.items()
            break
        else:
            raise RuntimeError(f"{template} {flaws} #{i}: no usable instance in {MAX_ATTEMPTS}")
    return items, rejected


def summarize(items: list[dict], rejected: list[dict]) -> dict:
    from auditor.inject.checks import check_evidence, check_items, signatures

    effects: dict[str, list] = defaultdict(list)
    sev: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        if it["role"] != "flawed":
            continue
        for f in it["findings"]:
            e = f["effect"]
            sev[f["flaw_type"]][f["severity"]] += 1
            d = e.get("delta", e.get("break_even_bps", e.get("expected_inflation")))
            if d is not None:
                effects[f["flaw_type"]].append(float(d))
    report = check_items(items)
    has_evidence = any(it.get("diagnostics") for it in items)
    ev = check_evidence(items) if has_evidence else {"errors": [], "lookahead_detected_by_truncation": {}}
    return {
        "n_items": len(items),
        "errors": report["errors"] + ev["errors"],
        "balance": report["balance"],
        "rejected": len(rejected),
        "truncation_detects": ev["lookahead_detected_by_truncation"],
        "severity": {k: dict(v) for k, v in sorted(sev.items())},
        "effect_median": {k: round(float(pd.Series(v).median()), 4) for k, v in sorted(effects.items())},
        "signatures": {k: dict(v) for k, v in signatures(items).items()},
    }


def main() -> None:
    from auditor.templates import FUNDAMENTAL_TEMPLATES

    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20, help="pairs per template and flaw type")
    ap.add_argument("--combos", type=int, default=4, help="COSTS_MISSING + SAME_BAR_FILL pairs")
    ap.add_argument("--out", default="data/auditor/fund-v1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--templates", nargs="+", help="only these fundamental templates")
    ap.add_argument("--flaws", nargs="+", help="only these flaw types, each FLAW or FLAW:N "
                    "(N pairs instead of --pairs)")  # fmt: skip
    ap.add_argument("--start-index", type=int, default=0,
                    help="first pair index (seeds differ from an earlier run's)")  # fmt: skip
    ap.add_argument("--lag-forms", choices=("test", "v6"), default="test",
                    help="v6: the lag written in four ways (training pairs only)")  # fmt: skip
    ap.add_argument("--no-evidence", action="store_true",
                    help="skip the precomputed diagnostics (faster)")  # fmt: skip
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    from auditor.templates.fundamental import LAG_FORMS, MORE_LAG_FORMS

    names = args.templates or list(FUNDAMENTAL_TEMPLATES)
    want = dict(f.split(":") if ":" in f else (f, args.pairs) for f in args.flaws or [])
    cells = [(name, (f,), int(want.get(f, args.pairs))) for name in names
             for f in FUNDAMENTAL_TEMPLATES[name].bug_types if not want or f in want]  # fmt: skip
    cells += [(name, COMBO, args.combos) for name in names if args.combos]
    lag_forms = LAG_FORMS + MORE_LAG_FORMS if args.lag_forms == "v6" else None
    t0, items, rejected = time.time(), [], []
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        futs = {ex.submit(run_cell, n, f, k, not args.no_evidence, args.start_index, lag_forms): (n, f)
                for n, f, k in cells}  # fmt: skip
        for fut in as_completed(futs):
            got, rej = fut.result()
            items += got
            rejected += rej
            print(f"{futs[fut][0]} {'+'.join(futs[fut][1])}: {len(got) // 2} pairs, "
                  f"{len(rej)} rejected, {time.time() - t0:.0f}s", flush=True)  # fmt: skip
    items.sort(key=lambda it: it["id"])
    with gzip.open(out / "items.jsonl.gz", "wt", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    summary = summarize(items, rejected)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in ("n_items", "rejected", "truncation_detects",
                                              "severity", "effect_median")}, indent=1))  # fmt: skip
    if summary["errors"]:
        print("ERRORS:", summary["errors"][:20])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
