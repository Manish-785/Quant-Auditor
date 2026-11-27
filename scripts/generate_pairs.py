"""Generate matched flawed/clean pairs on real prices (the design notes section 5.1).

    python scripts/generate_pairs.py --pairs 20 --out data/auditor/pilot-v0 [--workers 4]
    python scripts/generate_pairs.py --plan sft-v2 --out data/auditor/gen-v2 \
        --reuse data/auditor/gen-v1

For every template and every flaw type it hosts, ``--pairs`` pairs; plus ``--combos`` pairs
per template with two flaws at once (COSTS_MISSING + SAME_BAR_FILL). ``--plan sft-v2``
instead uses the per-cell numbers that fill the SFT splits (:mod:`auditor.sft.splits`).

Seeds are a hash of (template, flaws, index), so pair i of a cell is the same in every run.
A run is reproducible and resumable: a finished cell (``<out>/cells/*.jsonl``) made with the
same code (a hash of the templates, injection, engine and cost code that shape the pairs) is
reused, cut to the first n pairs if it has more, or extended with the missing indices if it
has fewer; ``--reuse DIR`` also takes cells from another run's directory (e.g. the pilot).
Cells made with other code are regenerated. ``--only`` runs a subset and writes no combined
files. Instances whose clean control barely trades in the reported period are rejected and
the next seed is tried (counted in the summary).

Writes ``<out>/items.jsonl`` (two items per pair), ``<out>/summary.json`` (checks, rejects,
label counts, form signatures) and ``report/tables/injection_effects.{csv,md}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.inject import COMBINATIONS, Degenerate, make_pair  # noqa: E402
from auditor.inject.checks import (  # noqa: E402
    check_evidence,
    check_items,
    evidence_baseline,
    signatures,
)
from auditor.templates import TEMPLATES  # noqa: E402
from auditor.universe import UNIVERSE_PATH, load_universe_prices  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "report" / "tables"
MAX_ATTEMPTS = 8
_PRICES = None


def seed_for(template: str, flaws: tuple[str, ...], index: int, attempt: int) -> int:
    key = f"{template}|{'+'.join(flaws)}|{index}|{attempt}"
    return zlib.crc32(key.encode()) % (2**31 - 1)


CODE_FILES = ("auditor/templates/*.py", "auditor/inject/*.py", "auditor/costs/*.py",
              "auditor/diagnostics/*.py", "auditor/types.py",
              "auditor/engine.py", "auditor/data.py", "auditor/metrics.py", "auditor/universe.py",
              "data/fees/*.json", "data/costs/*.json")  # fmt: skip
# files in those folders that cannot change a pair: dataset-level checks, the capacity
# statement (cost model Layer 4 is not used by injection or the diagnostics)
CODE_EXCLUDE = frozenset({"auditor/inject/checks.py", "auditor/costs/impact.py"})
# Older hashes of code that makes the same pairs. Only valid while the current hash is the
# key. 74bf... (pilot-v0): the same files before CODE_EXCLUDE existed, checked 2026-10-09 by
# re-hashing. 34a17... (gen-v1): before the 2026-10-10 review fixes (documentation, the
# zero-cost-severity rule moved into cost_severity, NaN Sharpe for constant returns, a fee
# table end date, pairs whose flawed run never trades rejected); checked by re-running all
# 2,924 gen-v1 pairs with scripts/verify_items.py: all reproduce except the 104 random-forest
# pairs from the pilot (another scikit-learn) and the 2 now rejected, whose cells were
# regenerated.
EQUIVALENT_VERSIONS = {"be936b5ac23105b2": frozenset({"34a17b697b75cc9a", "74bf47e8fcc311c0"})}
# 2026-10-17 (gen-v2): two library-style templates added (new files only) and the
# SAME_BAR_FILL control keeps the instance's clean fill instead of always the next close
# (auditor/inject/flaws.py). Pairs without SAME_BAR_FILL are unchanged; cells made with an
# equivalent older version that contain the flaws listed here are regenerated.
_GEN_V2 = "efd279f9f42b4e2d"
EQUIVALENT_VERSIONS[_GEN_V2] = frozenset(
    {"be936b5ac23105b2", *EQUIVALENT_VERSIONS["be936b5ac23105b2"]}
)
REGENERATE_FROM_OLDER = {_GEN_V2: frozenset({"SAME_BAR_FILL"})}


def code_version() -> str:
    """Hash of the code that shapes a pair (line endings normalised, so a Windows checkout
    with CRLF files gives the same hash)."""
    h = hashlib.sha256()
    for pattern in CODE_FILES:
        for path in sorted(ROOT.glob(pattern)):
            if path.relative_to(ROOT).as_posix() in CODE_EXCLUDE:
                continue
            h.update(path.relative_to(ROOT).as_posix().encode())
            h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def library_versions() -> dict[str, str]:
    import platform

    import numpy
    import sklearn

    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__}  # fmt: skip


def data_version() -> str:
    """Hash of the inputs that also shape a pair besides the code: the price file, the
    1-minute spread cache (file names and sizes) and the numerical library versions. Cells
    made elsewhere with other prices or libraries are not reused."""
    import numpy
    import sklearn

    h = hashlib.sha256()
    h.update(UNIVERSE_PATH.read_bytes())
    for path in sorted((ROOT / "data" / "cache" / "spreads").rglob("*.parquet")):
        h.update(f"{path.relative_to(ROOT).as_posix()}:{path.stat().st_size}".encode())
    h.update(f"{numpy.__version__}|{pd.__version__}|{sklearn.__version__}".encode())
    return h.hexdigest()[:16]


def _init() -> None:
    global _PRICES
    _PRICES = load_universe_prices()


def run_cell(
    template: str, flaws: tuple[str, ...], n: int, version: str, start: int = 0
) -> tuple[list[dict], dict]:
    """Pairs ``start .. n-1`` of a cell."""
    t = TEMPLATES[template]
    items, rejected = [], []
    for i in range(start, n):
        for attempt in range(MAX_ATTEMPTS):
            seed = seed_for(template, flaws, i, attempt)
            try:
                pair = make_pair(t, flaws, seed, _PRICES)
            except (Degenerate, ValueError) as e:  # e.g. too few days for a Sharpe test
                rejected.append({"index": i, "seed": seed, "reason": f"{type(e).__name__}: {e}"})
                continue
            items += pair.items()
            break
        else:
            raise RuntimeError(f"{template} {flaws} #{i}: no usable instance in {MAX_ATTEMPTS}")
    info = {"template": template, "flaws": list(flaws), "n": n, "code_version": version}
    return items, {**info, "rejected": rejected}


def cells(
    n_pairs: int, n_combos: int, plan: str | None = None
) -> list[tuple[str, tuple[str, ...], int]]:
    if plan is not None:
        from auditor.sft.splits import PLAN_VERSION, plan_cells

        if plan != PLAN_VERSION:
            raise SystemExit(f"unknown plan {plan!r}; known: {PLAN_VERSION}")
        planned = plan_cells(TEMPLATES, COMBINATIONS)
        return [(name, flaws, n) for (name, flaws), n in planned.items()]
    out = []
    for name, t in TEMPLATES.items():
        out += [(name, (f,), n_pairs) for f in t.bug_types]
        for combo in COMBINATIONS:
            if n_combos and set(combo) <= set(t.bug_types):
                out.append((name, combo, n_combos))
    return out


def _cell_path(out: Path, template: str, flaws: tuple[str, ...]) -> Path:
    return out / "cells" / f"{template}__{'+'.join(flaws)}.jsonl"


def _effect_size(e: dict) -> float:
    """The number severity is graded on: Sharpe / accuracy difference, expected selection
    inflation (IN_SAMPLE_REPORT) or break-even cost (COSTS_MISSING)."""
    if e.get("rule") == "selection":
        return e["expected_inflation"]
    if e["metric"] == "break_even_bps":
        return e["break_even_bps"]
    return e["delta"]


def _load_cell(
    path: Path, version: str, data: str | None = None, accept_unverified: bool = False
) -> tuple[list[dict], dict] | None:
    """A finished cell's items and header, if it was made with this code and the same data
    and library versions (``data_version``). Cells without a ``data_version`` (made before it
    was recorded) are refused unless ``accept_unverified``; ``scripts/verify_items.py
    --stamp`` re-runs their pairs and records the version when they reproduce."""
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    head = json.loads(lines[0])["_cell"]
    if head.get("code_version") not in {version, *EQUIVALENT_VERSIONS.get(version, ())}:
        return None
    if head.get("code_version") != version and set(
        head.get("flaws", ())
    ) & REGENERATE_FROM_OLDER.get(version, frozenset()):
        return None
    if data is not None:
        recorded = head.get("data_version")
        if recorded is None and not accept_unverified:
            return None
        if recorded is not None and recorded != data:
            return None
    head = {**head, "code_version": version}
    return [json.loads(ln) for ln in lines[1:]], head


def _write_cell(path: Path, items: list[dict], info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        fh.write(json.dumps({"_cell": info}) + "\n")
        for it in items:
            fh.write(json.dumps(it) + "\n")
    tmp.replace(path)


def _existing(
    out: Path, reuse: Path | None, cell: tuple, version: str, data: str, accept: bool = False
):
    """The usable finished version of ``cell`` (items, header, whether it is ``out``'s own
    file): from ``out``, else from ``reuse``."""
    for root in (out, reuse):
        if root is not None:
            got = _load_cell(_cell_path(root, cell[0], cell[1]), version, data, accept)
            if got is not None:
                return (*got, root == out)
    return None


def effect_table(items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        if it["role"] != "flawed":
            continue
        for f in it["findings"]:
            e = f["effect"]
            rows.append({
                "template": it["template"],
                "family": it["family"],
                "flaw_type": f["flaw_type"],
                "combined": len(it["injected"]) > 1,
                "severity": f["severity"],
                "metric": e["metric"],
                "delta": _effect_size(e),
                "z": e.get("z"),
                "form": (it["variant"].get("lookahead_form") or it["variant"].get("no_cost_form")),
            })  # fmt: skip
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame, n_pairs: int) -> str:
    lines = [
        "# Injected flaws: effect and severity",
        "",
        f"Pilot: {n_pairs} pairs per template and flaw type on real prices (universe-v1), "
        "single-flaw pairs. Effect = flawed minus fixed on the reported period, net of the "
        "strategy's costs: Sharpe (annualised) for most flaws, accuracy (percentage points) "
        "for SHUFFLED_CV, expected selection inflation of the Sharpe for IN_SAMPLE_REPORT, "
        "break-even cost (bps per side) for COSTS_MISSING. Severity rules: "
        "auditor/inject/effects.py.",
        "",
        "| flaw type | template | pairs | high / medium / low | median effect | "
        "share with abs(z) >= 2 |",
        "|---|---|---|---|---|---|",
    ]
    single = df[~df.combined]
    for (flaw, tpl), x in single.groupby(["flaw_type", "template"]):
        counts = "/".join(str(int((x.severity == s).sum())) for s in ("high", "medium", "low"))
        scale = 100 if x.metric.iloc[0] == "accuracy" else 1
        z = pd.to_numeric(x.z, errors="coerce")
        sig = f"{(z.abs() >= 2).mean():.0%}" if z.notna().any() else "n/a"
        lines.append(
            f"| {flaw} | {tpl} | {len(x)} | {counts} | {scale * x.delta.median():.2f} | {sig} |"
        )
    lines += ["", "Totals by flaw type (single-flaw pairs):", "",
              "| flaw type | pairs | high | medium | low |", "|---|---|---|---|---|"]  # fmt: skip
    for flaw, x in single.groupby("flaw_type"):
        c = x.severity.value_counts()
        lines.append(
            f"| {flaw} | {len(x)} | {c.get('high', 0)} | {c.get('medium', 0)} | {c.get('low', 0)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--combos", type=int, default=None, help="default: pairs // 4")
    ap.add_argument("--out", default="data/auditor/pilot-v0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default=None, help="comma-separated template names")
    ap.add_argument("--plan", default=None, help="per-cell pair numbers, e.g. sft-v2")
    ap.add_argument("--reuse", default=None, help="take finished cells from this run directory")
    ap.add_argument(
        "--accept-unverified",
        action="store_true",
        help="reuse cells without a recorded data_version (not recommended)",
    )
    args = ap.parse_args()
    n_combos = args.pairs // 4 if args.combos is None else args.combos
    out = ROOT / args.out
    reuse = ROOT / args.reuse if args.reuse else None
    (out / "cells").mkdir(parents=True, exist_ok=True)

    todo = [
        c
        for c in cells(args.pairs, n_combos, args.plan)
        if not args.only or c[0] in args.only.split(",")
    ]
    version, data = code_version(), data_version()
    pending = []  # (cell, start, items already made, rejections so far)
    for c in todo:
        got = _existing(out, reuse, c, version, data, args.accept_unverified)
        have, head, own = got if got else ([], {}, False)
        n_have = len(have) // 2
        rejected = [r for r in head.get("rejected", []) if r.get("index", 0) < c[2]]
        if n_have >= c[2]:
            if n_have > c[2] or not own:  # cut to n, or copy from --reuse (over a stale file)
                info = {**head, "n": c[2], "rejected": rejected}
                _write_cell(_cell_path(out, c[0], c[1]), have[: 2 * c[2]], info)
            continue
        pending.append((c, n_have, have, rejected))
    print(f"{len(todo)} cells, {len(pending)} to run or extend")
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        futures = {ex.submit(run_cell, *c, version, start): (c, have, rej)
                   for c, start, have, rej in pending}  # fmt: skip
        for k, fut in enumerate(as_completed(futures), 1):  # each cell saved when done
            c, have, rej = futures[fut]
            items, info = fut.result()
            info["rejected"] = rej + info["rejected"]
            info["data_version"] = data
            _write_cell(_cell_path(out, c[0], c[1]), have + items, info)
            done = f"{(len(have) + len(items)) // 2} pairs, {len(info['rejected'])} rejected"
            print(f"[{k}/{len(pending)}] {c[0]} {'+'.join(c[1])}: {done}, {time.time() - t0:.0f}s")

    if args.only:
        print("--only: cells written, combined files left unchanged")
        return
    items, rejected = [], Counter()
    for c in todo:
        got = _load_cell(_cell_path(out, c[0], c[1]), version, data, args.accept_unverified)
        if got is None or got[1]["n"] != c[2] or len(got[0]) != 2 * c[2]:
            raise SystemExit(f"{c[0]} {'+'.join(c[1])}: cell missing, stale or wrong size")
        rejected["+".join(c[1])] += len(got[1]["rejected"])
        items += got[0]
    with (out / "items.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")

    report = check_items(items)
    evidence = check_evidence(items)
    report["errors"] += evidence["errors"]
    df = effect_table(items)
    summary = {
        "n_pairs": len(items) // 2,
        "data_version": data,
        "libraries": library_versions(),
        "code_version": version,
        "checks": report,
        "lookahead_detected_by_truncation": evidence["lookahead_detected_by_truncation"],
        "evidence_only_baseline": evidence_baseline(items),
        "rejected_instances": dict(rejected),
        "severity_counts": {
            f: dict(x.severity.value_counts()) for f, x in df[~df.combined].groupby("flaw_type")
        },
        "signatures": {f: dict(c.most_common()) for f, c in signatures(items).items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=int))
    if args.plan is None:  # the report tables describe the pilot (equal pairs per cell)
        TABLES.mkdir(parents=True, exist_ok=True)
        df.to_csv(TABLES / "injection_effects.csv", index=False)
        (TABLES / "injection_effects.md").write_text(markdown(df, args.pairs))
    keys = ("n_pairs", "rejected_instances", "severity_counts",
            "lookahead_detected_by_truncation", "evidence_only_baseline")  # fmt: skip
    print(json.dumps({k: summary[k] for k in keys}, indent=1, default=int))
    print(f"checks: {len(report['errors'])} errors, {report['contradictions']} contradictions, "
          f"{report['repeated_code_items']} repeated code items")  # fmt: skip
    if report["errors"]:
        print("\n".join(report["errors"][:20]))
        sys.exit(1)


if __name__ == "__main__":
    main()
