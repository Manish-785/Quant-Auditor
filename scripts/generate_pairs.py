"""Generate matched flawed/clean pairs on real prices (context.md section 5.1).

    python scripts/generate_pairs.py --pairs 20 --out data/auditor/pilot-v0 [--workers 4]

For every template and every flaw type it hosts, ``--pairs`` pairs; plus ``--combos`` pairs
per template with two flaws at once (COSTS_MISSING + SAME_BAR_FILL). Seeds are a hash of
(template, flaws, index), so a run is reproducible and resumable: finished cells
(``<out>/cells/*.jsonl``) are skipped if they were made with the same number of pairs and the
same code (a hash of the templates, injection, engine and cost code); otherwise they are
regenerated. ``--only`` runs a subset and writes no combined files. Instances whose clean
control barely trades in the reported period are rejected and the next seed is tried
(counted in the summary).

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
from concurrent.futures import ProcessPoolExecutor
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
from auditor.universe import load_universe_prices  # noqa: E402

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


def code_version() -> str:
    h = hashlib.sha256()
    for pattern in CODE_FILES:
        for path in sorted(ROOT.glob(pattern)):
            h.update(path.relative_to(ROOT).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _init() -> None:
    global _PRICES
    _PRICES = load_universe_prices()


def run_cell(
    template: str, flaws: tuple[str, ...], n: int, version: str
) -> tuple[list[dict], dict]:
    t = TEMPLATES[template]
    items, rejected = [], []
    for i in range(n):
        for attempt in range(MAX_ATTEMPTS):
            seed = seed_for(template, flaws, i, attempt)
            try:
                pair = make_pair(t, flaws, seed, _PRICES)
            except Degenerate as e:
                rejected.append({"seed": seed, "reason": str(e)})
                continue
            items += pair.items()
            break
        else:
            raise RuntimeError(f"{template} {flaws} #{i}: no usable instance in {MAX_ATTEMPTS}")
    info = {"template": template, "flaws": list(flaws), "n": n, "code_version": version}
    return items, {**info, "rejected": rejected}


def cells(n_pairs: int, n_combos: int) -> list[tuple[str, tuple[str, ...], int]]:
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


def _is_done(path: Path, n: int, version: str) -> bool:
    if not path.exists():
        return False
    with path.open() as fh:
        head = json.loads(fh.readline())["_cell"]
    return head.get("n") == n and head.get("code_version") == version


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
    args = ap.parse_args()
    n_combos = args.pairs // 4 if args.combos is None else args.combos
    out = ROOT / args.out
    (out / "cells").mkdir(parents=True, exist_ok=True)

    todo = [c for c in cells(args.pairs, n_combos) if not args.only or c[0] in args.only.split(",")]
    version = code_version()
    pending = [c for c in todo if not _is_done(_cell_path(out, c[0], c[1]), c[2], version)]
    print(f"{len(todo)} cells, {len(pending)} to run")
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        futures = {ex.submit(run_cell, *c, version): c for c in pending}
        for k, (fut, c) in enumerate(futures.items(), 1):
            items, info = fut.result()
            path = _cell_path(out, c[0], c[1])
            tmp = path.with_suffix(".tmp")
            with tmp.open("w") as fh:
                fh.write(json.dumps({"_cell": info}) + "\n")
                for it in items:
                    fh.write(json.dumps(it) + "\n")
            tmp.replace(path)
            done = f"{len(items) // 2} pairs, {len(info['rejected'])} rejected"
            print(f"[{k}/{len(pending)}] {c[0]} {'+'.join(c[1])}: {done}, {time.time() - t0:.0f}s")

    if args.only:
        print("--only: cells written, combined files left unchanged")
        return
    items, rejected = [], Counter()
    for c in todo:
        lines = _cell_path(out, c[0], c[1]).read_text().splitlines()
        rejected["+".join(c[1])] += len(json.loads(lines[0])["_cell"]["rejected"])
        items += [json.loads(ln) for ln in lines[1:]]
    with (out / "items.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")

    report = check_items(items)
    evidence = check_evidence(items)
    report["errors"] += evidence["errors"]
    df = effect_table(items)
    summary = {
        "n_pairs": len(items) // 2,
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
