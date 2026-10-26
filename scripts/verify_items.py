"""Check that stored pairs still reproduce with the code and libraries installed here.

    python scripts/verify_items.py --items data/auditor/gen-v2/items.jsonl.gz [--sample 300]

Re-runs ``make_pair`` (without diagnostics) for every stored pair (or a sample), from its
template, flaws and seed, and compares the code, both items' reported Sharpe and every
finding's line and severity. A pair made with other library versions (e.g. a different
scikit-learn, whose random forests differ across releases) shows up here. Prints the cells
with mismatches and writes them to ``<items dir>/mismatched_cells.json`` (regenerate those
cells: delete their files under ``cells/`` and re-run ``scripts/generate_pairs.py``).
Exits with 1 if anything differs.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.env.cases import read_items  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_PRICES = None


def _init() -> None:
    global _PRICES
    from auditor.universe import load_universe_prices

    _PRICES = load_universe_prices()


def check(pair: dict) -> list[str]:
    from auditor.inject import Degenerate, make_pair
    from auditor.templates import ALL_TEMPLATES

    fl, ct = pair["flawed"], pair["control"]
    try:
        new_fl, new_ct = make_pair(ALL_TEMPLATES[fl["template"]], tuple(fl["injected"]), fl["seed"],
                                   _PRICES, evidence=False).items()  # fmt: skip
    except Degenerate as e:  # today's rules reject the pair: its cell must be regenerated
        return [f"rejected now: {e}"]
    problems = []
    for old, new in ((fl, new_fl), (ct, new_ct)):
        if old["code"] != new["code"]:
            problems.append(f"{old['role']} code")
        a, b = old["metrics"]["sharpe"], new["metrics"]["sharpe"]
        if abs(a - b) > 1e-9 * max(1.0, abs(a)):
            problems.append(f"{old['role']} sharpe {a:.4f} -> {b:.4f}")
    old_f = {f["flaw_type"]: (f["line"], f["severity"]) for f in fl["findings"]}
    new_f = {f["flaw_type"]: (f["line"], f["severity"]) for f in new_fl["findings"]}
    if old_f != new_f:
        problems.append(f"findings {old_f} -> {new_f}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/auditor/gen-v2/items.jsonl.gz")
    ap.add_argument("--sample", type=int, default=None, help="pairs to check (default all)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--stamp",
        default=None,
        help="run directory whose cells to stamp with today's data_version when "
        "all their pairs reproduce (e.g. data/auditor/gen-v2)",
    )
    args = ap.parse_args()
    path = ROOT / args.items
    pairs: dict[str, dict] = defaultdict(dict)
    for it in read_items(path):
        pairs[it["pair_id"]][it["role"]] = it
    ids = sorted(pairs, key=lambda s: zlib.crc32(s.encode()))[: args.sample]
    bad: dict[str, list] = defaultdict(list)
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        results = ex.map(check, [pairs[i] for i in ids], chunksize=8)
        for k, (pid, problems) in enumerate(zip(ids, results, strict=True), 1):
            if k % 200 == 0:
                print(f"[{k}/{len(ids)}] checked", flush=True)
            if problems:
                fl = pairs[pid]["flawed"]
                bad[f"{fl['template']}__{'+'.join(fl['injected'])}"].append([pid, problems])
    n_bad = sum(len(v) for v in bad.values())
    print(f"{len(ids)} pairs checked, {n_bad} differ, in {len(bad)} cells")
    for cell, rows in sorted(bad.items()):
        print(f"  {cell}: {len(rows)} (e.g. {rows[0][1][:2]})")
    (path.parent / "mismatched_cells.json").write_text(json.dumps(bad, indent=1) + "\n")
    if args.stamp:
        stamp(ROOT / args.stamp, set(ids), {pid for rows in bad.values() for pid, _ in rows})
    sys.exit(1 if n_bad else 0)


def stamp(run_dir: Path, checked: set[str], failed: set[str]) -> None:
    """Record today's ``data_version`` in every cell whose pairs were all checked and all
    reproduce; delete cells with a mismatch (``generate_pairs.py`` then regenerates them)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("gp", ROOT / "scripts" / "generate_pairs.py")
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)
    data = gp.data_version()
    for cell in sorted((run_dir / "cells").glob("*.jsonl")):
        lines = cell.read_text().splitlines()
        head = json.loads(lines[0])["_cell"]
        pids = {json.loads(ln)["pair_id"] for ln in lines[1:]}
        if pids & failed:
            cell.unlink()
            print(f"deleted {cell.name}: pairs do not reproduce")
        elif pids <= checked:
            head["data_version"] = data
            lines[0] = json.dumps({"_cell": head})
            cell.write_text("\n".join(lines) + "\n")
    print(f"stamped cells with data_version {data}")


if __name__ == "__main__":
    main()
