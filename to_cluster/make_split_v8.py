"""Fixed v8 split of the 121 labelled real notebooks: train / val / test, by repository.

    python make_split_v8.py            # writes bundle/repo/data/real/split_v8.json (+ grpo_real_v8.jsonl)

Rules (decided before any v8 result; never change the file after seeing results):
* test (~40): whole repositories polakowo_vectorbt, edtechre_pybroker, backtesting.py and
  cuemacro_finmarketpy, plus 6 notebooks of quantopian_research_public (30 notebooks, mostly
  not trading: too big to keep on one side, so it is split by notebook, chosen by crc32).
  Test then covers costs, same-bar fill, hindsight, in-sample and notebooks that do not trade.
* the other repositories are the training side (~80); of those, 15 notebooks chosen by crc32
  (spread over the repositories) are validation, used only to pick the GRPO checkpoint.
* GRPO trains on train minus val. Notebooks with no "yes" type but an "unclear" one have no
  definite verdict and are left out of GRPO (still scored in val / test, as real_table does).
Standard library only (plus the bundle's scripts/real_table.py for the gold labels).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"
REAL = BUNDLE / "repo" / "data" / "real"
TEST_REPOS = {"polakowo_vectorbt", "edtechre_pybroker", "backtesting.py", "cuemacro_finmarketpy"}
SPLIT_REPO, SPLIT_REPO_TEST = "quantopian_research_public", 6
N_VAL = 15
SEED = "v8"


def h(s: str) -> int:
    return zlib.crc32(f"{SEED}:{s}".encode())


def main() -> None:
    spec = importlib.util.spec_from_file_location("real_table", BUNDLE / "repo/scripts/real_table.py")
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    files = {}
    for name in ("audited", "real2"):
        for ln in (BUNDLE / f"{name}.txt").read_text().splitlines():
            if ln.strip():
                files.setdefault(name, []).append(ln.strip())
    rows = []
    for name, csvf in (("audited", "audited29_recheck.csv"), ("real2", "audited_v2.csv")):
        for lab in csv.DictReader((REAL / csvf).open(encoding="utf-8")):
            key = rt._safe(lab["path"])
            match = [f for f in files[name] if f.endswith(key)]
            assert len(match) == 1, (lab["path"], match)
            g = rt.gold(lab)
            rows.append({"key": f"{name}:{lab['id']}", "set": name, "repo": lab["path"].split("/")[0],
                         "path": lab["path"], "file": match[0],
                         "simulates_pnl": lab["simulates_pnl"] == "True",
                         "gold": g, "yes": sorted(t for t, v in g.items() if v),
                         "unclear": sorted(t for t, v in g.items() if v is None)})  # fmt: skip
    assert len(rows) == 121, len(rows)
    big = sorted((r for r in rows if r["repo"] == SPLIT_REPO), key=lambda r: h(r["key"]))
    test_big = {r["key"] for r in big[:SPLIT_REPO_TEST]}
    for r in rows:
        r["side"] = "test" if r["repo"] in TEST_REPOS or r["key"] in test_big else "train"
    train = sorted((r for r in rows if r["side"] == "train"), key=lambda r: h("val:" + r["key"]))
    # spread validation over the repositories: round-robin over repos in hash order
    by_repo: dict[str, list] = {}
    for r in train:
        by_repo.setdefault(r["repo"], []).append(r)
    order = sorted(by_repo, key=lambda k: h("repo:" + k))
    val, k = [], 0
    while len(val) < N_VAL:
        lst = by_repo[order[k % len(order)]]
        idx = k // len(order)
        if idx < len(lst) and len(lst) - idx > 1:  # keep at least one per repo in training
            val.append(lst[idx])
        k += 1
        if k > 10 * len(rows):
            break
    for r in val:
        r["side"] = "val"
    for r in rows:
        r["grpo"] = r["side"] == "train" and not (not r["yes"] and r["unclear"])

    def summary(side):
        rs = [r for r in rows if r["side"] == side]
        c = Counter(t for r in rs for t in r["yes"])
        return {"notebooks": len(rs), "repos": dict(Counter(r["repo"] for r in rs)),
                "not_trading": sum(not r["simulates_pnl"] for r in rs),
                "clean_all_types": sum(not r["yes"] and not r["unclear"] for r in rs),
                "positives": dict(sorted(c.items()))}  # fmt: skip

    out = {"version": "v8", "rules": __doc__.split("Rules")[1].split("Standard library")[0].strip(),
           "test_repos": sorted(TEST_REPOS), "split_by_notebook": {SPLIT_REPO: SPLIT_REPO_TEST},
           "summary": {s: summary(s) for s in ("train", "val", "test")},
           "grpo_train_notebooks": sum(r["grpo"] for r in rows),
           "notebooks": [{k: r[k] for k in ("key", "set", "repo", "path", "file", "side", "grpo",
                                            "simulates_pnl", "yes", "unclear")} for r in rows]}  # fmt: skip
    (REAL / "split_v8.json").write_text(json.dumps(out, indent=1) + "\n")
    with (REAL / "grpo_real_v8.jsonl").open("w") as fh:
        for r in rows:
            if r["grpo"]:
                fh.write(json.dumps({"id": "real:" + r["key"], "file": r["file"], "gold": r["gold"],
                                     "verdict": "flawed" if r["yes"] else "clean"}) + "\n")  # fmt: skip
    print(json.dumps(out["summary"], indent=1), "\ngrpo train notebooks:", out["grpo_train_notebooks"])


if __name__ == "__main__":
    main()
