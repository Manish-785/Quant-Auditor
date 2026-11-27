"""Data for the replay demo (report/demo/quant-auditor-demo.html): curated synthetic pairs, real
notebooks and extraction examples from the recorded runs.

    python scripts/build_demo_data.py   # writes report/demo/data.json
"""
import csv, glob, gzip, json, os, re
from collections import Counter
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "report/demo/data.json"

def load(p):
    d = {}
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); d[str(r["id"]).replace("\\", "/")] = r
    return d

def code_and_output(rec):
    u = next(m for m in rec["messages"] if m["role"] == "user")["content"]
    m = re.search(r"```python\n(.*?)\n```", u, re.S)
    code = m.group(1) if m else u
    rest = u[m.end():].strip() if m else ""
    out = ""
    mo = re.search(r"```(?:text)?\n(.*?)\n```", rest, re.S)
    if mo: out = mo.group(1)
    return code, out

def findings(rec):
    if rec is None: return None
    a = rec.get("answer") or {}
    return {"verdict": a.get("verdict"), "findings": [
        {k: f.get(k) for k in ("flaw_type", "line", "severity", "explanation")} for f in a.get("findings") or []],
        "calls": len(rec.get("calls") or [])}

def steps(rec, max_obs=900):
    if rec is None: return []
    out, msgs = [], rec["messages"]
    for i, m in enumerate(msgs):
        if m["role"] != "assistant": continue
        for tc in m.get("tool_calls") or []:
            name = tc["function"]["name"]; args = tc["function"]["arguments"]
            obs = ""
            for n in msgs[i + 1:]:
                if n["role"] == "tool": obs = str(n.get("content")); break
                if n["role"] == "assistant": break
            text = m.get("content") or ""
            if "__mpthought__" in str(tc.get("id")): text = text  # Claude: reasoning not returned by the proxy
            out.append({"text": text[:2500], "tool": name, "args": args[:1500],
                        "obs": obs[:max_obs] + ("…" if len(obs) > max_obs else "") if name != "submit_audit" else ""})
    return out

# ---------- synthetic ----------
items = {}
for src in ("data/auditor/gen-v2/items.jsonl.gz", "data/auditor/fund-v1/items.jsonl.gz"):
    for l in gzip.open(src, "rt", encoding="utf-8"):
        it = json.loads(l); items[it["id"]] = it
R = {
    "ours": load("runs/kaggle-grpo-v6-eval/sft_test_tools.jsonl"),
    "claude": load("runs/kaggle-frontier/frontier_test_tools.jsonl"),
    "untrained": load("runs/kaggle-grpo-v6-eval/test_tools.jsonl"),
    "rules": load("runs/rules/rules_test_code_only.jsonl"),
}
RF = {
    "ours": load("runs/kaggle-grpo-v6-eval/sft_fund_pl_tools.jsonl"),
    "claude": load("runs/kaggle-frontier/frontier_fund_pl_tools.jsonl"),
    "untrained": load("runs/kaggle-grpo-v6-eval/fund_pl_tools.jsonl"),
    "rules": load("runs/rules/rules_fund_pl_code_only.jsonl"),
}
def pair_ids(runs):
    common = set.intersection(*(set(r) for r in runs.values()))
    pairs = {}
    for i in common:
        pid, role = i.rsplit(":", 1)
        pairs.setdefault(pid, set()).add(role)
    return sorted(p for p, roles in pairs.items() if roles == {"flawed", "control"})

def types_of(rec):
    return {f.get("flaw_type") for f in (rec.get("answer") or {}).get("findings") or []}

def pick(runs, flaw, prefer=None):
    cands = [p for p in pair_ids(runs) if p.split(":")[1] == flaw]
    if prefer:
        good = [p for p in cands if prefer(p)]
        if good: return good[0]
    return cands[0] if cands else None

plan = [
    ("LOOKAHEAD_SHIFT", R, "The signal peeks at the future", lambda p: "LOOKAHEAD_SHIFT" in types_of(R["ours"][p + ":flawed"]) and R["ours"][p + ":flawed"]["calls"]),
    ("COSTS_MISSING", R, "No trading costs", lambda p: "COSTS_MISSING" in types_of(R["ours"][p + ":flawed"])),
    ("SAME_BAR_FILL", R, "Trading at the close that made the signal", lambda p: "SAME_BAR_FILL" in types_of(R["ours"][p + ":flawed"]) and "SAME_BAR_FILL" not in types_of(R["claude"][p + ":flawed"])),
    ("IN_SAMPLE_REPORT", R, "Parameters tuned on the reported data", None),
    ("PUBLICATION_LAG", RF, "Earnings used before they were filed", lambda p: "PUBLICATION_LAG" in types_of(RF["ours"][p + ":flawed"])),
]
synthetic = []
for flaw, runs, title, pref in plan:
    p = pick(runs, flaw, pref)
    if not p: continue
    case = {"pair": p, "flaw": flaw, "title": title, "items": []}
    for role in ("flawed", "control"):
        iid = f"{p}:{role}"
        it = items[iid]
        code, out = code_and_output(runs["ours"][iid])
        lab = [{"flaw_type": f["flaw_type"], "line": f["line"], "span": f.get("line_span"), "severity": f["severity"],
                "effect": {k: v for k, v in f["effect"].items() if k in ("metric", "delta", "z", "break_even_bps", "expected_inflation")}}
               for f in it["findings"]] if role == "flawed" else []
        case["items"].append({"id": iid, "role": role, "template": it["template"], "family": it["family"],
                              "code": code, "printed": out[:3000], "label": lab,
                              "models": {k: findings(r.get(iid)) for k, r in runs.items()},
                              "steps": {"ours": steps(runs["ours"].get(iid)), "claude": steps(runs["claude"].get(iid))}})
    synthetic.append(case)

# ---------- real notebooks ----------
labs = {}
for f, s in (("data/real/audited_v2.csv", "new"), ("data/real/audited29_recheck.csv", "recheck")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        r["set"] = s; labs[r["path"]] = r
safe = lambda rel: "/".join(re.sub(r"[^A-Za-z0-9._-]", "_", x) for x in rel.split("/"))
RR = {}
for k, (a, b) in {"ours": ("kaggle-grpo-v6-eval/sft_audited", "kaggle-real2-eval/sft_real2"),
                  "claude": ("kaggle-frontier/frontier_audited", "kaggle-frontier/frontier_real2"),
                  "untrained": ("kaggle-grpo-v6-eval/audited", "kaggle-real2-eval/real2"),
                  "rules": ("rules/rules_audited", "kaggle-real2-eval/rules_real2")}.items():
    RR[k] = {**load(f"runs/{a}_code_only.jsonl"), **load(f"runs/{b}_code_only.jsonl")}
def rec_for(runs, path):
    key = safe(path)
    return next((r for p, r in runs.items() if p.endswith(key)), None)
TYPECOLS = {"SAME_BAR_FILL": "same_bar_fill", "LOOKAHEAD_SHIFT": "lookahead_shift", "FWD_LABEL_OVERLAP": "fwd_label_overlap",
            "SHUFFLED_CV": "shuffled_cv", "FULL_SAMPLE_FIT": "full_sample_fit", "IN_SAMPLE_REPORT": "in_sample_report",
            "HINDSIGHT_UNIVERSE": "hindsight_universe", "PUBLICATION_LAG": "publication_lag"}
def label_types(lab):
    yes = {t for t, c in TYPECOLS.items() if lab["label_" + c] == "yes"}
    unclear = {t for t, c in TYPECOLS.items() if lab["label_" + c] == "unclear"}
    if lab["ref_costs_missing"] == "True": yes.add("COSTS_MISSING")
    return yes, unclear
rows = []
for path, lab in labs.items():
    recs = {k: rec_for(r, path) for k, r in RR.items()}
    if any(v is None for v in recs.values()): continue
    yes, unclear = label_types(lab)
    pred = {k: types_of(v) for k, v in recs.items()}
    rows.append((path, lab, recs, yes, unclear, pred))
asg = {r["path"]: r for r in csv.DictReader(open("data/real/labelling/assignment.csv", encoding="utf-8"))}
def lib(path): return (asg.get(path, {}).get("library") or "?")
chosen, why = [], {}
def take(cond, reason, n=1):
    k = 0
    for row in rows:
        if row[0] in chosen: continue
        if cond(*row):
            chosen.append(row[0]); why[row[0]] = reason; k += 1
            if k >= n: return
take(lambda p, l, r, y, u, pr: lib(p) == "fastquant" and "SAME_BAR_FILL" in y and "SAME_BAR_FILL" in pr["ours"] and "SAME_BAR_FILL" not in pr["claude"],
     "A library default fills at the signal's close: our model catches it, Claude does not")
take(lambda p, l, r, y, u, pr: l["simulates_pnl"] == "False" and not y and len(pr["ours"]) >= 2 and not pr["claude"],
     "A lecture that never trades: our model still reports several flaws", 2)
take(lambda p, l, r, y, u, pr: y == {"COSTS_MISSING"} and all("COSTS_MISSING" in pr[k] for k in ("ours", "claude")),
     "No trading costs: every model finds it")
take(lambda p, l, r, y, u, pr: "HINDSIGHT_UNIVERSE" in y and "HINDSIGHT_UNIVERSE" in pr["claude"],
     "Stocks chosen with hindsight")
take(lambda p, l, r, y, u, pr: "IN_SAMPLE_REPORT" in y and "IN_SAMPLE_REPORT" in pr["claude"],
     "The best parameters are reported on the data used to pick them")
take(lambda p, l, r, y, u, pr: lib(p) == "zipline" and not y - {"HINDSIGHT_UNIVERSE"} and "COSTS_MISSING" in pr["ours"],
     "Costs come from library defaults: our model flags missing costs anyway")
take(lambda p, l, r, y, u, pr: "FULL_SAMPLE_FIT" in y, "Statistics fitted on the whole sample")
real = []
for path in chosen:
    lab = labs[path]; recs = {k: rec_for(r, path) for k, r in RR.items()}
    code, _ = code_and_output(recs["ours"])
    lines = code.split("\n")
    yes, unclear = label_types(lab)
    real.append({"path": path, "repo": lab["repo"], "notebook": lab["notebook"], "library": lib(path), "why": why[path],
                 "simulates_pnl": lab["simulates_pnl"] == "True", "label_yes": sorted(yes), "label_unclear": sorted(unclear),
                 "code": "\n".join(lines[:450]), "code_lines": len(lines),
                 "models": {k: findings(v) for k, v in recs.items()}})

# ---------- pipeline ----------
summ = json.load(open("runs/pipeline/v1/summary.json"))
pipeline = {"conditions": [{k: c[k] for k in ("condition", "runs", "mean_sharpe", "mean_abs_d_sharpe", "abs_d_ci", "share_abs_d_over_0.1", "mean_holdings_distance")} for c in summ["by_condition"]],
            "fact_errors": summ["fact_errors"], "companies": len(summ["universe"]), "period": summ["period"]}
gold = {}
for f in glob.glob("data/arpita/test_main_final.jsonl") + glob.glob("data/extractor/test_main*.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); gold.setdefault(r["id"], r)
preds = load("runs/kaggle-extractor-eval-new/extractor_runs/sft_test_main.jsonl")
base = load("runs/kaggle-extractor-eval-new/extractor_runs/base_test_main.jsonl")
ex = []
def key(f): return (f.get("concept"), round(float(f.get("value", 0)) * float(f.get("scale", 1)), 2))
for i, p in preds.items():
    g = gold.get(i)
    if not g: continue
    try:
        pf = json.loads(p["output"])["facts"]; gf = g["target"]["facts"]
    except Exception:
        continue
    gk = {key(f) for f in gf}; pk = {key(f) for f in pf}
    excerpt = g["prompt"].split("Excerpt:\n", 1)[-1]
    if 4 <= len(gf) <= 9 and len(excerpt) < 2500:
        try: bf = json.loads(base[i]["output"])["facts"] if i in base else None
        except Exception: bf = None
        ex.append({"id": i, "excerpt": excerpt, "gold": gf, "pred": pf, "base": bf, "all_right": gk == pk})
ex.sort(key=lambda e: (not e["all_right"], e["id"]))
pipeline["examples"] = ex[:2] + [e for e in ex if not e["all_right"]][:1]
json.dump({"synthetic": synthetic, "real": real, "pipeline": pipeline}, open(OUT, "w"), indent=0)
print("synthetic", [(c["flaw"], c["pair"]) for c in synthetic])
print("real", [(r["notebook"][:30], r["why"][:40]) for r in real])
print("extraction examples", [(e["id"][-30:], e["all_right"]) for e in pipeline["examples"]], "| size", os.path.getsize(OUT))
