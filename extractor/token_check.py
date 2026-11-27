"""Step 3: count tokens for statement chunks in ~20 real 10-Ks -> decides 4K vs 8K chunk limit.
Writes data/extractor/token_check.md.

    SEC_USER_AGENT="Name email@x.com" python token_check.py
"""
import numpy as np
import pandas as pd

from common import DATA, SEC, SEED, filing_url, list_filings, make_token_counter
from filings import extract_statements, render

N_FILINGS = 20


def main():
    sec = SEC()
    count, tok_name = make_token_counter()
    cos = pd.read_csv(DATA / "extractor" / "companies.csv", dtype={"cik": str})
    rng = np.random.default_rng(SEED)
    rows, picked = [], 0
    for _, co in cos.sample(frac=1.0, random_state=SEED).iterrows():
        if picked >= N_FILINGS:
            break
        fl = list_filings(sec, co["cik"])
        ks = fl[(fl["form"] == "10-K") & (fl["filed_date"] >= "2012-01-01")]
        if ks.empty:
            continue
        k = ks.iloc[int(rng.integers(len(ks)))]
        html = sec.get(filing_url(co["cik"], k["accession"], k["primary_doc"]), cache=False)
        chunks = extract_statements(html)
        picked += 1
        found = {c.kind for c in chunks}
        for kind in ("income", "balance", "cashflow"):
            c = next((c for c in chunks if c.kind == kind), None)
            rows.append({"ticker": co["ticker"], "filed": k["filed_date"], "kind": kind,
                         "found": c is not None, "tokens": count(render(c.scale_line, c.header_rows, c.body_rows)) if c else None,
                         "scale_missing": bool(c and c.scale_line is None), "n_rows": len(c.body_rows) if c else 0})
        print(f"{picked}/{N_FILINGS} {co['ticker']} {k['filed_date']} statements found: {sorted(found)}")
    df = pd.DataFrame(rows)
    ok = df[df["found"]]
    lines = [f"# Token check ({tok_name}), {picked} filings", "",
             f"- statements found: {len(ok)}/{len(df)} ({len(ok)/len(df):.0%})",
             f"- scale line missing: {int(ok['scale_missing'].sum())}/{len(ok)}",
             f"- fit in 4K tokens: {(ok['tokens'] <= 4096).mean():.0%}   fit in 8K: {(ok['tokens'] <= 8192).mean():.0%}",
             f"- tokens p50 / p90 / max: {ok['tokens'].quantile(.5):.0f} / {ok['tokens'].quantile(.9):.0f} / {ok['tokens'].max():.0f}",
             "", "Rule from the design notes: switch to 8K only if MANY statements do not fit in 4K "
             "(suggested threshold: more than 10% over). Oversized statements are split by rows with scale line + headers repeated.",
             "", df.to_string(index=False)]
    if "ESTIMATE" in tok_name:
        lines.insert(2, "- **WARNING: token counts are a estimate. Re-run where the Qwen3 tokenizer can download (Kaggle, Internet on).**")
    (DATA / "extractor" / "token_check.md").write_text("\n".join(lines))
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
