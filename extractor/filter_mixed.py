"""Drop examples whose chunk is not a single statement, using the labels themselves (no network, no re-download).

A chunk is 'mixed' if its labelled concepts include ones that belong to a DIFFERENT statement than the chunk's kind
(e.g. an 'income' chunk with Assets / StockholdersEquity labels = a multi-year summary table, not the income statement).
Writes <split>_clean.jsonl next to each <split>.jsonl and prints what was removed.

    python filter_mixed.py
"""
import json
from collections import Counter

from common import DATA

SPLITS = ["train", "val", "test_main", "test_known_company"]
# Concepts that appear in only one statement. Shared ones (NetIncomeLoss, IncomeTaxExpenseBenefit,
# CashAndCashEquivalents...) are deliberately left out.
EXCLUSIVE = {
    "income": {"Revenues", "CostOfRevenue", "GrossProfit", "ResearchAndDevelopmentExpense",
               "SellingGeneralAndAdministrativeExpense", "OperatingIncomeLoss", "EarningsPerShareBasic",
               "EarningsPerShareDiluted", "WeightedAverageNumberOfDilutedSharesOutstanding"},
    "balance": {"Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
                "LiabilitiesAndStockholdersEquity", "LongTermDebtNoncurrent"},
    "cashflow": {"NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInInvestingActivities",
                 "PaymentsToAcquirePropertyPlantAndEquipment"},
}


def foreign_concepts(ex) -> set:
    kind = ex["meta"]["kind"]
    have = {f["concept"] for f in ex["target"]["facts"]}
    return {c for k, s in EXCLUSIVE.items() if k != kind for c in have & s}


def main():
    out = DATA / "extractor"
    for split in SPLITS:
        p = out / f"{split}.jsonl"
        if not p.exists():
            continue
        kept, dropped, by_kind = [], 0, Counter()
        for line in p.open():
            ex = json.loads(line)
            if foreign_concepts(ex):
                dropped += 1
                by_kind[ex["meta"]["kind"]] += 1
            else:
                kept.append(line)
        (out / f"{split}_clean.jsonl").write_text("".join(kept))
        print(f"{split:20s} kept {len(kept):5d}  dropped {dropped:4d} ({dropped/(len(kept)+dropped):.1%})  by kind {dict(by_kind)}")


if __name__ == "__main__":
    main()