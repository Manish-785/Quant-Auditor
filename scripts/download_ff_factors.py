"""Download the daily Fama-French five factors and momentum from Kenneth French's data library.

    python scripts/download_ff_factors.py

Writes ``data/factors/ff_factors_daily.csv`` (date, mkt_rf, smb, hml, rmw, cma, mom, rf;
percent, exactly as published) and ``data/factors/manifest.json`` (source URLs, download
time, SHA-256 of each zip, date range). Commit both so everyone uses the same version:
French revises the files when CRSP is updated. Needs internet access to
mba.tuck.dartmouth.edu (blocked in the cloud workspace; run it on your own machine).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.validator.factors import FACTORS_PATH, MANIFEST_PATH, parse_french_csv  # noqa: E402

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "F-F_Momentum_Factor_daily_CSV.zip",
}


def fetch(name: str) -> tuple[str, str]:
    req = urllib.request.Request(
        BASE + name, headers={"User-Agent": "Mozilla/5.0 (quant-auditor research script)"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(csvs) != 1:
            raise ValueError(f"{name}: expected one CSV inside, found {csvs}")
        text = z.read(csvs[0]).decode("latin-1")
    return text, hashlib.sha256(raw).hexdigest()


def main() -> None:
    ff5_text, ff5_hash = fetch(FILES["ff5"])
    mom_text, mom_hash = fetch(FILES["mom"])
    ff5, mom = parse_french_csv(ff5_text), parse_french_csv(mom_text)
    df = ff5.join(mom[["mom"]], how="inner")
    n_missing = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    cols = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom", "rf"]
    FACTORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(FACTORS_PATH, date_format="%Y-%m-%d", float_format="%.4f")
    manifest = {
        "source": BASE,
        "files": {FILES["ff5"]: ff5_hash, FILES["mom"]: mom_hash},
        "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "units": "percent per day, as published",
        "first_date": str(df.index[0].date()),
        "last_date": str(df.index[-1].date()),
        "n_rows": len(df),
        "rows_dropped_missing": n_missing,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
