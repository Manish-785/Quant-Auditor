# Pipeline audit: PUBLICATION_LAG evidence on extracted vs gold fundamentals

40 pairs per table (annual quality_roe / profitability, 2013-2025). Severity = the auditor's label (measured lag effect vs its true fix); truncation = share of cut dates whose earlier decisions change (the tool that shows the lag).

| table | pairs | same severity as gold | mean abs change in effect (Sharpe) | severity counts (high/medium/low) | truncation fires on flawed | fires on control |
|---|---|---|---|---|---|---|
| gold | 40 | 100% | 0.000 | 0/0/40 | 100% | 0% |
| extractor | 40 | 100% | 0.014 | 0/0/40 | 100% | 0% |
| xbrl | 40 | 100% | 0.043 | 0/0/40 | 98% | 0% |
