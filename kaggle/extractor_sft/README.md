# qa-extractor-data

Extractor SFT and evaluation data (the design notes sections 6-9), built by `extractor/build_examples.py` -> `filter_mixed.py`
-> `finalize_extractor_data.py` and checked by `check_extractor_data.py`; packed by `kaggle/extractor_sft/build_dataset.py`.

**Files.** `{train,val,test_main,test_known_company}_final.jsonl`: one example per line, `id`, `task` ("extract"),
`prompt` (instruction + statement excerpt, inline XBRL removed), `target` (`{"facts": [...]}`, contract v3: value as
printed, scale, unit, period dates, period_label, verbatim `source_span`; latest period of the filing only), `meta`
(split, group = CIK, fy, kind, `filing` = form / filed_date / accession from EDGAR, attached after extraction; **never
show `meta` to the model**). Splits by company and time (cutoff FY2023): train/val companies up to FY2023; `test_main` =
held-out companies after FY2023; `test_known_company` = training companies after FY2023. `companies.csv` (250
companies, 200/25/25), `build_stats.json`, `card.json` (counts, build version, checker verdict).

**Code.** `sys.path.append(<this folder>)`, then:
* `from sft_data import load_split, messages, prompt_messages, tokenize_examples`: chat messages (user = prompt,
  assistant = target as compact JSON, no system prompt) and token ids with the loss on the answer only;
* `from extractor_eval import evaluate, score_example, reward`: value recall/precision, unit/scale errors,
  citation-verified hallucination rate, GRPO reward (needs `common.py`, `filings.py`, `requests`, `bs4`, `pandas`);
* `extractor_v3.json`: JSON Schema of the answer for constrained decoding;
* `check_extractor_data.py --data . --tokenizer Qwen/Qwen3-4B-Instruct-2507`: the data checks with token counts.

**Notebooks.** `kaggle/extractor_sft/sft.ipynb` (QLoRA SFT; timing run first with `MAX_STEPS = 25`) and
`kaggle/extractor_eval/eval.ipynb` (vLLM, base vs adapter on the test splits).
