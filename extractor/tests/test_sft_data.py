"""Extractor SFT pieces: loss mask on the answer only, the output schema, the Kaggle bundle, the config.

    python extractor/tests/test_sft_data.py      (or pytest)
"""
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent), str(ROOT), str(ROOT / "kaggle" / "extractor_sft")]

import sft_data as S

EX = {"id": "e1", "task": "extract", "prompt": "Extract ...\n\nExcerpt:\n(in millions)\nNet sales | 391,035 | 383,285",
      "target": {"facts": [{"concept": "Revenues", "value": 391035, "scale": 1000000, "unit": "USD",
                            "period_start": "2023-10-01", "period_end": "2024-09-28", "period_label": "FY2024",
                            "source_span": "Net sales | 391,035 | 383,285"}]},
      "meta": {"split": "train", "group": "0000320193", "fy": 2024, "kind": "income",
               "filing": {"form": "10-K", "filed_date": "2024-11-01", "accession": "0000320193-24-000123"}}}


class ChatTok:
    """A ChatML-like tokenizer: one token per word or punctuation run, with character offsets (like a fast tokenizer)."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        import re
        spans = [m.span() for m in re.finditer(r"<\|[^|]+\|>|\w+|[^\w\s]+|\s+", text)]
        return {"input_ids": [hash(text[a:b]) % 50000 for a, b in spans], "offset_mapping": spans}


def test_loss_mask_covers_the_answer_only():
    tok = ChatTok()
    rows, rep = S.tokenize_examples(tok, [EX], max_len=10_000)
    r = rows[0]
    full = tok.apply_chat_template(S.messages(EX))
    spans = tok(full)["offset_mapping"]
    trained = "".join(full[a:b] for (a, b), lab in zip(spans, r["labels"]) if lab != S.IGNORE)
    assert trained == S.target_text(EX) + "<|im_end|>\n"                 # the JSON answer and the end of the turn
    assert "meta" not in full and "accession" not in full                # meta is never shown
    assert rep["kept"] == 1 and rep["tokens"]["max"] == len(r["input_ids"])


def test_over_long_examples_are_dropped_not_truncated():
    rows, rep = S.tokenize_examples(ChatTok(), [EX], max_len=20)
    assert rows == [] and rep["dropped_over_max_len"] == 1


def test_schema_accepts_targets_and_rejects_a_generated_filing_block():
    import jsonschema
    schema = json.loads((ROOT / "schemas" / "extractor_v3.json").read_text())
    v = jsonschema.Draft7Validator(schema)
    assert not list(v.iter_errors(EX["target"]))
    assert list(v.iter_errors(dict(EX["target"], filing=EX["meta"]["filing"])))
    bad = json.loads(json.dumps(EX["target"]))
    bad["facts"][0]["concept"] = "SalesRevenueNet"
    assert list(v.iter_errors(bad))
    bal = json.loads(json.dumps(EX["target"]))
    bal["facts"][0].update(concept="Assets", period_start=None)
    assert not list(v.iter_errors(bal))


def test_bundle():
    import build_dataset as BD
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        data = d / "data"
        data.mkdir()
        for s in BD.SPLITS:
            (data / f"{s}_final.jsonl").write_text(json.dumps(dict(EX, id=s)) + "\n")
        (data / "companies.csv").write_text("cik,ticker,split\n0000320193,AAPL,val\n")
        (data / "build_stats.json").write_text(json.dumps({"build_version": "abc"}))
        (data / "check_report.json").write_text(json.dumps([{"check": "x", "status": "PASS"}]))
        z = BD.build(data, d / "out", "me")
        out = z.with_suffix("")
        names = {p.name for p in out.iterdir()}
        assert {"sft_data.py", "extractor_eval.py", "common.py", "filings.py", "extractor_v3.json",
                "check_extractor_data.py", "README.md", "card.json", "train_final.jsonl"} <= names
        card = json.loads((out / "card.json").read_text())
        assert card["examples"]["train"] == 1 and card["build_version"] == "abc" and card["check"]["PASS"] == 1
        sys.path.insert(0, str(out))                                     # the bundle's code imports on its own
        import importlib
        loaded = importlib.import_module("sft_data")
        assert loaded.load_split(out, "val")[0]["id"] == "val"


def test_config_loads():
    try:
        from training.config import load_config
    except ImportError:
        return                                                           # pydantic not installed here
    cfg = load_config(ROOT / "training" / "configs" / "extractor-sft.yaml")
    assert cfg.run.task == "extract" and cfg.model.max_seq_length == 4096


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
