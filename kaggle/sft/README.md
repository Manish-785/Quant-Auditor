# Multi-turn auditor SFT data (`qa-auditor-traj-data`)

Teacher trajectories for supervised fine-tuning of the multi-turn auditor (the design notes 6.5).
Each episode is one audit: the system prompt, the task (numbered code + what it printed),
then the auditor's tool calls and the tools' results, ending with `submit_audit`. A scripted
teacher that knows the label made them with the real tools on the real code.

Build: `python kaggle/sft/build_dataset.py --kaggle-user <you>` after
`scripts/build_trajectories.py`; upload `kaggle/sft/build/qa-auditor-traj-data.zip` as a
private Kaggle Dataset. Config: `training/configs/auditor-sft-multiturn.yaml`.

## Train and evaluate on Kaggle

1. **Train:** new notebook → *File → Import notebook* → `kaggle/sft/sft.ipynb`. Settings:
   *GPU T4 x2*, Internet on, *Add data* → `qa-auditor-traj-data`. *Save Version → Save & Run
   All* (about 1–2 hours). Output: `auditor-lora/` (the LoRA adapter) and `sft_report.json`
   (lengths, train / val loss, the model's first turn on a validation episode). Set
   `MAX_STEPS = 5` first for a quick check that everything installs and runs. If Unsloth fails
   to install or load, set `USE_UNSLOTH = False` (plain transformers + peft + bitsandbytes).
2. **Evaluate:** open the baseline notebook (`kaggle/baseline/baseline.ipynb`, with the
   `qa-auditor-baseline` dataset rebuilt from gen-v2), *Add data → Notebook output* → the
   training notebook. It serves the adapter next to the base model (`--enable-lora`) and runs
   both on the same test items with the real tools: files `sft_*.jsonl` / `*.summary.json`
   for the trained auditor, the others for the base model (`RUN_BASE`).

## Files

| file | what |
|---|---|
| `train.jsonl`, `val.jsonl` | one episode per line: `id`, `messages`, `meta` |
| `tools.json` | the four tool specs; pass as `tools=` to the chat template |
| `card.json` | counts per flaw type and role, source items, system prompt |
| `multiturn.py` | tokenization with an assistant-only loss mask (no other imports from the repo) |

`messages` are in the OpenAI / Qwen tool-calling format, exactly what vLLM sends and receives
when the model is served with `--enable-auto-tool-choice --tool-call-parser hermes`:
`system`, `user`, then `assistant` turns (a short text plus one `tool_calls` entry whose
`arguments` is a JSON string) alternating with `tool` turns (`content` = the tool's JSON
result as a string). The last assistant turn calls `submit_audit`. `meta` (split, template,
role, flaw type, calls, whether the code ran) is for analysis only: **never put it in the
prompt**. About 40% of episodes are code-only (the code "cannot be run here"; the teacher
answers by reading, severity `unknown`), as most real notebooks.

## Use

```python
import sys
sys.path.append("/kaggle/input/qa-auditor-traj-data")
from multiturn import load_split, tokenize_split
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
train, tools = load_split("/kaggle/input/qa-auditor-traj-data", "train")
rows, report = tokenize_split(tok, train, tools, max_len=8192)
print(report)  # kept / dropped, token p50 / p95 / max, share of tokens trained on
```

`rows` are `{"id", "input_ids", "labels", "attention_mask"}`; `labels` are -100 outside the
assistant turns (system prompt, task and tool results are context, not targets). Feed them to
the trainer as a pre-tokenized dataset with a collator that pads `labels` with -100 (e.g.
`DataCollatorForSeq2Seq(tok, label_pad_token_id=-100)`); do not let the trainer re-apply a
chat template or `assistant_only_loss` (Qwen3's template has no generation tags).
If the chat template renders earlier turns differently once later turns exist (so the
prefix method cannot locate a turn), `tokenize_episode` falls back to the ChatML markers
(`<|im_start|>assistant` ... `<|im_end|>`) mapped by character offsets, and raises if
neither works; the report's `methods` says which one was used.

- **Length:** `max_seq_length` 8192. Episodes over it are dropped, never truncated (a cut
  episode loses its answer); the report lists them.
- **Shuffle** the training rows (the file is in pair order: a control right after its
  flawed item).
- **Evaluation** is by running the model in the environment on the test items, not by loss:
  serve the LoRA with vLLM and run `scripts/run_agent.py --policy endpoint` as in
  `kaggle/baseline/baseline.ipynb` (same tools, same scoring). The baseline numbers to beat
  are in the design notes 6.5.
