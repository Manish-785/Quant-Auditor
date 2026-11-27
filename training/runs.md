# Training and evaluation runs

One row per run. Run names follow `{component}-{method}-{model}-d{data_version}-s{seed}`
(the design notes section 6.3). Paste the exact config path and commit hash.

| Date | Run name | Account | Config | Commit | Data version | GPU-h | Key metrics | Notes |
|---|---|---|---|---|---|---|---|---|

## Infra log

- 2026-10-08 | Kaggle setup done on B (Arpita): 2× Tesla T4 (cc 7.5, 15 GB each), torch 2.11+cu128, quota 30 h/week.
- (pending) Kaggle setup on A (Manish).

 2026-10-17 | B | vLLM constrained JSON (auditor_v3.json), base Qwen3-4B-Instruct-2507, fp16, 1×T4
  vllm 0.31.0, torch 2.13.0 (cu13.0), gpu_memory_utilization 0.85, max_model_len 4096, max_tokens 768
  free 20/40 valid; constrained 40/40 valid, 0 truncated (schema + clean<=>no-findings check only)
  Content wrong on base model (expected). Setup needs: nvidia-cuda-runtime + LD_LIBRARY_PATH fix, torchaudio uninstalled.

## Extractor

- 2026-10-31 | extractor-sft-q3-4b-d1-s3407 | B (Arpita) | kaggle/extractor_sft/sft.ipynb, qa-extractor-data v1 | 1 epoch, 424 steps, 6,773 ex, 55 s/step, 6.5 h | val loss 0.0114 -> 0.0069 | superseded: smoke eval showed guessed dates (no fiscal-year line)
- 2026-11-01 | extractor-sft-q3-4b-d2-s3407 | B (Arpita) | kaggle/extractor_sft/sft.ipynb, qa-extractor-data v2 (build 16a3b043d43c38a9) | 1 epoch, 419 steps, 6,698 ex (8 O'Reilly income statements > 4,096 tokens dropped), 47 s/step, 5.5 h | val loss 0.0091 -> 0.0051, flat from step 350 | report: runs/kaggle-extractor-sft-v2/sft_report.json
- 2026-11-02 | extractor eval, d2 adapter vs base | B | kaggle/extractor_eval/eval.ipynb, vLLM 0.31, one T4, constrained decoding (schemas/extractor_v3.json), answer cap 3,072 | ~12 h (session limit: base finished 1,047 of 1,112 known-company examples; scored locally) | fine-tuned: test_main 144 ex: valid 1.000, value recall 0.969 [0.951, 0.984], precision 0.939, unit/scale error 0, hallucination 0.001; test_known_company 1,112 ex: valid 1.000, recall 0.972 [0.968, 0.976], precision 0.947, unit/scale 0, hallucination 0.002. Base (same examples): test_main valid 0.833, recall 0.214, precision 0.106, scale errors 0.585 of matched-by-number, hallucination 0.432; known (1,047) valid 0.872, recall 0.118, hallucination 0.447. Recall gain +0.75 [0.69, 0.82] / +0.85 [0.84, 0.87] | outputs: runs/kaggle-extractor-eval-new/
