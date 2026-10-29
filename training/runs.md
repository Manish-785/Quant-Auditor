# Training and evaluation runs

One row per run. Run names follow `{component}-{method}-{model}-d{data_version}-s{seed}`
(context.md section 6.3). Paste the exact config path and commit hash.

| Date | Run name | Account | Config | Commit | Data version | GPU-h | Key metrics | Notes |
|---|---|---|---|---|---|---|---|---|

## Infra log

- 2026-10-08 | Kaggle setup done on B (Arpita): 2× Tesla T4 (cc 7.5, 15 GB each), torch 2.11+cu128, quota 30 h/week.
- (pending) Kaggle setup on A (Manish).

 2026-10-17 | B | vLLM constrained JSON (auditor_v3.json), base Qwen3-4B-Instruct-2507, fp16, 1×T4
  vllm 0.31.0, torch 2.13.0 (cu13.0), gpu_memory_utilization 0.85, max_model_len 4096, max_tokens 768
  free 20/40 valid; constrained 40/40 valid, 0 truncated (schema + clean<=>no-findings check only)
  Content wrong on base model (expected). Setup needs: nvidia-cuda-runtime + LD_LIBRARY_PATH fix, torchaudio uninstalled.
