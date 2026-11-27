# GRPO on Kaggle

Reinforcement learning on top of the SFT auditor (the design notes 6.5, 8): `grpo.ipynb` serves the
current LoRA with vLLM on one T4 and trains it on the other.

Each step takes about 8 minutes: the next step's rollouts run in the background while this step trains (policy one update behind); run 1 without that took 14 minutes a step.

1. **Rollouts** (`scripts/grpo_rollouts.py`, in the tools environment): `PAIRS` training pairs
   (cycling through the flaw combinations), both items of each, `GROUP` episodes per item at
   temperature 1 with the real tools; each scored with `auditor.env.score.reward`.
2. **Advantages** (`auditor/rl/grpo.py`): reward minus the item's group mean, over its standard
   deviation; groups with one reward value are dropped.
3. **Update:** one AdamW step on the auditor's tokens (assistant-only mask, as in SFT), weighted
   by advantage and averaged over all trained tokens; gradient norm clipped at 1. Optional KL
   towards the SFT adapter (`BETA`).
4. The new adapter is saved and loaded into the running server
   (`/v1/load_lora_adapter`) as `auditor-<step + 1>`.

## Run

1. Upload the latest `qa-auditor-baseline` (it carries `train_items.jsonl.gz` and the scripts).
2. New notebook → *File → Import notebook* → `kaggle/grpo/grpo.ipynb`. Settings: **GPU T4 x2**,
   Internet on. *Add data*: `qa-auditor-baseline` and the SFT notebook's output.
3. *Save Version → Save & Run All*. It stops at `MAX_HOURS` (8 by default).
4. Evaluate: in the evaluation notebook, replace the SFT notebook's output with this one's (its
   `auditor-lora` is the final GRPO adapter).
5. To train more steps: a new version of this notebook (or a copy) with **this notebook's
   output attached instead of the SFT notebook's** (only one adapter may be attached). It
   starts from that run's final adapter, finds its `grpo_log.jsonl` and goes on from the next
   step (the pair schedule continues; the log keeps the earlier steps). `STEPS` counts this
   session's steps. The optimizer state is not carried over (AdamW starts fresh at the same
   learning rate).

`grpo_log.jsonl` has one line per step: mean reward, verdict accuracy, false-alarm and detection
rates, calls, episodes trained on, gradient norm. A rising reward with falling false alarms is
the signal to look for; a falling call count is the per-call cost at work.

Tested on CPU with a tiny random model, a fake model server and mocked adapter loading (loop,
tokenization, update, saving); the 4-bit model, vLLM's runtime LoRA loading and the timings
need the GPU.

## Settings learned from run 1 (2026-10-25)

* `CALL_COST = 0` (rollouts' `--call-cost`): with the evaluation reward's 0.05 per tool call,
  one update at `LR = 1e-5` halved the tool calls (0.63 -> 0.22 a step later, detection 69% ->
  44%). On the training templates the SFT model reads the code well enough that any cost
  teaches it to skip the checks it needs on new code. `LR` is now 5e-6.
* Run 1 then failed at step 1: CUDA out of memory in the backward pass of one long sampled
  episode. `auditor.rl.grpo.token_logps` now takes the output layer 512 trained positions at a
  time (checkpointed), an episode that still does not fit is skipped (`oom_skipped`), memory
  segments are expandable, and an error ends the loop with the adapters trained so far saved.
