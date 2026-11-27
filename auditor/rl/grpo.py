"""GRPO for the multi-turn auditor (the design notes 6.5, 8): the pieces that do not need a GPU.

One GRPO step:

1. **Rollouts** (``scripts/grpo_rollouts.py``, CPU + the vLLM server): for a few training
   pairs, both items (flawed and clean, so every step sees the contrast), ``group`` episodes
   each from the current policy at temperature ~1, with the real tools; each episode is
   scored with :func:`auditor.env.score.reward` (verdict, false-alarm penalty, types, lines,
   severities, grounding, a cost per tool call).
2. **Advantages** (:func:`group_advantages`): each episode's reward minus the mean of its
   group (the same item), divided by the group's standard deviation; groups whose episodes
   all scored the same carry no signal and are dropped.
3. **Update** (:func:`policy_loss`, torch): one gradient step on the episodes' assistant
   tokens, weighted by their advantage. With one update per batch of fresh rollouts the
   importance ratio is 1, so GRPO's clipped objective reduces to this policy gradient; the
   loss is averaged over all trained tokens of the batch (not per sequence, so long episodes
   are not down-weighted). An optional KL term (k3 estimator) keeps the policy near a frozen
   reference (the SFT adapter).

Tokens are rebuilt from the recorded messages with the base model's chat template and
:mod:`auditor.sft.multiturn` (the same assistant-only mask as SFT); vLLM's tool parser
re-serialises the arguments, so these are the canonical rendering of what the model sampled,
not its exact bytes (the usual approximation for multi-turn RL with tool calls).
"""

from __future__ import annotations

import math
import zlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def pick_pairs(pairs_by_type: Mapping[str, Sequence[str]], n_pairs: int, step: int,
               seed: int = 0) -> list[str]:  # fmt: skip
    """``n_pairs`` pair ids for ``step``, cycling through the flaw combinations so every type
    comes up regularly, each type's pairs in a fixed shuffled order (no repeats until a type
    has been used up)."""
    types = sorted(pairs_by_type)
    if not types:
        return []
    order = {t: sorted(pairs_by_type[t], key=lambda p: zlib.crc32(f"{seed}:{p}".encode()))
             for t in types}  # fmt: skip
    out = []
    for k in range(n_pairs):
        slot = step * n_pairs + k
        t = types[slot % len(types)]
        pids = order[t]
        out.append(pids[(slot // len(types)) % len(pids)])
    return out


def group_advantages(records: Iterable[Mapping[str, Any]], eps: float = 1e-6) -> dict[int, float]:
    """``{index: advantage}`` for the records whose group (same ``group`` key) has varied
    rewards; records in groups with one reward value (or alone) are left out."""
    groups: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["group"]].append((i, float(r["reward"])))
    out = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        rs = [r for _, r in members]
        mean = sum(rs) / len(rs)
        std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
        if std < eps:
            continue
        for i, r in members:
            out[i] = (r - mean) / std
    return out


def step_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What to log per step: mean reward, verdict accuracy, false alarms, calls, answers."""
    if not records:
        return {"episodes": 0}
    scores = [r.get("score") or {} for r in records]
    clean = [s for s in scores if s.get("target_verdict") == "clean"]
    flawed = [s for s in scores if s.get("target_verdict") == "flawed"]

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "episodes": len(records),
        "mean_reward": mean(float(r["reward"]) for r in records),
        "valid": mean(bool(s.get("valid")) for s in scores),
        "verdict_accuracy": mean(bool(s.get("verdict_correct")) for s in scores),
        "false_alarm_rate": mean(bool(s.get("false_alarm")) for s in clean),
        "detection_rate": mean(bool(s.get("verdict_correct")) for s in flawed),
        "mean_calls": mean(s.get("n_calls", 0) for s in scores),
        "errors": sum("error" in r for r in records),
    }


def policy_loss(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    advantages: Sequence[float],
    beta: float = 0.0,
    ref_logps: Sequence[Any] | None = None,
    n_tokens: int | None = None,
) -> tuple[Any, dict]:
    """Policy-gradient loss summed over ``rows`` (``input_ids``/``labels`` as from
    :func:`auditor.sft.multiturn.tokenize_episode`), each weighted by its advantage and
    divided by ``n_tokens`` (all trained tokens of the step, so calling this on parts of a
    batch and adding the gradients equals the whole batch). With ``beta > 0`` and the
    reference policy's log-probs of the same tokens (:func:`token_logps` under the
    reference) adds ``beta`` x the k3 KL estimate. Returns (loss, stats)."""
    import torch

    total = n_tokens or sum(sum(x != -100 for x in r["labels"][1:]) for r in rows)
    loss, kl_sum, logp_sum = 0.0, 0.0, 0.0
    for k, (r, a) in enumerate(zip(rows, advantages, strict=True)):
        lp = token_logps(model, r)
        term = -(a * lp).sum()
        if beta and ref_logps is not None:
            d = ref_logps[k].to(lp.device) - lp
            kl = (torch.exp(d) - d - 1.0).sum()
            term = term + beta * kl
            kl_sum += float(kl.detach())
        loss = loss + term / total
        logp_sum += float(lp.detach().sum())
    return loss, {"tokens": total, "kl_per_token": kl_sum / max(total, 1),
                  "logp_per_token": logp_sum / max(total, 1)}  # fmt: skip


def trained_positions(labels: Sequence[int]) -> list[int]:
    """Positions whose next token is trained on (the label there is not -100)."""
    return [p for p in range(len(labels) - 1) if labels[p + 1] != -100]


def token_logps(model: Any, row: Mapping[str, Any], chunk: int = 512) -> Any:
    """Log-probability of each trained token given everything before it (1-D, one value per
    trained token, in order). Only those positions go through the output layer: the full
    vocabulary at every position of a 6K-token episode would need gigabytes. Episodes with
    more than ``chunk`` trained tokens (a sampled answer can run long) take the output layer
    ``chunk`` positions at a time, each recomputed in the backward pass instead of kept
    (``torch.utils.checkpoint``), so memory stays that of ``chunk`` positions."""
    import torch

    dev = next(model.parameters()).device
    ids = torch.tensor([row["input_ids"]], device=dev)
    pos = torch.tensor(trained_positions(row["labels"]), device=dev)
    targets = ids[0, pos + 1]
    if len(pos) > chunk:
        return _chunked_logps(model, ids, pos, targets, chunk)
    try:
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       logits_to_keep=pos).logits[0]  # fmt: skip
        if logits.shape[0] != pos.shape[0]:  # an older version ignored the index tensor
            logits = logits[pos]
    except TypeError:  # no logits_to_keep in this version
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, pos]
    return torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None])[:, 0]


def _chunked_logps(model: Any, ids: Any, pos: Any, targets: Any, chunk: int) -> Any:
    import torch
    from torch.utils.checkpoint import checkpoint

    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = causal_lm.model(input_ids=ids, attention_mask=torch.ones_like(ids))[0][0, pos]
    head = causal_lm.get_output_embeddings()

    def part(h, t):
        return torch.log_softmax(head(h).float(), dim=-1).gather(1, t[:, None])[:, 0]

    return torch.cat([checkpoint(part, hidden[i : i + chunk], targets[i : i + chunk],
                                 use_reentrant=False)
                      for i in range(0, len(pos), chunk)])  # fmt: skip
