"""GRPO pieces (auditor.rl.grpo): pair schedule, group advantages, and the policy-gradient
loss on a tiny random model (CPU)."""

import pytest

from auditor.rl.grpo import group_advantages, pick_pairs, step_metrics, trained_positions


def test_pairs_cycle_through_types_without_repeats():
    by_type = {"A": [f"a{i}" for i in range(5)], "B": [f"b{i}" for i in range(3)]}
    first = [p for s in range(4) for p in pick_pairs(by_type, 2, s)]
    assert [p[0] for p in first] == ["a", "b"] * 4  # alternating types
    assert len(set(p for p in first if p.startswith("b"))) == 3  # all b's before a repeat
    assert pick_pairs(by_type, 2, 3) == pick_pairs(by_type, 2, 3)  # deterministic


def test_group_advantages_drop_flat_groups_and_standardise():
    recs = [{"group": "x", "reward": r} for r in (1.0, 0.0, 1.0, 0.0)]
    recs += [{"group": "y", "reward": 0.5}, {"group": "y", "reward": 0.5}]  # no signal
    recs += [{"group": "z", "reward": 2.0}]  # alone
    adv = group_advantages(recs)
    assert set(adv) == {0, 1, 2, 3}
    assert adv[0] == pytest.approx(1.0) and adv[1] == pytest.approx(-1.0)


def test_step_metrics():
    recs = [{"reward": 1.0, "score": {"valid": True, "verdict_correct": True,
                                      "target_verdict": "clean", "false_alarm": False,
                                      "n_calls": 2}},
            {"reward": -2.0, "score": {"valid": True, "verdict_correct": False,
                                       "target_verdict": "clean", "false_alarm": True,
                                       "n_calls": 4}}]  # fmt: skip
    m = step_metrics(recs)
    assert m["false_alarm_rate"] == 0.5 and m["mean_calls"] == 3 and m["mean_reward"] == -0.5


def test_trained_positions():
    assert trained_positions([5, -100, 7, 8, -100]) == [1, 2]


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=256)  # fmt: skip
    return transformers.Qwen3ForCausalLM(cfg)


ROW = {"input_ids": [1, 5, 9, 3, 7, 7, 2, 4],
       "labels": [-100, -100, -100, 3, 7, 7, -100, -100]}  # fmt: skip


def test_token_logps_match_a_full_forward_pass(tiny):
    import torch

    from auditor.rl.grpo import token_logps

    lp = token_logps(tiny, ROW)
    ids = torch.tensor([ROW["input_ids"]])
    full = torch.log_softmax(tiny(input_ids=ids).logits[0, :-1].float(), -1)
    want = torch.stack([full[p, ROW["input_ids"][p + 1]] for p in trained_positions(ROW["labels"])])
    assert lp.shape == (3,)
    torch.testing.assert_close(lp, want, rtol=1e-4, atol=1e-5)


def test_chunked_logps_equal_the_direct_ones_and_their_gradients(tiny):
    """Long sampled answers take the output layer in chunks (memory); same values and
    gradients as one pass."""
    import copy

    import torch

    from auditor.rl.grpo import token_logps

    a, b = copy.deepcopy(tiny), copy.deepcopy(tiny)
    la, lb = token_logps(a, ROW), token_logps(b, ROW, chunk=2)
    torch.testing.assert_close(la, lb, rtol=1e-4, atol=1e-5)
    la.sum().backward()
    lb.sum().backward()
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        if pa.grad is not None:
            torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-3, atol=1e-5, msg=n)


@pytest.mark.parametrize("adv, direction", [(1.0, 1), (-1.0, -1)])
def test_a_step_moves_the_episode_probability_with_its_advantage(tiny, adv, direction):
    import copy

    import torch

    from auditor.rl.grpo import policy_loss, token_logps

    model = copy.deepcopy(tiny)
    before = float(token_logps(model, ROW).sum())
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    loss, stats = policy_loss(model, [ROW], [adv])
    loss.backward()
    opt.step()
    after = float(token_logps(model, ROW).sum())
    assert stats["tokens"] == 3
    assert (after - before) * direction > 0


def test_kl_term_is_zero_against_itself_and_positive_otherwise(tiny):
    import copy

    import torch

    from auditor.rl.grpo import policy_loss, token_logps

    with torch.no_grad():
        ref = token_logps(tiny, ROW)
    _, s = policy_loss(tiny, [ROW], [0.0], beta=1.0, ref_logps=[ref])
    assert s["kl_per_token"] == pytest.approx(0.0, abs=1e-6)
    other = copy.deepcopy(tiny)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(0.05 * torch.randn_like(p))
    _, s = policy_loss(other, [ROW], [0.0], beta=1.0, ref_logps=[ref])
    assert s["kl_per_token"] > 0
