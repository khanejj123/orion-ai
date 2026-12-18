import os
from typing import Any

import pytest
import torch

from orion.model import OrionConfig, OrionTransformer
from orion.reinforcement import HackingMonitor, group_advantages, policy_loss
from orion.reinforcement.local_grpo import GRPOConfig, LocalGRPOTrainer
from orion.reinforcement.tinker_backend import (
    BudgetExceeded,
    BudgetGuard,
    advantage_scale,
    ppo_loss_config,
    require_paid_opt_in,
    rl_datum_fields,
    to_tinker_datum,
)
from orion.rewards import RewardResult, code_reward, math_reward


# ----------------------------------------------------------------- advantages / loss
def test_group_advantages() -> None:
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    a = group_advantages(r, "grpo")
    torch.testing.assert_close(a[0].mean(), torch.tensor(0.0))
    torch.testing.assert_close(a[1], torch.zeros(4))  # zero-variance group -> no signal
    torch.testing.assert_close(group_advantages(r, "drgrpo")[0], torch.tensor([0.5, -0.5, -0.5, 0.5]))
    loo = group_advantages(torch.tensor([[1.0, 0.0, 0.0]]), "rloo")
    torch.testing.assert_close(loo[0, 0], torch.tensor(1.0 - 0.0))  # r_0 - mean(others)


def test_grpo_gradient_equals_pg_on_policy() -> None:
    logp = torch.randn(3, 5, requires_grad=True)
    adv, mask = torch.tensor([1.0, -0.5, 2.0]), torch.ones(3, 5)
    g = []
    for obj in ("grpo", "pg"):
        logp.grad = None
        policy_loss(logp, logp.detach(), adv, mask, obj).loss.backward()
        g.append(logp.grad.clone())  # type: ignore[union-attr]
    torch.testing.assert_close(g[0], g[1])


def test_clipping_blocks_gradient_beyond_trust_region() -> None:
    old = torch.zeros(1, 4)
    logp = torch.full((1, 4), 0.5, requires_grad=True)  # ratio e^0.5 = 1.65 > 1.28
    out = policy_loss(logp, old, torch.tensor([1.0]), torch.ones(1, 4), "grpo", 0.2, 0.28)
    out.loss.backward()
    assert out.clip_frac == 1.0 and torch.all(logp.grad == 0)  # type: ignore[arg-type]
    logp.grad = None
    out = policy_loss(logp, old, torch.tensor([-1.0]), torch.ones(1, 4), "grpo")
    out.loss.backward()  # negative advantage: unclipped branch is the min -> gradient flows
    assert torch.all(logp.grad != 0)  # type: ignore[arg-type]


def test_kl_k3_nonnegative_and_zero_at_reference() -> None:
    logp = torch.randn(2, 6)
    o = policy_loss(logp, logp, torch.zeros(2), torch.ones(2, 6), ref_logp=logp, kl_coef=0.1)
    assert o.kl_ref == 0.0
    o = policy_loss(logp, logp, torch.zeros(2), torch.ones(2, 6), ref_logp=logp + 0.3, kl_coef=0.1)
    assert o.kl_ref > 0


def test_loss_aggregation_modes() -> None:
    logp = torch.zeros(2, 4)
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.float)
    adv = torch.tensor([1.0, 1.0])
    # per-token loss = -1 everywhere (ratio 1, adv 1)
    assert policy_loss(logp, logp, adv, mask, loss_agg="token_mean").loss.item() == -1.0
    assert policy_loss(logp, logp, adv, mask, loss_agg="seq_mean_token_mean").loss.item() == -1.0
    assert (
        policy_loss(logp, logp, adv, mask, loss_agg="seq_mean_token_sum_norm").loss.item() == -(4 + 1) / 4 / 2
    )


# ----------------------------------------------------------------- rewards / hacking
def test_math_reward_anti_hacking() -> None:
    assert math_reward("2+2=4\n#### 4", "4").reward == 1.0
    assert math_reward("#### 0.5", "1/2").correct
    hacked = math_reward("#### 3\n#### 4", "4")
    assert hacked.reward == 0.0 and "multiple_answers" in hacked.flags
    assert math_reward("no answer", "4", truncated=True, truncation_penalty=0.5).reward == -0.5
    assert math_reward(r"so \boxed{4}", "4").correct


def test_code_reward() -> None:
    assert (
        code_reward("def f(x):\n    return 2*x\n", "def check(f):\n    assert f(2) == 4\n", "f").reward == 1.0
    )
    assert (
        code_reward("def f(x):\n    return x\n", "def check(f):\n    assert f(2) == 4\n", "f").reward == 0.0
    )


def test_hacking_monitor_flags() -> None:
    m = HackingMonitor(window=3)
    w: list[str] = []
    for step in range(4):
        L = [10 * (step + 1) + i for i in range(8)]
        w = m.update(
            [float(i >= 4) for i in range(8)],
            L,
            ["ok"] * 8,
            ["42"] * 8,
            list(range(8)),
            [False] * 8,
            [[]] * 8,
            0.0,
        )
    assert any(x.startswith("length_exploitation") for x in w)
    assert any(x.startswith("answer_collapse") for x in w)
    w = m.update(
        [0.0] * 8,
        [5] * 8,
        ["a b c d " * 20] * 8,
        [None] * 8,
        list(range(8)),
        [True] * 8,
        [["multiple_answers"]] * 8,
        0.9,
    )
    names = {x.split()[0] for x in w}
    assert {"degenerate_repetition", "truncation", "multiple_answers", "low_signal"} <= names


# ----------------------------------------------------------------- Tinker helpers (offline)
def test_rl_datum_alignment_and_kl() -> None:
    f = rl_datum_fields([1, 2, 3], [4, 5], [-0.1, -0.2], advantage=2.0, scale=0.5)
    assert f["input_tokens"] == [1, 2, 3, 4] and f["target_tokens"] == [2, 3, 4, 5]
    assert f["advantages"] == [0.0, 0.0, 1.0, 1.0] and f["logprobs"] == [0.0, 0.0, -0.1, -0.2]
    k = rl_datum_fields([1, 2], [4], [-0.1], 1.0, ref_logprobs=[-0.3], kl_coef=0.5)
    assert abs(k["advantages"][-1] - (1.0 - 0.5 * 0.2)) < 1e-12
    d = to_tinker_datum(f)  # builds the real SDK object, no network
    assert d.model_input.length == 4
    assert ppo_loss_config(0.2, 0.28) == {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}
    assert advantage_scale(10, "seq_mean_token_mean") == 0.1


def test_budget_guard_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    g = BudgetGuard(max_sampled_tokens=1000, max_trained_tokens=100, max_steps=1)
    g.next_step()
    g.charge_sampling(1, 100, 4, 100)  # 800 worst-case tokens
    with pytest.raises(BudgetExceeded):
        g.charge_sampling(1, 100, 1, 200)
    with pytest.raises(BudgetExceeded):
        g.next_step()
    monkeypatch.delenv("ORION_ALLOW_PAID_RUN", raising=False)
    with pytest.raises(PermissionError):
        require_paid_opt_in()
    assert "TINKER_API_KEY" not in str(g.log)


# ----------------------------------------------------------------- local GRPO end-to-end
class CharTok:
    chars = "0123456789+="
    BOS, EOS = 12, 13

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        return (
            ([self.BOS] if add_bos else [])
            + [self.chars.index(c) for c in text]
            + ([self.EOS] if add_eos else [])
        )

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids if i < 12)


def _reward(text: str, item: dict[str, Any], truncated: bool) -> RewardResult:
    ok = text[:1] == item["answer"]
    return RewardResult(float(ok), ok, True, text[:1] or None)


@pytest.mark.parametrize("objective", ["grpo", "pg"])
def test_local_grpo_improves_reward(objective: str, tmp_path: Any) -> None:
    torch.manual_seed(0)
    items = [{"prompt": f"{a}+{b}=", "answer": str(a + b)} for a in range(5) for b in range(5)]
    model = OrionTransformer(
        OrionConfig(vocab_size=14, max_seq_len=16, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2)
    )
    cfg = GRPOConfig(
        group_size=8,
        prompts_per_step=8,
        max_new_tokens=2,
        lr=3e-3,
        max_steps=40,
        objective=objective,
        ppo_epochs=2 if objective == "grpo" else 1,
        minibatch_size=64,
        eval_interval=0,
        kl_coef=0.01 if objective == "grpo" else 0.0,
        out_dir=str(tmp_path),
        seed=1,
    )
    tr = LocalGRPOTrainer(model, CharTok(), CharTok.EOS, items, _reward, cfg, eval_items=items)
    s = tr.fit()
    assert s["final_heldout_acc"] > s["initial_heldout_acc"] + 0.1
    assert s["stop_reason"] == "max_steps"


def test_local_grpo_token_budget_stops(tmp_path: Any) -> None:
    items = [{"prompt": "1+1=", "answer": "2"}]
    model = OrionTransformer(
        OrionConfig(vocab_size=14, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1)
    )
    cfg = GRPOConfig(
        group_size=4,
        prompts_per_step=1,
        max_new_tokens=3,
        max_steps=100,
        max_rollout_tokens=20,
        eval_interval=0,
        out_dir=str(tmp_path),
    )
    s = LocalGRPOTrainer(model, CharTok(), CharTok.EOS, items, _reward, cfg).fit()
    assert s["stop_reason"] == "rollout_token_budget" and s["steps"] < 100
    assert os.path.exists(tmp_path / "metrics.jsonl")
