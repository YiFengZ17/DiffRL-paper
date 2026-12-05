"""CPU unit tests. Tiny tensors only; no dataset, no environment, no training run."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dpad.agent import AgentConfig, BehaviorModel, DiffusionQL  # noqa: E402
from dpad.critic import QEnsemble  # noqa: E402
from dpad.diagnostics import (baseline_features, critic_grad, denoising_error, dpad_features,  # noqa: E402
                              dpad_profile_single, knn_distance)
from dpad.diffusion import DiffusionPolicy, vp_beta_schedule  # noqa: E402
from dpad.evaluation import (Episode, discounted_return_to_go, evaluate, overestimation_records,  # noqa: E402
                             pack_episodes, paired_contrast, step_noise, top_fraction_label, unpack_episodes)
from dpad.intervention import intervention_arms, level_shrink_hook, select_flagged_levels  # noqa: E402
from dpad.stats import (auroc, cv_predict, delta_auroc, group_kfold, holm, iqm,  # noqa: E402
                        level_importance, stratified_bootstrap_ci)

SD, AD, K = 4, 2, 5


def pol(seed=0):
    torch.manual_seed(seed)
    return DiffusionPolicy(SD, AD, 1.0, K, hidden=32)


# ---------------------------------------------------------------- diffusion
def test_schedule():
    b = vp_beta_schedule(K)
    assert b.shape == (K,) and torch.all((b > 0) & (b < 1))
    assert torch.all(b[1:] > b[:-1])  # noisier with larger index


def test_x0_inversion_with_true_eps():
    p = pol()
    x0 = torch.rand(8, AD) * 1.6 - 0.8
    eps = torch.randn(8, AD)
    for i in range(K):
        x = p.q_sample(x0, torch.full((8,), i), eps)
        assert torch.allclose(p.predict_x0(x, i, eps), x0, atol=1e-5)


def test_sampling_crn_and_determinism():
    p, s = pol(), torch.randn(6, SD)
    z = p.make_noise(6, torch.Generator().manual_seed(1))
    a1, a2 = p.sample(s, noise=z), p.sample(s, noise=z)
    assert torch.equal(a1, a2)
    a3 = p.sample(s, noise=p.make_noise(6, torch.Generator().manual_seed(2)))
    assert not torch.allclose(a1, a3)
    q = pol(0)  # identical weights => identical actions under common random numbers
    assert torch.equal(q.sample(s, noise=z), a1)
    assert a1.abs().max() <= 1.0


def test_sample_is_differentiable():
    p, s = pol(), torch.randn(3, SD)
    p.sample(s).sum().backward()
    assert any(prm.grad is not None and prm.grad.abs().sum() > 0 for prm in p.parameters())


def test_last_noise_unused():
    p, s = pol(), torch.randn(3, SD)
    z = p.make_noise(3, torch.Generator().manual_seed(0))
    z2 = z.clone(); z2[K] = 100.0
    assert torch.equal(p.sample(s, noise=z), p.sample(s, noise=z2))


# ------------------------------------------------------------- intervention
def test_hook_identity_and_full_replacement():
    p, b, s = pol(0), pol(1), torch.randn(5, SD)
    z = p.make_noise(5, torch.Generator().manual_seed(3))
    base = p.sample(s, noise=z)
    assert torch.allclose(p.sample(s, noise=z, drift_hook=level_shrink_hook(b, range(1, K + 1), 1.0)), base)
    # lam=0 at every level == running the behaviour model on the same noise
    full = p.sample(s, noise=z, drift_hook=level_shrink_hook(b, range(1, K + 1), 0.0))
    assert torch.allclose(full, b.sample(s, noise=z), atol=1e-6)
    # partial replacement differs from both
    part = p.sample(s, noise=z, drift_hook=level_shrink_hook(b, [2, 3], 0.0))
    assert not torch.allclose(part, base) and not torch.allclose(part, full)


def test_hook_rejects_bad_levels():
    with pytest.raises(ValueError):
        level_shrink_hook(pol(), [0], 0.5)


def test_arms_and_flag_selection():
    assert select_flagged_levels([0.1, 0.5, 0.5, 0.0, 0.2], 2) == [2, 3]
    arms = intervention_arms(K, [2, 3], (0.5, 0.0), seed=0)
    assert set(arms) == {"none", "targeted_l0.5", "random_l0.5", "all_l0.5", "targeted_l0.0", "random_l0.0", "all_l0.0"}
    assert len(arms["random_l0.5"][0]) == 2 and not set(arms["random_l0.5"][0]) & {2, 3}


# -------------------------------------------------------------- diagnostics
class GuidedPolicy(DiffusionPolicy):
    """Behaviour step + c * critic gradient at the (shared) Tweedie estimate => A_k == 1."""

    def __init__(self, base: DiffusionPolicy, critic, c=0.05):
        super().__init__(SD, AD, 1.0, K, hidden=32)
        self.load_state_dict(base.state_dict())
        self.critic, self.c = critic, c

    def p_mean(self, x, i, state):
        mean, x0, e = super().p_mean(x, i, state)
        return mean + self.c * critic_grad(self.critic, state, x0), x0, e


def test_profile_alignment_extremes():
    torch.manual_seed(0)
    b, critic, s = pol(1), QEnsemble(SD, AD, 2, 32), torch.randn(16, SD)
    z = b.make_noise(16, torch.Generator().manual_seed(0))
    same = dpad_profile_single(b, b, critic, s, z)
    assert torch.all(same["R"] == 0) and torch.all(same["A"] == 0)  # d_k = 0
    guided = dpad_profile_single(GuidedPolicy(b, critic), b, critic, s, z)
    assert torch.allclose(guided["A"], torch.ones_like(guided["A"]), atol=1e-4)
    assert torch.all(guided["R"] > 0)
    anti = dpad_profile_single(GuidedPolicy(b, critic, c=-0.05), b, critic, s, z)
    assert torch.allclose(anti["A"], -torch.ones_like(anti["A"]), atol=1e-4)


def test_features_shapes_and_baselines():
    p, b, critic = pol(0), pol(1), QEnsemble(SD, AD, 2, 32)
    s, M = torch.randn(10, SD), 3
    f = dpad_features(p, b, critic, s, torch.randn(M, K + 1, 10, AD))
    assert f["phi"].shape == (10, 3 * K) and torch.isfinite(f["phi"]).all()
    assert (f["A"].abs() <= 1 + 1e-6).all()
    a = torch.rand(10, AD) * 2 - 1
    data = torch.randn(50, SD + AD)
    bf = baseline_features(b, critic, s, a, torch.randn(M, 10, AD), data, torch.zeros(SD + AD), torch.ones(SD + AD))
    assert set(bf) == {"B1_denoise_err", "B1_denoise_err_1step", "B2_q_std", "B3_q_abs", "B3_q_signed", "B3_a_norm", "B4_knn", "B5_grad_norm"}
    assert all(v.shape == (10,) and torch.isfinite(v).all() for v in bf.values())
    assert (denoising_error(b, s, a, torch.randn(M, 10, AD)) >= 0).all()


def test_knn_matches_bruteforce():
    q, d = torch.randn(7, 3), torch.randn(40, 3)
    ref = torch.cdist(q, d).topk(5, largest=False).values.mean(1)
    assert torch.allclose(knn_distance(q, d, 5, chunk=3), ref, atol=1e-6)


# -------------------------------------------------------------------- agent
def _batch(n=32):
    return (torch.randn(n, SD), torch.rand(n, AD) * 2 - 1, torch.randn(n), torch.randn(n, SD), torch.ones(n))


@pytest.mark.parametrize("loss", ["dql", "dac_like"])
def test_agent_update_smoke(loss):
    cfg = AgentConfig(hidden=32, ema_start=2, ema_every=1, loss=loss, max_q_backup=(loss == "dql"))
    ag = DiffusionQL(SD, AD, 1.0, cfg, seed=0)
    before = [x.clone() for x in ag.critic_target.parameters()]
    for _ in range(3):
        info = ag.update(_batch())
    assert np.isfinite(info["critic_loss"]) and np.isfinite(info["actor_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, ag.critic_target.parameters()))
    s = torch.randn(4, SD)
    assert ag.act(s, ag.actor.make_noise(4)).shape == (4, AD)
    assert ag.act(s, ag.actor.make_noise(4 * 3), num_candidates=3).shape == (4, AD)
    ag2 = DiffusionQL(SD, AD, 1.0, cfg, seed=1)
    ag2.load_state_dict(ag.state_dict())
    z = ag.actor.make_noise(4, torch.Generator().manual_seed(0))
    assert torch.equal(ag.act(s, z), ag2.act(s, z))


def test_ema_freeze_vs_copy():
    for mode, expect_equal in (("freeze", False), ("copy", True)):
        ag = DiffusionQL(SD, AD, 1.0, AgentConfig(hidden=32, ema_start=100, ema_every=1, ema_warmup=mode), seed=0)
        ag.update(_batch())
        same = all(torch.equal(a, b) for a, b in zip(ag.actor.parameters(), ag.actor_ema.parameters()))
        assert same == expect_equal


def test_behavior_update():
    bm = BehaviorModel(SD, AD, 1.0, K, 32)
    assert np.isfinite(bm.update(_batch())["bc_loss"])


# --------------------------------------------------------------- evaluation
class ToyEnv:
    """1-D noisy integrator: reward = -|x|; terminates if |x| > 3; time limit 30."""

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.x, self.t = self.rng.normal(), 0
        return np.array([self.x, 0, 0, 0], np.float32), {}

    def step(self, a):
        self.x += float(a[0]) + 0.1 * self.rng.normal()
        self.t += 1
        term, trunc = abs(self.x) > 3, self.t >= 30
        return np.array([self.x, 0, 0, 0], np.float32), -abs(self.x), term, trunc, {}


def test_paired_protocol_reproducible():
    p = pol()
    act = lambda o, z: p.sample(torch.as_tensor(o)[None], noise=z).detach().numpy()[0]
    kw = dict(K=K, action_dim=AD, max_steps=30, q_fn=lambda o, a: 0.0)
    e1 = evaluate(ToyEnv, act, 11, 3, **kw)
    e2 = evaluate(ToyEnv, act, 11, 3, **kw)
    e3 = evaluate(ToyEnv, act, 12, 3, **kw)
    assert all(np.array_equal(a.actions, b.actions) and a.ret == b.ret for a, b in zip(e1, e2))
    assert any(a.ret != b.ret for a, b in zip(e1, e3))
    assert torch.equal(step_noise(1, 2, 3, K, 1, AD), step_noise(1, 2, 3, K, 1, AD))
    rt = unpack_episodes(pack_episodes(e1))
    assert all(np.array_equal(a.states, b.states) and a.terminated == b.terminated for a, b in zip(e1, rt))


def test_return_to_go_and_keep_mask():
    r = np.array([1.0, 2.0, 3.0])
    assert np.allclose(discounted_return_to_go(r, 0.5), [1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3, 3])
    T = 400
    ep = Episode(0, np.zeros((T, 1)), np.zeros((T, 1)), np.ones(T), terminated=False, truncated=True, q_hat=np.zeros(T))
    rec = overestimation_records(ep, 0.99, tail=300)
    assert rec["step"].max() == 100 and len(rec["e"]) == 101
    ep.terminated = True
    assert len(overestimation_records(ep, 0.99, 300)["e"]) == T
    rec2 = overestimation_records(ep, 0.99, 300, reward_scale=1.0, reward_shift=-1.0)
    assert np.allclose(rec2["G"], 0.0)


def test_top_fraction_label():
    v = np.arange(100.0)
    y, thr = top_fraction_label(v, 0.2)
    assert y.sum() == 20 and thr == pytest.approx(79.2)
    y2, _ = top_fraction_label(v + 1000, threshold=thr)
    assert y2.all()


def test_paired_contrast():
    rng = np.random.default_rng(0)
    common = rng.normal(size=500)
    xa, xb = common + 0.1 * rng.normal(size=500) + 0.3, common + 0.1 * rng.normal(size=500)
    r = paired_contrast(xa, xb)
    assert r["var_ratio"] < 0.05 and r["recommended"] == "paired" and abs(r["mean_diff"] - 0.3) < 0.05
    r2 = paired_contrast(common, -common + 0.01 * rng.normal(size=500))
    assert r2["var_ratio"] > 1.5 and r2["recommended"] == "independent"


# -------------------------------------------------------------------- stats
def test_auroc():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.normal(size=200)
    brute = np.mean([(s[i] > s[j]) + 0.5 * (s[i] == s[j]) for i in np.nonzero(y)[0] for j in np.nonzero(1 - y)[0]])
    assert auroc(y, s) == pytest.approx(brute)


def test_group_kfold_no_leakage():
    g = np.repeat(np.arange(12), 5)
    folds = group_kfold(g, 4)
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(60))
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te])


def _synthetic(n_groups=40, per=25, informative=True, seed=0):
    rng = np.random.default_rng(seed)
    n = n_groups * per
    groups = np.repeat(np.arange(n_groups), per)
    Xb = rng.normal(size=(n, 2))
    phi = rng.normal(size=(n, 3 * K))
    logit = 0.8 * Xb[:, 0] + (2.0 * phi[:, 1] if informative else 0.0)   # level-2 alignment column
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return Xb, phi, y, groups


def test_delta_auroc_detects_signal_and_null():
    Xb, phi, y, g = _synthetic(informative=True)
    pb, pf = cv_predict(Xb, y, g, l2_grid=(1.0,)), cv_predict(np.c_[Xb, phi], y, g, l2_grid=(1.0,))
    r = delta_auroc(y, pb, pf, g, n_boot=300)
    assert r["delta"] > 0.05 and r["ci_lo"] > 0
    Xb, phi, y, g = _synthetic(informative=False, seed=1)
    pb, pf = cv_predict(Xb, y, g, l2_grid=(1.0,)), cv_predict(np.c_[Xb, phi], y, g, l2_grid=(1.0,))
    r = delta_auroc(y, pb, pf, g, n_boot=300)
    assert r["ci_lo"] < 0.0 < r["ci_hi"] + 0.02


def test_level_importance_localises():
    Xb, phi, y, g = _synthetic(n_groups=30, per=20, informative=True)
    r = level_importance(Xb, phi, y, g, K, n_perm=10, l2_grid=(1.0,))
    assert int(np.argmax(r["importance"])) == 1          # level 2
    assert r["stat"] > r["null_q95"]


def test_misc_stats():
    assert iqm(np.arange(8.0)) == pytest.approx(np.mean([2, 3, 4, 5]))
    ci = stratified_bootstrap_ci(np.random.default_rng(0).normal(size=(5, 3)), n_boot=200)
    assert ci["ci_lo"] <= ci["point"] <= ci["ci_hi"]
    assert holm({"a": 0.001, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}
    assert holm({"a": 0.001, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}


# --------------------------------------------------------------- governance
def test_plan_guard_reports_draft():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import common
    plan_text = common.PLAN.read_text(encoding="utf-8")
    assert common.plan_is_locked() == ("**Status**: DRAFT" not in plan_text)


def test_ema_order_matches_official():
    # Official: EMA check uses the pre-increment counter, so step 0 % 5 == 0 is checked at the first update.
    ag = DiffusionQL(SD, AD, 1.0, AgentConfig(hidden=32, ema_start=0, ema_every=5, ema_decay=0.0), seed=0)
    ag.update(_batch())   # step 0: EMA <- actor (decay 0 => copy)
    assert all(torch.equal(a, b) for a, b in zip(ag.actor.parameters(), ag.actor_ema.parameters()))
    ag.update(_batch())   # step 1: no EMA update
    assert not all(torch.equal(a, b) for a, b in zip(ag.actor.parameters(), ag.actor_ema.parameters()))


def test_softmax_selection_paired_and_valid():
    ag = DiffusionQL(SD, AD, 1.0, AgentConfig(hidden=32), seed=0)
    s, N = torch.randn(3, SD), 50
    z = ag.actor.make_noise(3 * N, torch.Generator().manual_seed(0))
    a1 = ag.act(s, z, num_candidates=N, select="softmax", policy="online")
    a2 = ag.act(s, z, num_candidates=N, select="softmax", policy="online")
    assert torch.equal(a1, a2) and a1.shape == (3, AD)
    # selected action must be one of the candidates
    cand = ag.actor.sample(s.repeat_interleave(N, 0), noise=z).view(3, N, AD)
    assert all(any(torch.allclose(a1[b], cand[b, j]) for j in range(N)) for b in range(3))


def test_grad_at_variants():
    p, b, critic, s = pol(0), pol(1), QEnsemble(SD, AD, 2, 32), torch.randn(6, SD)
    z = p.make_noise(6, torch.Generator().manual_seed(0))
    outs = {g: dpad_profile_single(p, b, critic, s, z, grad_at=g)["A"] for g in ("x0", "xk", "x0_beta")}
    assert all(o.shape == (6, K) for o in outs.values())
    assert not torch.allclose(outs["x0"], outs["x0_beta"])
