"""Synthetic mechanism study (see PROTOCOL.md in this directory).

    python experiments/synthetic/bandit.py train --eta 1 --seed 0
    python experiments/synthetic/bandit.py train-bc --seed 0
    python experiments/synthetic/bandit.py analyze

Outputs go to ``results/synthetic/`` (tracked: small files, raw arrays included).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from dpad.agent import AgentConfig, BehaviorModel, DiffusionQL  # noqa: E402
from dpad.diagnostics import baseline_features, critic_grad, dpad_features  # noqa: E402
from dpad.evaluation import paired_contrast, top_fraction_label  # noqa: E402
from dpad.intervention import intervention_arms, level_shrink_hook, select_flagged_levels  # noqa: E402
from dpad.stats import cv_predict, delta_auroc, level_importance  # noqa: E402

import os  # noqa: E402

OUT = Path(os.environ.get("DPAD_SYN_OUT", ROOT / "results" / "synthetic"))
ETAS = [0.3, 1.0, 3.0, 10.0]
SEEDS = [0, 1, 2]
K, HIDDEN, BATCH, N_DATA = 5, 256, 256, 10_000
STEPS = int(os.environ.get("DPAD_SYN_STEPS", 15_000))   # override only for smoke tests
N_STATES, N_DRAWS, M_DIAG = 200, 5, 4


# ------------------------------------------------------------------ environment
def centers(s):
    s = np.asarray(s, float)
    return np.stack([-0.5 * np.ones_like(s), 0.6 * s], -1), np.stack([0.5 * np.ones_like(s), -0.6 * s], -1)


def true_reward(s, a):
    """Vectorised over leading dims; s (...,), a (..., 2)."""
    c1, c2 = centers(s)
    w = 2 * 0.15**2
    return (1.0 + 1.0 * np.exp(-((a - c1) ** 2).sum(-1) / w) + 0.7 * np.exp(-((a - c2) ** 2).sum(-1) / w)
            - 0.5 * (a**2).sum(-1))


def true_reward_t(s, a):
    c1 = torch.stack([-0.5 * torch.ones_like(s), 0.6 * s], -1)
    c2 = torch.stack([0.5 * torch.ones_like(s), -0.6 * s], -1)
    w = 2 * 0.15**2
    return (1.0 + torch.exp(-((a - c1) ** 2).sum(-1) / w) + 0.7 * torch.exp(-((a - c2) ** 2).sum(-1) / w)
            - 0.5 * (a**2).sum(-1))


def make_dataset(seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(-1, 1, N_DATA)
    c1, c2 = centers(s)
    comp = rng.choice(3, N_DATA, p=[0.45, 0.45, 0.10])
    a = np.where(comp[:, None] == 0, c1 + 0.12 * rng.normal(size=(N_DATA, 2)),
                 np.where(comp[:, None] == 1, c2 + 0.12 * rng.normal(size=(N_DATA, 2)), 0.5 * rng.normal(size=(N_DATA, 2))))
    a = np.clip(a, -1, 1)
    r = true_reward(s, a) + 0.3 * rng.normal(size=N_DATA)
    return s.astype(np.float32), a.astype(np.float32), r.astype(np.float32)


def batch_iter(data, gen):
    s, a, r = (torch.as_tensor(x) for x in data)
    n = len(s)
    zeros = torch.zeros(BATCH)
    while True:
        idx = torch.randint(0, n, (BATCH,), generator=gen)
        yield s[idx, None], a[idx], r[idx], s[idx, None], zeros   # not_done = 0 -> bandit


# ------------------------------------------------------------------ training
def train(kind: str, eta: float, seed: int):
    torch.set_num_threads(1)
    data = make_dataset(0)
    OUT.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(1000 + seed)
    it = batch_iter(data, gen)
    t0 = time.time()
    if kind == "agent":
        learner = DiffusionQL(1, 2, 1.0, AgentConfig(K=K, hidden=HIDDEN, eta=eta), seed=seed)
        name = f"agent_eta{eta:g}_s{seed}"
    else:
        learner = BehaviorModel(1, 2, 1.0, K, HIDDEN, seed=seed)
        name = f"bc_s{seed}"
    log = []
    for step in range(1, STEPS + 1):
        info = learner.update(next(it))
        if step % 1000 == 0:
            log.append(dict(step=step, t=round(time.time() - t0, 1), **{k: float(v) for k, v in info.items()}))
    torch.save(learner.state_dict(), OUT / f"{name}.pt")
    (OUT / f"{name}_log.json").write_text(json.dumps(log, indent=1))
    print(name, f"{time.time() - t0:.0f}s")


def load_agent(eta, seed):
    ag = DiffusionQL(1, 2, 1.0, AgentConfig(K=K, hidden=HIDDEN, eta=eta), seed=seed)
    ag.load_state_dict(torch.load(OUT / f"agent_eta{eta:g}_s{seed}.pt", weights_only=False))
    return ag


def load_bc(seed):
    bm = BehaviorModel(1, 2, 1.0, K, HIDDEN, seed=seed)
    bm.load_state_dict(torch.load(OUT / f"bc_s{seed}.pt", weights_only=False))
    bm.model.requires_grad_(False)
    return bm


# ------------------------------------------------------------------ measurement
def eval_noise():
    """Shared evaluation noise: (N_DRAWS, K+1, N_STATES, 2), fixed for all runs and arms."""
    return torch.randn(N_DRAWS, K + 1, N_STATES, 2, generator=torch.Generator().manual_seed(777))


def r_star(states):
    g = np.linspace(-1, 1, 201)
    A = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    return np.array([true_reward(np.full(len(A), s), A).max() for s in states])


@torch.no_grad()
def measure(eta, seed, data_sa, sa_mean, sa_std, hook_arms=None):
    ag, bm = load_agent(eta, seed), load_bc(seed)
    states = torch.linspace(-1, 1, N_STATES)[:, None]
    rs = torch.as_tensor(r_star(states[:, 0].numpy()), dtype=torch.float32)
    z_eval = eval_noise()
    zg = torch.Generator().manual_seed(4242 + seed)
    phi_all, base_all, rows = [], {}, []
    # diagnostics are a function of the state only (M fixed streams); compute once per state
    f = dpad_features(ag.actor_ema, bm.model, ag.critic, states, torch.randn(M_DIAG, K + 1, N_STATES, 2, generator=zg))
    # true-reward alignment (oracle, descriptive only)
    A_true = oracle_alignment(ag.actor_ema, bm.model, states, torch.randn(M_DIAG, K + 1, N_STATES, 2, generator=zg))
    eps_b = torch.randn(M_DIAG, N_STATES, 2, generator=zg)
    for d in range(N_DRAWS):
        a0 = ag.act(states, z_eval[d])
        qh = ag.critic(states, a0).mean(0)
        r = true_reward_t(states[:, 0], a0)
        bf = baseline_features(bm.model, ag.critic, states, a0, eps_b, data_sa, sa_mean, sa_std)
        for k, v in bf.items():
            base_all.setdefault(k, []).append(v.numpy())
        phi_all.append(f["phi"].numpy())
        rows.append(np.stack([np.arange(N_STATES), np.full(N_STATES, d), (qh - r).numpy(), (rs - r).numpy(),
                              r.numpy(), qh.numpy()], 1))
    out = dict(phi=np.concatenate(phi_all), **{k: np.concatenate(v) for k, v in base_all.items()})
    rows = np.concatenate(rows)
    out.update(state_id=rows[:, 0].astype(int), draw=rows[:, 1].astype(int), e=rows[:, 2], regret=rows[:, 3],
               r_true=rows[:, 4], q_hat=rows[:, 5], A_true=np.tile(A_true, (N_DRAWS, 1)),
               A=np.tile(f["A"].numpy(), (N_DRAWS, 1)), logR=np.tile(f["logR"].numpy(), (N_DRAWS, 1)))
    if hook_arms:
        out["arms"] = {}
        for name, (levels, lam) in hook_arms.items():
            hook = level_shrink_hook(bm.model, levels, lam) if levels else None
            e_l, r_l = [], []
            for d in range(N_DRAWS):
                a0 = ag.act(states, z_eval[d], drift_hook=hook)
                r = true_reward_t(states[:, 0], a0)
                e_l.append((ag.critic(states, a0).mean(0) - r).numpy())
                r_l.append(r.numpy())
            out["arms"][name] = dict(e=np.concatenate(e_l), r_true=np.concatenate(r_l))
    return out


@torch.no_grad()
def oracle_alignment(policy, behavior, states, noises):
    """cos(d_k, grad_a r_true at x0_hat_k): descriptive, uses the unknown true reward."""
    acc = torch.zeros(states.shape[0], K)
    for m in range(noises.shape[0]):
        x = noises[m, 0]
        for j, i in enumerate(reversed(range(K)), start=1):
            mu_p, x0, _ = policy.p_mean(x, i, states)
            mu_b, _, _ = behavior.p_mean(x, i, states)
            with torch.enable_grad():
                xa = x0.detach().requires_grad_(True)
                g = torch.autograd.grad(true_reward_t(states[:, 0], xa).sum(), xa)[0]
            acc[:, i] += torch.nn.functional.cosine_similarity(mu_p - mu_b, g, dim=-1, eps=1e-12)
            x = mu_p + (policy.post_std[i] * noises[m, j] if i > 0 else 0.0)
    return (acc / noises.shape[0]).numpy()


BASE_NAMES = ["B1_denoise_err", "B2_q_std", "B3_q_abs", "B3_q_signed", "B3_a_norm", "B4_knn", "B5_grad_norm"]


def analyze():
    torch.set_num_threads(4)
    s, a, _ = make_dataset(0)
    sa = torch.as_tensor(np.c_[s, a])
    sa_mean, sa_std = sa.mean(0), sa.std(0) + 1e-6
    data_sa = (sa - sa_mean) / sa_std
    res = dict(protocol="experiments/synthetic/PROTOCOL.md", K=K, etas=ETAS, seeds=SEEDS)

    # ---- calibration (seed 0): threshold + flagged levels
    cal = {eta: measure(eta, 0, data_sa, sa_mean, sa_std) for eta in ETAS}
    e_cal = np.concatenate([cal[eta]["e"] for eta in ETAS])
    _, thr = top_fraction_label(e_cal, 0.2)
    _, thr_reg = top_fraction_label(np.concatenate([cal[eta]["regret"] for eta in ETAS]), 0.2)
    Xb_c = np.concatenate([np.stack([cal[eta][n] for n in BASE_NAMES], 1) for eta in ETAS])
    phi_c = np.concatenate([cal[eta]["phi"] for eta in ETAS])
    y_c, _ = top_fraction_label(e_cal, threshold=thr)
    g_c = np.concatenate([cal[eta]["state_id"] + 1000 * j for j, eta in enumerate(ETAS)])
    h2 = level_importance(Xb_c, phi_c, y_c, g_c, K, n_perm=100, l2_grid=(1.0,))
    flagged = select_flagged_levels(h2["importance"], int(np.ceil(K / 3)))
    res.update(threshold_e=thr, threshold_regret=thr_reg, S3_H2_calibration=h2, flagged_levels=flagged)
    arms = intervention_arms(K, flagged, (0.5, 0.0), seed=7)
    res["arms"] = {k: dict(levels=v[0], lam=v[1]) for k, v in arms.items()}

    # ---- held-out seeds
    test = {(eta, sd): measure(eta, sd, data_sa, sa_mean, sa_std, arms) for sd in SEEDS[1:] for eta in ETAS}
    keys = list(test)
    cat = lambda k: np.concatenate([test[q][k] for q in keys])
    groups = np.concatenate([test[q]["state_id"] + 1000 * j for j, q in enumerate(keys)])
    Xb, phi = np.stack([cat(n) for n in BASE_NAMES], 1), cat("phi")

    # S1
    e_lo = np.concatenate([test[(ETAS[0], sd)]["e"] for sd in SEEDS[1:]])
    e_hi = np.concatenate([test[(ETAS[-1], sd)]["e"] for sd in SEEDS[1:]])
    res["S1_exploitation"] = _diff_ci(e_hi, e_lo)
    res["mean_by_arm"] = {f"eta{eta:g}_s{sd}": dict(e=float(test[(eta, sd)]["e"].mean()),
                                                    regret=float(test[(eta, sd)]["regret"].mean()),
                                                    r_true=float(test[(eta, sd)]["r_true"].mean()))
                          for (eta, sd) in keys}
    # S2 / S2b
    for lab, thr_, key in (("e", thr, "S2_H1_overestimation"), ("regret", thr_reg, "S2b_H1_regret")):
        y, _ = top_fraction_label(cat(lab), threshold=thr_)
        if y.min() == y.max():
            res[key] = dict(status="NO_LABEL_VARIANCE", positive_rate=float(y.mean()))
            continue
        pb = cv_predict(Xb, y, groups)
        pf = cv_predict(np.c_[Xb, phi], y, groups)
        res[key] = dict(positive_rate=float(y.mean()), **delta_auroc(y, pb, pf, groups, 2000))
        # within-eta (guards against eta-arm separability)
        res[key]["within_eta"] = {}
        for eta in ETAS:
            m = np.concatenate([np.full(len(test[q]["e"]), q[0] == eta) for q in keys])
            if y[m].min() == y[m].max():
                res[key]["within_eta"][f"{eta:g}"] = "NO_LABEL_VARIANCE"
                continue
            pbm, pfm = cv_predict(Xb[m], y[m], groups[m]), cv_predict(np.c_[Xb[m], phi[m]], y[m], groups[m])
            res[key]["within_eta"][f"{eta:g}"] = delta_auroc(y[m], pbm, pfm, groups[m], 1000)
    # S4
    res["S4_H3"] = {}
    for name in arms:
        if name == "none":
            continue
        de, dr = [], []
        for q in keys:
            de.append(test[q]["arms"][name]["e"] - test[q]["arms"]["none"]["e"])
            dr.append(test[q]["arms"][name]["r_true"] - test[q]["arms"]["none"]["r_true"])
        de, dr = np.concatenate(de), np.concatenate(dr)
        res["S4_H3"][name] = dict(delta_e=_ci_mean(de, groups), delta_r_true=_ci_mean(dr, groups),
                                  pairing_e=paired_contrast(cat_arm(test, keys, name, "e"), cat_arm(test, keys, "none", "e")))
    # descriptive: mean alignment profiles
    res["profiles"] = {f"eta{eta:g}": dict(A=np.mean([test[(eta, sd)]["A"] for sd in SEEDS[1:]], axis=(0, 1)).tolist(),
                                           logR=np.mean([test[(eta, sd)]["logR"] for sd in SEEDS[1:]], axis=(0, 1)).tolist(),
                                           A_true=np.mean([test[(eta, sd)]["A_true"] for sd in SEEDS[1:]], axis=(0, 1)).tolist())
                       for eta in ETAS}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "heldout_raw.npz", Xb=Xb, phi=phi, groups=groups, e=cat("e"), regret=cat("regret"),
                        r_true=cat("r_true"), q_hat=cat("q_hat"), base_names=np.array(BASE_NAMES),
                        run_keys=np.array([f"eta{q[0]:g}_s{q[1]}" for q in keys]))
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ("S1_exploitation", "flagged_levels")}, indent=1, default=float))
    for k in ("S2_H1_overestimation", "S2b_H1_regret"):
        print(k, {kk: res[k].get(kk) for kk in ("delta", "ci_lo", "ci_hi", "auroc_base", "auroc_full")})
    print("S3", {kk: h2[kk] for kk in ("importance", "stat", "null_q95", "percentile")})
    for n, v in res["S4_H3"].items():
        print("S4", n, v["delta_e"], v["delta_r_true"])


def cat_arm(test, keys, arm, k):
    return np.concatenate([test[q]["arms"][arm][k] for q in keys])


def _ci_mean(x, groups, n_boot=2000, seed=0):
    """Group-bootstrap 95% CI of the mean of paired differences x."""
    uniq, inv = np.unique(groups, return_inverse=True)
    gm = np.bincount(inv, weights=x) / np.bincount(inv)
    rng = np.random.default_rng(seed)
    boots = [gm[rng.integers(0, len(gm), len(gm))].mean() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(mean=float(x.mean()), ci_lo=float(lo), ci_hi=float(hi))


def _diff_ci(hi, lo, n_boot=2000, seed=0):
    """Paired (same state id, draw, seed) difference hi - lo; bootstrap over pairs grouped by state."""
    d = hi - lo
    n_state = N_STATES
    groups = np.tile(np.repeat(np.arange(n_state)[None], N_DRAWS, 0).ravel(), len(d) // (n_state * N_DRAWS))
    groups = groups + n_state * np.repeat(np.arange(len(d) // (n_state * N_DRAWS)), n_state * N_DRAWS)
    return _ci_mean(d, groups, n_boot, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "train-bc", "analyze"])
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        train("agent", a.eta, a.seed)
    elif a.cmd == "train-bc":
        train("bc", 0.0, a.seed)
    else:
        analyze()
