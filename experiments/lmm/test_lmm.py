"""Correctness checks for the marginalized LMM against dense O(N^3) formulas."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import lmm  # noqa: E402

jax.config.update("jax_enable_x64", True)

SMALL = {
    "crossed3": lambda: lmm.make_crossed3(n_students=60, n_profs=25, n_depts=5, per_student=6),
    "cognitive": lambda: lmm.make_cognitive(n_subj=8, n_items=10, n_obs=300),
    "grouse": lambda: lmm.make_grouse(n_loc=12, n_brood=25, n_obs=90),
}


def random_globals(data, seed):
    rng = np.random.default_rng(seed)
    per_class = []
    for c in data.classes:
        tau = jnp.asarray(rng.uniform(0.2, 1.5, c.d))
        if c.d > 1:
            # lower-triangular, positive diagonal, unit-norm rows = Cholesky
            # factor of a random correlation matrix
            Q = np.tril(rng.normal(size=(c.d, c.d)))
            Q[np.diag_indices(c.d)] = np.abs(np.diag(Q)) + 0.5
            L = jnp.asarray(Q / np.linalg.norm(Q, axis=1, keepdims=True))
        else:
            L = jnp.ones((1, 1))
        mu = rng.normal() if c.has_mean else 0.0
        per_class.append((tau[:, None] * L, mu))
    beta = jnp.asarray(rng.normal(size=data.X.shape[1]))
    return beta, float(rng.uniform(0.3, 1.5)), per_class


@pytest.mark.parametrize("name", list(SMALL))
def test_log_marginal_matches_dense(name):
    data = SMALL[name]()
    m = lmm.Marginalizer(data)
    for seed in range(3):
        beta, sigma, pc = random_globals(data, seed)
        np.testing.assert_allclose(m.log_marginal(beta, sigma, pc),
                                   lmm.dense_log_marginal(data, beta, sigma, pc), rtol=1e-10)


@pytest.mark.parametrize("name", list(SMALL))
def test_gradient_matches_dense(name):
    data = SMALL[name]()
    m = lmm.Marginalizer(data)
    beta, sigma, pc = random_globals(data, 7)
    f = lambda b, s, p: m.log_marginal(b, s, p)
    fd = lambda b, s, p: lmm.dense_log_marginal(data, b, s, p)
    g = jax.grad(f, argnums=(0, 1, 2))(beta, sigma, pc)
    gd = jax.grad(fd, argnums=(0, 1, 2))(beta, sigma, pc)
    for a, b in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(gd)):
        if np.ndim(a) == 2:      # scale_tril S is lower-triangular by construction:
            a, b = np.tril(a), np.tril(b)   # its upper entries are not parameters
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("name", list(SMALL))
def test_recovery_distribution(name):
    """v | Theta, y: mean and covariance against dense Gaussian conditioning."""
    data = SMALL[name]()
    m = lmm.Marginalizer(data)
    beta, sigma, pc = random_globals(data, 3)
    # dense: v ~ N(mu_v, Sv), y | v ~ N(X beta + B v, sigma^2 I)
    B = np.zeros((data.N, m.D))
    B[m.B_rows, m.B_cols] = m.B_vals
    Sv = np.zeros((m.D, m.D))
    mu_v = np.zeros(m.D)
    for c, o, (S, mu) in zip(data.classes, m.offsets, pc):
        S = np.asarray(S)
        for g in range(c.k):
            sl = slice(o + g * c.d, o + (g + 1) * c.d)
            Sv[sl, sl] = S @ S.T
            mu_v[o + g * c.d] = mu
    C = sigma**2 * np.eye(data.N) + B @ Sv @ B.T
    resid = data.y - data.X @ np.asarray(beta) - B @ mu_v
    mean_d = mu_v + Sv @ B.T @ np.linalg.solve(C, resid)
    cov_d = Sv - Sv @ B.T @ np.linalg.solve(C, B @ Sv)

    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    draws = [m.recover(k, beta, sigma, pc) for k in keys]
    # mean: draw minus the noise term is deterministic, so test the mean via
    # E[v] with the noise switched off (z = 0) and the covariance exactly
    F, _ = m.factor(sigma, pc)
    r = m._residual(beta, pc)
    mean = mu_v + np.asarray(lmm.sc.solve(m.sym, F, m._Bt(r) / sigma**2))
    np.testing.assert_allclose(mean, mean_d, atol=1e-9)
    Lt_inv = np.asarray(lmm.sc.solve_Lt(m.sym, F, jnp.eye(m.D))[m.sym.iperm])
    np.testing.assert_allclose(Lt_inv @ Lt_inv.T, cov_d, atol=1e-9)
    # draws have the right layout
    for d in draws:
        for c in data.classes:
            assert d[f"u_{c.name}"].shape == (c.k, c.d)


# --- real datasets (paper's priors) ------------------------------------------

REAL_SMALL = ["dutch", "grouse_real", "gg05", "pupil"]


def _vanilla_vs_marginal_logdensity(data, seed):
    """log p(Theta, y) of the marginal model == log of the vanilla joint
    integrated over u (dense), at a random Theta drawn from the prior."""
    from numpyro.handlers import seed as seed_h, trace
    from numpyro.infer.util import log_density
    m = lmm.Marginalizer(data)
    tr = trace(seed_h(m.model, seed)).get_trace()
    params = {k: v["value"] for k, v in tr.items() if v["type"] == "sample" and not v["is_observed"]}
    lp, _ = log_density(m.model, (), {}, params)
    # prior part of the same Theta plus the dense marginal likelihood
    lp_prior, _ = log_density(lambda: lmm.sample_globals(data), (), {}, params)
    beta, sigma, pc = lmm.globals_from_samples(
        data, {k: jnp.asarray(v)[None] for k, v in params.items()}, 0)
    return lp, lp_prior + lmm.dense_log_marginal(data, beta, sigma, pc)


@pytest.mark.skipif(not (Path(__file__).parent / "data" / "rdata").exists(), reason="no data")
@pytest.mark.parametrize("name", REAL_SMALL)
def test_real_data_marginal_model(name):
    import real_data
    data = real_data.load(name)
    for seed in range(2):
        lp, ref = _vanilla_vs_marginal_logdensity(data, seed)
        np.testing.assert_allclose(lp, ref, rtol=1e-9)


def test_fixed_tau_marginal_model():
    """ETH-style classes with a known unit scale (no tau sampled)."""
    data = lmm.make_crossed3(n_students=40, n_profs=15, n_depts=4, per_student=5)
    for c in data.classes:
        c.fixed_tau = 1.0
    lp, ref = _vanilla_vs_marginal_logdensity(data, 0)
    np.testing.assert_allclose(lp, ref, rtol=1e-9)
