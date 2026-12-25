"""Tests for the brms-style mixed model library."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from numpyro.handlers import seed as seed_h, substitute, trace
from numpyro.infer.util import log_density

import mixedjax as mj
from mixedjax.formula import parse_formula, design

# ---------------------------------------------------------------------------
# formula parsing and design
# ---------------------------------------------------------------------------


def test_parse_basic():
    f = parse_formula("y ~ x + (1 + x | g) + (1 | h)")
    assert f.response == "y" and f.fixed.intercept and f.fixed.terms == [("x",)]
    assert [g.group for g in f.groups] == [("g",), ("h",)]
    assert f.groups[0].effects.terms == [("x",)] and f.groups[0].correlated


def test_parse_variants():
    f = parse_formula("y ~ 0 + a*b + (0 + x || g) + (1 | s/t)")
    assert not f.fixed.intercept
    assert f.fixed.terms == [("a",), ("b",), ("a", "b")]
    assert not f.groups[0].correlated and not f.groups[0].effects.intercept
    assert [g.group for g in f.groups[1:]] == [("s",), ("s", "t")]
    assert not parse_formula("y ~ x - 1 + (1|g)").fixed.intercept
    assert parse_formula("y ~ (1 | g)").fixed.intercept
    assert parse_formula("y ~ a:b + (1 | g1:g2)").groups[0].group == ("g1", "g2")
    with pytest.raises(ValueError):
        parse_formula("log(y) ~ x + (1|g)")


def test_design_categorical():
    df = pd.DataFrame({"x": [1.0, 2, 3, 4], "f": ["b", "a", "c", "a"]})
    X, names = design(df, parse_formula("y ~ x + f + x:f").fixed)
    assert names == ["Intercept", "x", "fb", "fc", "x:fb", "x:fc"]
    np.testing.assert_allclose(X[:, 2], [1, 0, 0, 0])
    np.testing.assert_allclose(X[:, 4], [1, 0, 0, 0])
    X0, n0 = design(df, parse_formula("y ~ 0 + f").fixed)       # full dummies
    assert n0 == ["fa", "fb", "fc"] and np.all(X0.sum(1) == 1)


# ---------------------------------------------------------------------------
# densities
# ---------------------------------------------------------------------------


def toy(n=150, seed=0):
    rng = np.random.default_rng(seed)
    subj = rng.integers(0, 9, n)
    item = rng.integers(0, 7, n)
    x = rng.choice([-0.5, 0.5], n)
    u = rng.normal(0, [0.4, 0.2], (9, 2))
    w = rng.normal(0, 0.3, 7)
    y = 1 + 0.5 * x + u[subj, 0] + u[subj, 1] * x + w[item] + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": np.exp(y), "ly": y, "x": x, "cond": np.where(x > 0, "B", "A"),
                         "subj": [f"s{i}" for i in subj], "item": item, "grp": subj % 3})


FORMULAS = ["ly ~ x + (1 + x | subj) + (1 | item)",
            "ly ~ cond + (1 + cond || subj) + (1 | item)",
            "ly ~ x + (1 | grp/subj)"]


def _random_params(m, seed):
    """A parameter set drawn from (proper versions of) the priors."""
    m.priors.update(b=mj.model.dist.Normal(0, 1))
    tr = trace(seed_h(m.model, seed)).get_trace()
    return {k: v["value"] for k, v in tr.items() if v["type"] == "sample" and not v["is_observed"]}


def _dense_logp(m, p):
    """log p(theta, z_sampled, y) with the marginalized classes integrated
    out by dense Gaussian algebra (O(N^3) reference)."""
    look = lambda n, d: p[n]
    b, sigma, S = m._params(look)
    r = {c.name: p[f"z_{c.name}"] @ S[c.name].T for c in m.sampled}
    mean = m._eta_fixed_sampled(b, r)
    cov = sigma**2 * jnp.eye(len(m.y))
    for c in m.marginalized:
        G = jax.nn.one_hot(c.groups, c.k)
        Sig = S[c.name] @ S[c.name].T
        for i in range(c.d):
            for j in range(c.d):
                cov = cov + Sig[i, j] * ((c.Z[:, i][:, None] * G) @ (c.Z[:, j][:, None] * G).T)
    ll = jax.scipy.stats.multivariate_normal.logpdf(jnp.asarray(m.y), mean, cov) + m.jacobian
    # prior part: the vanilla model's log density minus its likelihood
    m2 = mj.MixedModel(m.formula.text, m.data, m.family, m.priors, marginalize=False)
    vanilla = {**p, **{f"z_{c.name}": jnp.zeros((c.k, c.d)) for c in m.marginalized}}
    lp_v, tr = log_density(m2.model, (), {}, vanilla)
    prior = lp_v - jnp.sum(tr["y"]["fn"].log_prob(tr["y"]["value"]))
    prior -= sum(jnp.sum(jax.scipy.stats.norm.logpdf(vanilla[f"z_{c.name}"]))
                 for c in m.marginalized)
    return prior + ll


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("solver", ["sparse", "dense"])
def test_marginal_density_all(formula, solver):
    m = mj.MixedModel(formula, toy(), marginalize=True, solver=solver)
    assert m.marginal.solver == solver
    for s in range(2):
        p = _random_params(m, s)
        lp, _ = log_density(m.model, (), {}, p)
        np.testing.assert_allclose(lp, _dense_logp(m, p), rtol=1e-9)


def test_marginal_density_subset_and_lognormal():
    df = toy()
    m = mj.MixedModel("y ~ x + (1 + x | subj) + (1 | item)", df, family="lognormal",
                      marginalize=["item"])
    assert [c.name for c in m.marginalized] == ["item"]
    p = _random_params(m, 3)
    lp, _ = log_density(m.model, (), {}, p)
    np.testing.assert_allclose(lp, _dense_logp(m, p), rtol=1e-9)


def test_gradient_sparse_equals_dense():
    df = toy()
    ms = mj.MixedModel(FORMULAS[0], df, solver="sparse")
    md = mj.MixedModel(FORMULAS[0], df, solver="dense")
    p = _random_params(ms, 1)
    md.priors = ms.priors
    from numpyro.infer.util import initialize_model
    init = initialize_model(jax.random.PRNGKey(0), ms.model)
    gs = jax.grad(init.potential_fn)(init.param_info.z)
    init_d = initialize_model(jax.random.PRNGKey(0), md.model)
    gd = jax.grad(init_d.potential_fn)(init.param_info.z)
    for k in gs:
        np.testing.assert_allclose(gs[k], gd[k], rtol=1e-8, atol=1e-10)


def test_recovery_matches_conditional():
    """Recovered effects: mean and covariance of p(r | theta, y)."""
    df = toy()
    m = mj.MixedModel("ly ~ x + (1 + x | subj)", df, solver="sparse")
    p = _random_params(m, 0)
    look = lambda n, d: p[n]
    b, sigma, S = m._params(look)
    c = m.classes[0]
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)
    draws = jax.vmap(lambda k: m.recover(k, p)[f"r_{c.name}"].reshape(-1))(keys)
    # dense conditional
    B = np.zeros((len(m.y), c.k * c.d))
    for j in range(c.d):
        B[np.arange(len(m.y)), c.groups * c.d + j] = c.Z[:, j]
    Sv = np.kron(np.eye(c.k), np.asarray(S[c.name] @ S[c.name].T))
    F = np.linalg.inv(Sv) + B.T @ B / sigma**2
    mean = np.linalg.solve(F, B.T @ (m.y - m.X @ np.asarray(b)) / sigma**2)
    cov = np.linalg.inv(F)
    se = np.sqrt(np.diag(cov) / len(keys))
    assert np.all(np.abs(draws.mean(0) - mean) < 5 * se)
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=0.1 * np.abs(cov).max())


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------


def test_fit_end_to_end_agreement():
    df = toy(n=300, seed=1)
    kw = dict(chains=2, warmup=400, samples=400, seed=0)
    fm = mj.fit("ly ~ x + (1 + x | subj) + (1 | item)", df, marginalize=True, **kw)
    fv = mj.fit("ly ~ x + (1 + x | subj) + (1 | item)", df, marginalize=False, **kw)
    sm, sv = fm.summary(), fv.summary()
    assert list(sm.index) == list(sv.index)
    assert set(sm.index) >= {"b_Intercept", "b_x", "sd_subj__Intercept", "sd_subj__x",
                             "cor_subj__Intercept__x", "sd_item__Intercept", "sigma"}
    se = np.sqrt(sm["sd"] ** 2 / sm["ess"] + sv["sd"] ** 2 / sv["ess"])
    assert np.all(np.abs(sm["mean"] - sv["mean"]) < 5 * se + 1e-3)
    assert fm.draws["r_subj"].shape == (2, 400, 9, 2)
    re = fm.ranef("subj")
    assert re.shape == (9, 4) and list(re.index)[:2] == ["s0", "s1"]
    rv = fv.ranef("subj")
    assert np.abs(re.values[:, 0] - rv.values[:, 0]).max() < 0.15
    assert "marginalized: all" in repr(fm) and "marginalized: none" in repr(fv)
    assert fm.ess_per_second() > 0


def test_errors():
    df = toy()
    with pytest.raises(KeyError):
        mj.MixedModel("ly ~ nope + (1 | subj)", df)
    with pytest.raises(ValueError):
        mj.MixedModel("ly ~ x + (1 | subj)", df, marginalize=["item"])
    with pytest.raises(ValueError):
        mj.MixedModel("ly ~ x", df)
    with pytest.raises(ValueError):
        mj.MixedModel("ly ~ x + (1 | subj)", df, family="lognormal")   # ly has negatives


def test_fixed_sd_prior():
    """{"sd": 1.0} fixes every sd (ETH model of Lai et al. 2024)."""
    m = mj.MixedModel("ly ~ x + (1 | subj) + (1 | item)", toy(), priors={"sd": 1.0})
    p = _random_params(m, 0)
    assert not any(k.startswith("sd_") for k in p)
    lp, _ = log_density(m.model, (), {}, p)
    np.testing.assert_allclose(lp, _dense_logp(m, p), rtol=1e-9)


# ---------------------------------------------------------------------------
# PSIS-LOO
# ---------------------------------------------------------------------------


def test_psis_loo_matches_exact_normal_mean():
    """y_i ~ N(mu, 1), flat prior: mu | y ~ N(ybar, 1/n), and the exact LOO
    predictive is y_i | y_-i ~ N(ybar_-i, 1 + 1/(n-1))."""
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    n, S = 40, 8000
    y = rng.normal(0.3, 1, n)
    y[0] = 3.5                                                # an outlier
    mu = rng.normal(y.mean(), 1 / np.sqrt(n), S)
    ll = norm.logpdf(y[None], mu[:, None], 1)
    res = mj.loo_from_loglik(ll[None], r_eff=np.ones(n))
    ybar_i = (y.sum() - y) / (n - 1)
    exact = norm.logpdf(y, ybar_i, np.sqrt(1 + 1 / (n - 1)))
    np.testing.assert_allclose(res.pointwise["elpd_loo"], exact, atol=0.02)
    assert abs(res.elpd_loo - exact.sum()) < 0.1
    assert np.all(res.pointwise["pareto_k"] < 0.5)
    assert 0.5 < res.p_loo < 1.5                               # ~1 parameter


@pytest.mark.parametrize("k_true", [0.3, 0.7])
def test_psis_khat_recovers_pareto_shape(k_true):
    rng = np.random.default_rng(1)
    u = rng.random(20000)
    r = ((1 - u) ** (-k_true) - 1) / k_true                    # GPD(k, 1) ratios
    _, khat = mj.psis(np.log(r))
    assert abs(khat - k_true) < 0.1


def test_psis_constant_ratios():
    lw, k = mj.psis(np.zeros(1000))
    np.testing.assert_allclose(np.exp(lw), 1e-3)


# ---------------------------------------------------------------------------
# predictions and loo on fitted models
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fits():
    df = toy(n=200, seed=2)
    kw = dict(chains=2, warmup=300, samples=300, seed=0)
    f = "ly ~ cond + (1 + x | subj) + (1 | item)"
    return dict(df=df, marg=mj.fit(f, df, marginalize=True, **kw),
                van=mj.fit(f, df, marginalize=False, **kw),
                logn=mj.fit("y ~ x + (1 | subj)", df, family="lognormal", **kw))


def _manual_eta(fit, df, rows, use_re=True):
    m = fit.model
    flat = lambda k: fit.draws[k].reshape((-1,) + fit.draws[k].shape[2:])
    b = np.stack([flat(f"b_{n}") for n in m.xnames], 1)
    eta = b @ m.X[rows].T
    if use_re:
        for c in m.classes:
            r = flat(f"r_{c.name}")
            eta = eta + np.einsum("snd,nd->sn", r[:, c.groups[rows]], c.Z[rows])
    return eta


def test_linpred_in_sample_and_newdata(fits):
    f, df = fits["marg"], fits["df"]
    rows = np.arange(len(df))
    eta = f.posterior_linpred()
    np.testing.assert_allclose(eta, _manual_eta(f, df, rows), rtol=1e-10)
    np.testing.assert_allclose(f.posterior_linpred(newdata=df.iloc[10:20]), eta[:, 10:20],
                               rtol=1e-10)
    np.testing.assert_allclose(f.posterior_linpred(re_formula=False),
                               _manual_eta(f, df, rows, use_re=False), rtol=1e-10)
    # one class only
    only = f.posterior_linpred(re_formula=["item"]) - f.posterior_linpred(re_formula=False)
    r = f.draws["r_item"].reshape(-1, 7, 1)
    np.testing.assert_allclose(only, r[:, f.model.classes[1].groups, 0], rtol=1e-10)
    assert f.posterior_linpred(ndraws=50).shape == (50, len(df))


def test_new_levels(fits):
    f, df = fits["marg"], fits["df"]
    new = df.iloc[:6].copy()
    new["subj"] = ["new1", "new1", "new2", "new2", "new2", "new3"]
    new["x"] = [0.5, 0.5, -0.5, -0.5, 0.5, -0.5]
    with pytest.raises(ValueError, match="allow_new_levels"):
        f.posterior_linpred(newdata=new)
    eta = f.posterior_linpred(newdata=new, allow_new_levels=True, seed=3)
    pop = f.posterior_linpred(newdata=new, re_formula=["item"])
    dev = eta - pop                                          # new-level subject effects
    # same new level and same x -> the same effect draw; different levels -> independent
    np.testing.assert_allclose(dev[:, 0], dev[:, 1], atol=1e-12)
    np.testing.assert_allclose(dev[:, 2], dev[:, 3], atol=1e-12)
    assert abs(np.corrcoef(dev[:, 3], dev[:, 5])[0, 1]) < 0.15
    # population sd of the intercept effect matches sd_subj__Intercept
    x0 = new.copy(); x0["x"] = 0.0
    d0 = (f.posterior_linpred(newdata=x0, allow_new_levels=True, seed=4)
          - f.posterior_linpred(newdata=x0, re_formula=["item"]))[:, 0]
    sd = f.draws["sd_subj__Intercept"].reshape(-1)
    assert abs(d0.std() - np.sqrt(np.mean(sd**2))) < 0.15 * np.sqrt(np.mean(sd**2))
    bad = df.iloc[:2].copy(); bad["cond"] = "C"
    with pytest.raises(ValueError, match="not in the training data"):
        f.posterior_linpred(newdata=bad)


def test_epred_predict_and_summaries(fits):
    f, logn = fits["marg"], fits["logn"]
    np.testing.assert_allclose(f.posterior_epred(), f.posterior_linpred())
    sig = logn.draws["sigma"].reshape(-1)
    np.testing.assert_allclose(logn.posterior_epred(),
                               np.exp(logn.posterior_linpred() + sig[:, None] ** 2 / 2))
    yrep = f.posterior_predict(seed=1)
    var_expect = f.posterior_epred().var(0) + np.mean(f.draws["sigma"] ** 2)
    np.testing.assert_allclose(yrep.var(0).mean(), var_expect.mean(), rtol=0.1)
    assert np.all(logn.posterior_predict() > 0)
    s = f.predict()
    assert list(s.columns) == ["Estimate", "Est.Error", "Q2.5", "Q97.5"]
    assert np.mean((fits["df"]["ly"] >= s["Q2.5"]) & (fits["df"]["ly"] <= s["Q97.5"])) > 0.85
    np.testing.assert_allclose(f.fitted()["Estimate"], f.posterior_epred().mean(0))


def test_log_lik_and_loo(fits):
    from scipy.stats import lognorm
    logn = fits["logn"]
    eta = logn.posterior_linpred().reshape(logn.draws["sigma"].shape + (-1,))
    ref = lognorm.logpdf(logn.model.y_obs, s=logn.draws["sigma"][..., None], scale=np.exp(eta))
    np.testing.assert_allclose(logn.log_lik(), ref, rtol=1e-10)
    lm, lv = fits["marg"].loo(), fits["van"].loo()
    assert np.isfinite(lm.elpd_loo) and lm.p_loo > 0
    assert len(lm.pointwise) == len(fits["df"])
    # same model, two samplers: elpd agrees within Monte Carlo noise
    assert abs(lm.elpd_loo - lv.elpd_loo) < 3
    cmp = mj.loo_compare(fits["marg"], fits["van"], names=["marginal", "vanilla"])
    assert set(cmp.index) == {"marginal", "vanilla"} and cmp["elpd_diff"].iloc[0] == 0
    assert "elpd_loo" in repr(lm)


def test_marginal_loo_loglik_matches_dense_conditioning(fits):
    """log p(y_i | y_{-i}, theta) against dense Gaussian conditioning, for
    the first few posterior draws."""
    from scipy.stats import norm
    from mixedjax.loo import marginal_loo_loglik
    from mixedjax.predict import _cov_draws, _flat
    f = fits["marg"]
    m = f.model
    ll = marginal_loo_loglik(f).reshape(-1, len(m.y))
    b = np.stack([_flat(f.draws[f"b_{n}"]) for n in m.xnames], 1)
    sig = _flat(f.draws["sigma"])
    for s in range(3):
        cov = sig[s] ** 2 * np.eye(len(m.y))
        for c in m.classes:
            Sg = _cov_draws(f, c, np.array([s]))[0]
            G = np.eye(c.k)[c.groups]
            for i in range(c.d):
                for j in range(c.d):
                    cov += Sg[i, j] * (c.Z[:, [i]] * G) @ (c.Z[:, [j]] * G).T
        r = m.y - m.X @ b[s]
        for i in [0, 7, 50]:
            o = np.delete(np.arange(len(m.y)), i)
            w = np.linalg.solve(cov[np.ix_(o, o)], cov[o, i])
            mu = w @ r[o]
            var = cov[i, i] - cov[i, o] @ w
            np.testing.assert_allclose(ll[s, i], norm.logpdf(r[i], mu, np.sqrt(var)), rtol=1e-8)


def test_marginal_loo_agrees_with_conditional(fits):
    for key in ("marg", "van", "logn"):
        lc, li = fits[key].loo("conditional"), fits[key].loo("marginal")
        assert li.kind == "marginal"
        # same estimand: agree to well within Monte Carlo error (observed: <= 0.35)
        assert abs(lc.elpd_loo - li.elpd_loo) < 1.0
        # reweighting theta only: smaller worst-case Pareto k (observed 0.35 vs 0.65)
        assert li.pointwise["pareto_k"].max() < lc.pointwise["pareto_k"].max()
    cmp = mj.loo_compare(fits["marg"], fits["van"], kind="marginal")
    assert abs(cmp["elpd_diff"].iloc[1]) < 1
