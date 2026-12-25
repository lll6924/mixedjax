"""Running NUTS and summarising the posterior."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS


def run_nuts(model, chains, warmup, samples, seed, target_accept, max_tree_depth,
             chain_method, progress_bar, **nuts_kwargs):
    kernel = NUTS(model.model, target_accept_prob=target_accept,
                  max_tree_depth=max_tree_depth, **nuts_kwargs)
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=chains,
                chain_method=chain_method, progress_bar=progress_bar)
    k_warm, k_run, k_rec = jax.random.split(jax.random.PRNGKey(seed), 3)
    extra = ("num_steps", "diverging")
    t0 = time.perf_counter()
    mcmc.warmup(k_warm, extra_fields=extra, collect_warmup=False)
    jax.block_until_ready(mcmc.post_warmup_state)   # dispatch is async
    t_warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    mcmc.run(k_run, extra_fields=extra)
    raw = mcmc.get_samples(group_by_chain=True)
    jax.block_until_ready(raw)
    t_sample = time.perf_counter() - t0
    ex = mcmc.get_extra_fields(group_by_chain=True)

    t_rec = 0.0
    if model.marginal is not None:
        t0 = time.perf_counter()
        raw = {**raw, **_recover_all(model, raw, k_rec)}
        jax.block_until_ready(raw)
        t_rec = time.perf_counter() - t0
    timing = dict(warmup=t_warm, sample=t_sample, recover=t_rec)
    diag = dict(divergences=int(np.sum(ex["diverging"])),
                mean_tree_steps=float(np.mean(ex["num_steps"])),
                max_tree_depth_hits=int(np.sum(ex["num_steps"] >= 2**max_tree_depth - 1)))
    return Fit(model, _brms_draws(model, raw), timing, diag, mcmc)


def _recover_all(model, raw, key):
    C, S = raw["sigma"].shape[:2]
    flat = {k: v.reshape((C * S,) + v.shape[2:]) for k, v in raw.items()}
    one = jax.jit(lambda s, k: model.recover(k, s))
    keys = jax.random.split(key, C * S)
    out = jax.lax.map(lambda a: one(*a), (flat, keys), batch_size=min(256, C * S))
    return {k: v.reshape((C, S) + v.shape[1:]) for k, v in out.items()}


def _brms_draws(model, raw):
    d = {}
    for n in model.xnames:
        d[f"b_{n}"] = raw[f"b_{n}"]
    for c in model.classes:
        for t in c.terms:
            if f"sd_{c.name}__{t}" in raw:                  # absent when fixed
                d[f"sd_{c.name}__{t}"] = raw[f"sd_{c.name}__{t}"]
        if c.d > 1:
            L = raw[f"L_{c.name}"]
            Om = jnp.einsum("...ik,...jk->...ij", L, L)
            for i in range(c.d):
                for j in range(i + 1, c.d):
                    d[f"cor_{c.name}__{c.terms[i]}__{c.terms[j]}"] = Om[..., i, j]
    d["sigma"] = raw["sigma"]
    for c in model.classes:
        d[f"r_{c.name}"] = raw[f"r_{c.name}"]
    return {k: np.asarray(v) for k, v in d.items()}


def _stats(x, prob):
    """x: (chains, draws). mean, sd, interval, ESS, R-hat."""
    lo, hi = (1 - prob) / 2, 1 - (1 - prob) / 2
    flat = x.reshape(-1)
    return dict(mean=float(flat.mean()), sd=float(flat.std()),
                lower=float(np.quantile(flat, lo)), upper=float(np.quantile(flat, hi)),
                ess=float(effective_sample_size(x[..., None])[0]),
                rhat=float(split_gelman_rubin(x[..., None])[0]) if x.shape[0] > 1 else np.nan)


class Fit:
    """Posterior draws (brms names, arrays shaped (chains, draws, ...)),
    timings in seconds, and sampler diagnostics."""

    def __init__(self, model, draws, timing, diagnostics, mcmc):
        self.model = model
        self.draws = draws
        self.timing = timing
        self.diagnostics = diagnostics
        self.mcmc = mcmc

    # -- tables ------------------------------------------------------------
    def summary(self, prob=0.95, ranef=False):
        import pandas as pd
        rows = {}
        for k, v in self.draws.items():
            if k.startswith("r_"):
                if not ranef:
                    continue
                c = next(c for c in self.model.classes if f"r_{c.name}" == k)
                for gi, lv in enumerate(c.levels):
                    for ti, t in enumerate(c.terms):
                        rows[f"{k}[{lv},{t}]"] = _stats(v[:, :, gi, ti], prob)
            else:
                rows[k] = _stats(v, prob)
        df = pd.DataFrame.from_dict(rows, orient="index")
        pct = f"{100 * (1 - prob) / 2:g}%", f"{100 * (1 - (1 - prob) / 2):g}%"
        return df.rename(columns={"lower": pct[0], "upper": pct[1]})

    def fixef(self, prob=0.95):
        s = self.summary(prob)
        s = s[s.index.str.startswith("b_")]
        s.index = s.index.str[2:]
        return s

    def ranef(self, group: str):
        """Posterior mean and sd of each level's varying effects."""
        import pandas as pd
        c = next((c for c in self.model.classes if c.name == group), None)
        if c is None:
            raise KeyError(f"{group!r}; have {[c.name for c in self.model.classes]}")
        v = self.draws[f"r_{group}"].reshape((-1, c.k, c.d))
        cols = pd.MultiIndex.from_product([c.terms, ["mean", "sd"]])
        data = np.stack([v.mean(0), v.std(0)], -1).reshape(c.k, -1)
        return pd.DataFrame(data, index=c.levels, columns=cols)

    # -- predictions (see mixedjax.predict for the options) -----------------
    def posterior_linpred(self, newdata=None, re_formula=None, allow_new_levels=False,
                          ndraws=None, seed=0):
        """Linear predictor draws, (draws, n)."""
        from .predict import posterior_linpred
        return posterior_linpred(self, newdata, re_formula, allow_new_levels, ndraws, seed)

    def posterior_epred(self, newdata=None, re_formula=None, allow_new_levels=False,
                        ndraws=None, seed=0):
        """Draws of E[y], (draws, n); exp(eta + sigma^2/2) for lognormal."""
        from .predict import posterior_epred
        return posterior_epred(self, newdata, re_formula, allow_new_levels, ndraws, seed)

    def posterior_predict(self, newdata=None, re_formula=None, allow_new_levels=False,
                          ndraws=None, seed=0):
        """Posterior predictive draws of y, (draws, n)."""
        from .predict import posterior_predict
        return posterior_predict(self, newdata, re_formula, allow_new_levels, ndraws, seed)

    def fitted(self, newdata=None, re_formula=None, allow_new_levels=False, ndraws=None,
               seed=0, probs=(0.025, 0.975)):
        """Summary of posterior_epred: Estimate, Est.Error, quantiles per row."""
        from .predict import summarize_draws
        return summarize_draws(self.posterior_epred(newdata, re_formula, allow_new_levels,
                                                    ndraws, seed), probs)

    def predict(self, newdata=None, re_formula=None, allow_new_levels=False, ndraws=None,
                seed=0, probs=(0.025, 0.975)):
        """Summary of posterior_predict: Estimate, Est.Error, quantiles per row."""
        from .predict import summarize_draws
        return summarize_draws(self.posterior_predict(newdata, re_formula, allow_new_levels,
                                                      ndraws, seed), probs)

    # -- model comparison ------------------------------------------------------
    def log_lik(self, kind="conditional"):
        """Pointwise log-likelihood, (chains, draws, n).

        kind="conditional": log p(y_i | b, r, sigma), given the varying effects
        (what brms uses). kind="marginal": log p(y_i | y_{-i}, theta) with
        every varying effect integrated out exactly (see
        mixedjax.loo.marginal_loo_loglik); meant for loo, not WAIC-style sums."""
        if kind == "marginal":
            from .loo import marginal_loo_loglik
            return marginal_loo_loglik(self)
        if kind != "conditional":
            raise ValueError(f"kind must be 'conditional' or 'marginal', not {kind!r}")
        from .predict import posterior_linpred
        m = self.model
        C, S = self.draws["sigma"].shape
        eta = posterior_linpred(self).reshape(C, S, -1)
        sigma = self.draws["sigma"][..., None]
        z = (m.y - eta) / sigma
        ll = -0.5 * z**2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
        if m.family == "lognormal":
            ll = ll - m.y                                   # Jacobian: -log y_obs
        return ll

    def loo(self, kind="conditional", name=None):
        """PSIS-LOO cross-validation (cached per kind). See mixedjax.loo.

        Both kinds estimate the same elpd, sum_i log p(y_i | y_{-i}).
        "marginal" importance-samples only theta, with the varying effects
        integrated out exactly, which usually gives much smaller Pareto k."""
        cache = self.__dict__.setdefault("_loo", {})
        if kind not in cache:
            from .loo import loo_from_loglik
            ll = self.log_lik(kind)
            if kind == "marginal":
                # p(theta | y_{-i}) / p(theta | y)  propto  1 / p(y_i | y_{-i}, theta)
                res = loo_from_loglik(ll)
                # p_loo needs lpd = log mean p(y_i | theta, r); take it from the
                # conditional likelihood so p_loo keeps its usual meaning
                lc = self.log_lik("conditional").reshape(-1, ll.shape[-1])
                from scipy.special import logsumexp
                lpd_i = logsumexp(lc, axis=0) - np.log(lc.shape[0])
                p_i = lpd_i - res.pointwise["elpd_loo"].values
                res.pointwise["p_loo"] = p_i
                res.p_loo = float(p_i.sum())
                res.se_p_loo = float(np.sqrt(len(p_i) * np.var(p_i)))
            else:
                res = loo_from_loglik(ll)
            res.kind = kind
            cache[kind] = res
        if name is not None:
            cache[kind].name = name
        return cache[kind]

    # -- efficiency ----------------------------------------------------------
    def min_ess(self, include_ranef=False):
        s = self.summary(ranef=include_ranef)
        return float(s["ess"].min())

    def ess_per_second(self, include_ranef=False):
        """min ESS over parameters / (sampling + recovery time); warmup excluded."""
        return self.min_ess(include_ranef) / (self.timing["sample"] + self.timing["recover"])

    def __repr__(self):
        m = self.model
        marg = ("all" if len(m.marginalized) == len(m.classes) else
                ", ".join(c.name for c in m.marginalized) or "none")
        ch, dr = self.draws["sigma"].shape
        lines = [
            f" Family: {m.family}",
            f"Formula: {m.formula.text}",
            f"   Data: {len(m.y)} observations"
            + (f" ({m.n_dropped} rows with NA dropped)" if m.n_dropped else ""),
            "  Groups: " + ", ".join(f"{c.name} ({c.k} levels; {', '.join(c.terms)})"
                                     for c in m.classes),
            f"  Draws: {ch} chains x {dr}; marginalized: {marg}"
            + (f" [{m.marginal.solver} Cholesky, D={m.marginal.D}]" if m.marginal else ""),
            f"   Time: warmup {self.timing['warmup']:.1f}s, sampling {self.timing['sample']:.1f}s"
            + (f", recovery {self.timing['recover']:.1f}s" if self.timing["recover"] else ""),
            f"  NUTS: {self.diagnostics['divergences']} divergences, "
            f"{self.diagnostics['mean_tree_steps']:.1f} leapfrog steps/draw",
            "",
            self.summary().round(3).to_string(),
        ]
        return "\n".join(lines)
