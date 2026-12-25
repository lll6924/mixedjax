"""Posterior predictions, brms style.

    posterior_linpred   eta = X b + sum_g Z_g r_g                  (draws, n)
    posterior_epred     E[y | eta, sigma]: eta, or exp(eta + sigma^2/2) for lognormal
    posterior_predict   draws of new observations y
    fitted / predict    summaries of epred / predict: Estimate, Est.Error, quantiles

Options shared by all of them:

    newdata           DataFrame with the predictor and grouping columns
                      (default: the data the model was fitted to)
    re_formula        None: all varying effects; False (or "NA"): none, i.e.
                      population-level predictions; a list of class names
                      to include only those
    allow_new_levels  group levels absent from the training data get effects
                      drawn from N(0, Sigma_g) under each posterior draw
                      (brms' sample_new_levels = "gaussian"); otherwise an error
    ndraws            use this many posterior draws (evenly thinned)
    seed              for new-level effects and predictive noise
"""

from __future__ import annotations

import numpy as np


def _flat(x):
    return np.asarray(x).reshape((-1,) + np.asarray(x).shape[2:])


def _thin(n_total, ndraws):
    if ndraws is None or ndraws >= n_total:
        return np.arange(n_total)
    return np.linspace(0, n_total - 1, ndraws).round().astype(int)


def _classes_used(model, re_formula):
    names = [c.name for c in model.classes]
    if re_formula is None:
        return set(names)
    if re_formula is False or (isinstance(re_formula, str) and re_formula.upper() == "NA"):
        return set()
    sel = [re_formula] if isinstance(re_formula, str) else list(re_formula)
    bad = set(sel) - set(names)
    if bad:
        raise ValueError(f"unknown classes in re_formula: {sorted(bad)}; have {names}")
    return set(sel)


def _cov_draws(fit, c, idx):
    """Sigma_g per draw, (S, d, d), rebuilt from sd_ and cor_ draws."""
    m, S = fit.model, len(idx)
    sd = []
    for t in c.terms:
        key = f"sd_{c.name}__{t}"
        if key in fit.draws:
            sd.append(_flat(fit.draws[key])[idx])
        else:                                           # fixed sd
            pr = m._prior(f"sd_{c.name}__{t}", f"sd_{c.name}", "sd")
            sd.append(np.full(S, float(pr)))
    sd = np.stack(sd, 1)
    Om = np.broadcast_to(np.eye(c.d), (S, c.d, c.d)).copy()
    for i in range(c.d):
        for j in range(i + 1, c.d):
            rho = _flat(fit.draws[f"cor_{c.name}__{c.terms[i]}__{c.terms[j]}"])[idx]
            Om[:, i, j] = Om[:, j, i] = rho
    return sd[:, :, None] * Om * sd[:, None, :]


def posterior_linpred(fit, newdata=None, re_formula=None, allow_new_levels=False,
                      ndraws=None, seed=0):
    m = fit.model
    idx = _thin(_flat(fit.draws["sigma"]).shape[0], ndraws)
    b = (np.stack([_flat(fit.draws[f"b_{n}"])[idx] for n in m.xnames], 1)
         if m.xnames else np.zeros((len(idx), 0)))
    if newdata is None:
        X = m.X
        per = [(c.groups, c.Z, None) for c in m.classes]
    else:
        X, per = m.new_design(newdata)
    eta = b @ X.T
    use = _classes_used(m, re_formula)
    rng = np.random.default_rng(seed)
    for c, (codes, Z, labels) in zip(m.classes, per):
        if c.name not in use:
            continue
        r = _flat(fit.draws[f"r_{c.name}"])[idx]                 # (S, k, d)
        new = codes < 0
        if new.any():
            if not allow_new_levels:
                raise ValueError(
                    f"newdata has levels of {c.name!r} not in the training data, e.g. "
                    f"{labels[new][0]!r}; pass allow_new_levels=True, or drop {c.name!r} "
                    "via re_formula")
            uniq, inv = np.unique(labels[new], return_inverse=True)
            L = np.linalg.cholesky(_cov_draws(fit, c, idx) + 1e-12 * np.eye(c.d))
            z = rng.standard_normal((len(idx), len(uniq), c.d))
            r = np.concatenate([r, np.einsum("sij,snj->sni", L, z)], axis=1)
            codes = codes.copy()
            codes[new] = c.k + inv
        eta = eta + np.einsum("snd,nd->sn", r[:, codes], Z)
    return eta


def _sigma(fit, ndraws):
    s = _flat(fit.draws["sigma"])
    return s[_thin(s.shape[0], ndraws)]


def posterior_epred(fit, newdata=None, re_formula=None, allow_new_levels=False,
                    ndraws=None, seed=0):
    eta = posterior_linpred(fit, newdata, re_formula, allow_new_levels, ndraws, seed)
    if fit.model.family == "lognormal":
        return np.exp(eta + 0.5 * _sigma(fit, ndraws)[:, None] ** 2)
    return eta


def posterior_predict(fit, newdata=None, re_formula=None, allow_new_levels=False,
                      ndraws=None, seed=0):
    eta = posterior_linpred(fit, newdata, re_formula, allow_new_levels, ndraws, seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    y = eta + _sigma(fit, ndraws)[:, None] * rng.standard_normal(eta.shape)
    return np.exp(y) if fit.model.family == "lognormal" else y


def summarize_draws(draws, probs=(0.025, 0.975)):
    import pandas as pd
    out = {"Estimate": draws.mean(0), "Est.Error": draws.std(0)}
    for p in probs:
        out[f"Q{100 * p:g}"] = np.quantile(draws, p, axis=0)
    return pd.DataFrame(out)
