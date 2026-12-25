"""Pareto-smoothed importance-sampling leave-one-out cross-validation.

Implements PSIS-LOO of Vehtari, Gelman & Gabry (2017, Stat. Comput.) and
Vehtari et al. (2024, JMLR "Pareto smoothed importance sampling"), following
the R package `loo`: the M = ceil(min(0.2 S, 3 sqrt(S / r_eff))) largest
importance ratios are replaced by expected order statistics of a generalized
Pareto fitted with the Zhang & Stephens (2009) estimator, weights are
truncated at the largest raw weight, and k-hat diagnoses reliability
(k-hat > min(1 - 1/log10(S), 0.7) means that point's estimate is unreliable).

The pointwise log-likelihood is *conditional* on the varying effects,
log p(y_i | b, r, sigma), as in brms. With marginalize=True the varying
effects are exact posterior draws (recovered after sampling), so the same
LOO is computed either way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


def gpdfit(x):
    """Generalized Pareto (k, sigma) for sorted positive exceedances x
    (Zhang & Stephens 2009, with loo's weakly informative prior on k)."""
    n = x.size
    prior, m = 3.0, 30 + int(np.sqrt(n))
    j = np.arange(1, m + 1)
    xstar = x[int(np.floor(n / 4 + 0.5)) - 1]
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(m / (j - 0.5))) / prior / xstar
    a = -theta
    k = np.array([np.mean(np.log1p(ai * x)) for ai in a])
    lth = n * (np.log(a / k) - k - 1.0)
    w = np.exp(lth - logsumexp(lth))
    th = np.sum(theta * w)
    k = np.mean(np.log1p(-th * x))
    sigma = -k / th
    k = (n * k + 10 * 0.5) / (n + 10)                   # weakly informative prior
    return k, sigma


def _qgpd(p, k, sigma):
    return sigma * np.expm1(-k * np.log1p(-p)) / k


def psis(log_ratios, r_eff=1.0):
    """Smoothed normalized log weights and k-hat for one vector of log ratios."""
    lw = np.array(log_ratios, float)
    S = lw.size
    lw -= lw.max()
    M = int(np.ceil(min(0.2 * S, 3 * np.sqrt(S / r_eff))))
    k = np.inf
    if M >= 5:
        order = np.argsort(lw)
        tail = order[-M:]
        cutoff = lw[order[-M - 1]]
        x = np.exp(lw[tail]) - np.exp(cutoff)
        if np.ptp(x) > 0:
            k, sigma = gpdfit(x)
            if np.isfinite(k):
                p = (np.arange(1, M + 1) - 0.5) / M
                lw[tail] = np.log(_qgpd(p, k, sigma) + np.exp(cutoff))
        lw = np.minimum(lw, 0.0)
    return lw - logsumexp(lw), k


@dataclass
class LOO:
    elpd_loo: float
    se_elpd_loo: float
    p_loo: float
    se_p_loo: float
    pointwise: "object"            # DataFrame: elpd_loo, p_loo, looic, pareto_k
    n_draws: int
    k_threshold: float
    name: str = ""

    @property
    def looic(self):
        return -2 * self.elpd_loo

    @property
    def se_looic(self):
        return 2 * self.se_elpd_loo

    @property
    def n_bad_k(self):
        return int(np.sum(self.pointwise["pareto_k"] > self.k_threshold))

    def __repr__(self):
        n = len(self.pointwise)
        lines = [f"Computed from {self.n_draws} by {n} log-likelihood matrix (PSIS-LOO)",
                 "",
                 f"         Estimate     SE",
                 f"elpd_loo {self.elpd_loo:9.1f} {self.se_elpd_loo:6.1f}",
                 f"p_loo    {self.p_loo:9.1f} {self.se_p_loo:6.1f}",
                 f"looic    {self.looic:9.1f} {self.se_looic:6.1f}",
                 ""]
        if self.n_bad_k:
            lines.append(f"Warning: {self.n_bad_k} of {n} observations have Pareto k > "
                         f"{self.k_threshold:.2f}; their LOO estimates are unreliable.")
        else:
            lines.append(f"All Pareto k estimates are good (k < {self.k_threshold:.2f}).")
        return "\n".join(lines)


def _r_eff(loglik_chains):
    """Relative efficiency of exp(loglik) per observation (as loo::relative_eff)."""
    from numpyro.diagnostics import effective_sample_size
    C, S, n = loglik_chains.shape
    if C < 2 and S < 4:
        return np.ones(n)
    lik = np.exp(loglik_chains - loglik_chains.max(axis=(0, 1), keepdims=True))
    ess = effective_sample_size(lik)
    return np.clip(np.nan_to_num(ess / (C * S), nan=1.0), 1e-3, 1.0)


def loo_from_loglik(loglik, r_eff=None, name=""):
    """PSIS-LOO from a (chains, draws, n) or (draws, n) pointwise log-likelihood."""
    import pandas as pd
    ll = np.asarray(loglik, float)
    if ll.ndim == 2:
        ll = ll[None]
    if r_eff is None:
        r_eff = _r_eff(ll)
    C, S, n = ll.shape
    ll2 = ll.reshape(C * S, n)
    elpd_i, k_i = np.empty(n), np.empty(n)
    for i in range(n):
        lw, k_i[i] = psis(-ll2[:, i], r_eff[i])
        elpd_i[i] = logsumexp(lw + ll2[:, i])
    lpd_i = logsumexp(ll2, axis=0) - np.log(C * S)
    p_i = lpd_i - elpd_i
    se = lambda v: float(np.sqrt(n * np.var(v)))
    pointwise = pd.DataFrame({"elpd_loo": elpd_i, "p_loo": p_i, "looic": -2 * elpd_i,
                              "pareto_k": k_i})
    thr = min(1 - 1 / np.log10(C * S), 0.7)
    return LOO(float(elpd_i.sum()), se(elpd_i), float(p_i.sum()), se(p_i), pointwise,
               C * S, thr, name)


def loo_compare(*loos, names=None):
    """Models ranked by elpd_loo, with differences and their SE (paired,
    over observations), as loo::loo_compare. Accepts LOO objects or fits."""
    import pandas as pd
    objs = [l if isinstance(l, LOO) else l.loo() for l in loos]
    names = names or [o.name or f"model{i + 1}" for i, o in enumerate(objs)]
    n = {len(o.pointwise) for o in objs}
    if len(n) != 1:
        raise ValueError("models were evaluated on different numbers of observations")
    best = int(np.argmax([o.elpd_loo for o in objs]))
    rows = []
    for nm, o in zip(names, objs):
        d = o.pointwise["elpd_loo"].values - objs[best].pointwise["elpd_loo"].values
        rows.append(dict(model=nm, elpd_diff=float(d.sum()),
                         se_diff=float(np.sqrt(len(d) * np.var(d))),
                         elpd_loo=o.elpd_loo, se_elpd_loo=o.se_elpd_loo, p_loo=o.p_loo,
                         looic=o.looic))
    return pd.DataFrame(rows).set_index("model").sort_values("elpd_diff", ascending=False)
