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
    kind: str = "conditional"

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
        lines = [f"Computed from {self.n_draws} by {n} log-likelihood matrix "
                 f"(PSIS-LOO, {self.kind} likelihood)",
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


def loo_compare(*loos, names=None, kind="conditional"):
    """Models ranked by elpd_loo, with differences and their SE (paired,
    over observations), as loo::loo_compare. Accepts LOO objects or fits."""
    import pandas as pd
    objs = [l if isinstance(l, LOO) else l.loo(kind) for l in loos]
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


# ---------------------------------------------------------------------------
# Marginal pointwise log-likelihood (varying effects integrated out)
# ---------------------------------------------------------------------------

def marginal_loo_loglik(fit, batch_size=64, max_dense=3000):
    """log p(y_i | y_{-i}, theta) with ALL varying effects integrated out
    exactly, (chains, draws, n).

    For y | theta ~ N(X b, Sigma), Sigma = sigma^2 I + B Sigma_v B^T, the
    Gaussian leave-one-out identity gives

        y_i | y_{-i}, theta ~ N(y_i - g_i / c_ii, 1 / c_ii),
        C = Sigma^{-1},  g = C (y - X b),

    and by Woodbury C = (I - B F^{-1} B^T / sigma^2) / sigma^2 with
    F = Sigma_v^{-1} + B^T B / sigma^2. Only the entries of F^{-1} at pairs
    of effects that share an observation are needed.

    This is the LOO method for non-factorized multivariate normal models of
    Bürkner, Gabry & Vehtari (2020, Computational Statistics 36:1243-1261,
    arXiv:1810.10559; implemented in brms for e.g. SAR models), applied to
    the marginal of a mixed model; Woodbury and F^{-1} replace the N x N
    inverse. On marginal vs conditional likelihoods for latent-variable
    model comparison, see Merkle, Furr & Rabe-Hesketh (2019, Psychometrika).

    PSIS on these values reweights only theta, so the importance ratios
    are far better behaved than with the conditional likelihood, while the
    target p(y_i | y_{-i}) is the same (each y_i is left out on its own; the
    rest of its group stays in). Works for fits made with either value of
    `marginalize` (only the theta draws are used).
    """
    import jax
    import jax.numpy as jnp
    from .marginal import GaussianMarginal
    from .predict import _cov_draws, _flat

    m = fit.model
    gm = GaussianMarginal(len(m.y), m.classes, solver="dense")
    if gm.D > max_dense:
        raise ValueError(f"marginal LOO forms a dense {gm.D}x{gm.D} inverse per draw; "
                         f"D > max_dense={max_dense}. Use kind='conditional'.")
    N = len(m.y)
    # per observation: its K nonzeros in B (one per class and effect)
    cols = np.asarray(gm.B_cols).reshape(-1, N).T                # (N, K)
    vals = np.asarray(gm.B_vals).reshape(-1, N).T
    C, S_ = fit.draws["sigma"].shape
    idx = np.arange(C * S_)
    b = np.stack([_flat(fit.draws[f"b_{n}"]) for n in m.xnames], 1)
    sigma = _flat(fit.draws["sigma"])
    Ls = [np.linalg.cholesky(_cov_draws(fit, c, idx) + 1e-12 * np.eye(c.d))
          for c in m.classes]
    y, X = jnp.asarray(m.y), jnp.asarray(m.X)
    cols_j, vals_j = jnp.asarray(cols), jnp.asarray(vals)

    def one(args):
        b_s, sig, L_list = args
        a, _ = gm._F_values(sig, list(L_list))
        Lf = gm._factor(a)                                        # dense Cholesky of F
        Finv = jax.scipy.linalg.cho_solve((Lf, True), jnp.eye(gm.D, dtype=a.dtype))
        r = y - X @ b_s
        x = gm.Bt(r) / sig**2
        mean = Finv @ x
        Bm = jnp.sum(vals_j * mean[cols_j], axis=1)
        q = jnp.einsum("na,nb,nab->n", vals_j, vals_j, Finv[cols_j[:, :, None], cols_j[:, None, :]])
        c = (1.0 - q / sig**2) / sig**2
        g = (r - Bm) / sig**2
        return -0.5 * jnp.log(2 * jnp.pi) + 0.5 * jnp.log(c) - 0.5 * g**2 / c

    out = jax.lax.map(jax.jit(one), (jnp.asarray(b), jnp.asarray(sigma),
                                     tuple(jnp.asarray(L) for L in Ls)),
                      batch_size=batch_size)
    ll = np.asarray(out).reshape(C, S_, N)
    if m.family == "lognormal":
        ll = ll - m.y
    return ll
