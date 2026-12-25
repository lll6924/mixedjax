"""Mixed-effects model: formula + data + family + priors -> NumPyro model.

Parameter names follow brms:

    b_<coef>                 population-level ("fixed") effects
    sd_<group>__<term>       standard deviation of a varying effect
    cor_<group>__<t1>__<t2>  correlation between varying effects (output only;
                             sampled as the Cholesky factor L_<group>)
    sigma                    residual standard deviation
    r_<group>                varying effects, (levels, terms) per draw

Priors are NumPyro distributions keyed by brms class, most specific wins:

    "b_<coef>" > "Intercept" (for b_Intercept) > "b"
    "sd_<group>__<term>" > "sd_<group>" > "sd"
    "cor_<group>" > "cor"          (an LKJ concentration, a float)
    "sigma"

A plain number as an sd prior fixes that sd (e.g. {"sd": 1.0} gives
r ~ N(0, 1), the ETH model of Lai et al. 2024).

Defaults mimic brms: Intercept ~ StudentT(3, median(y), s), sd and sigma ~
half-StudentT(3, 0, s) with s = max(2.5, mad(y)) on the response scale
(log scale for lognormal), LKJ(1) correlations, and flat priors on the
other coefficients. Unlike brms, the intercept prior applies to the
intercept of the uncentred predictors.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.distributions import constraints

from .formula import parse_formula, design, group_index, group_labels
from .marginal import REClass, GaussianMarginal

FAMILIES = ("gaussian", "lognormal")


def half_student_t(df, scale):
    return dist.FoldedDistribution(dist.StudentT(df, 0.0, scale))


def flat():
    return dist.ImproperUniform(constraints.real, (), ())


class MixedModel:
    """A linear mixed model y ~ N(X b + sum_g Z_g r_g, sigma^2), r_g ~ N(0, Sigma_g)
    (on log y for family="lognormal").

    marginalize: True (all grouping factors), False (none), or a list of
    class names, e.g. ["subj"], to integrate out only those. Marginalized
    effects are still reported: they are drawn exactly from p(r | rest, y)
    after sampling.
    """

    def __init__(self, formula: str, data, family: str = "gaussian", priors: dict | None = None,
                 marginalize=True, solver: str = "auto"):
        import pandas as pd
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, not {family!r}")
        self.formula = parse_formula(formula)
        self.family = family
        df = pd.DataFrame(data)
        missing = self.formula.variables() - set(df.columns)
        if missing:
            raise KeyError(f"columns not in data: {sorted(missing)}")
        n0 = len(df)
        df = df.dropna(subset=sorted(self.formula.variables())).reset_index(drop=True)
        self.n_dropped = n0 - len(df)
        self.data = df

        y = np.asarray(df[self.formula.response], float)
        self.y_obs = y
        if family == "lognormal":
            if np.any(y <= 0):
                raise ValueError("lognormal family needs a positive response")
            self.jacobian = -float(np.sum(np.log(y)))
            y = np.log(y)
        else:
            self.jacobian = 0.0
        self.y = y
        self.levels = {}                        # categorical coding, reused for newdata
        self.X, self.xnames = design(df, self.formula.fixed, self.levels)

        # varying-effect classes; '||' splits into one class per term
        self.classes: list[REClass] = []
        self._class_specs = []                  # (GroupTerm, Z columns) per class
        used = {}
        for gt in self.formula.groups:
            Z, znames = design(df, gt.effects, self.levels)
            codes, levels = group_index(df, gt.group)
            blocks = ([(list(range(len(znames))), znames)] if gt.correlated
                      else [([j], [n]) for j, n in enumerate(znames)])
            for jj, nb in blocks:
                Zb = Z[:, jj]
                self._class_specs.append((gt, jj))
                name = gt.group_name
                used[name] = used.get(name, 0) + 1
                if used[name] > 1:
                    name = f"{name}_{used[name]}"
                self.classes.append(REClass(name, codes, Zb, levels, nb))
        if not self.classes:
            raise ValueError("no varying effects in formula; this library fits mixed models")

        self.priors = self._default_priors()
        self.priors.update(priors or {})
        self.set_marginalize(marginalize, solver)

    # ------------------------------------------------------------------
    def new_design(self, newdata):
        """Fixed design and, per class, (group codes, Z, labels) for new data,
        coded as in training. Unseen group levels get code -1."""
        import pandas as pd
        df = pd.DataFrame(newdata)
        need = self.formula.variables() - {self.formula.response}
        missing = need - set(df.columns)
        if missing:
            raise KeyError(f"columns not in newdata: {sorted(missing)}")
        if df[sorted(need)].isna().any().any():
            raise ValueError("newdata has missing values in model columns")
        X, _ = design(df, self.formula.fixed, self.levels)
        out = []
        for c, (gt, jj) in zip(self.classes, self._class_specs):
            Z, _ = design(df, gt.effects, self.levels)
            codes, _ = group_index(df, gt.group, c.levels)
            out.append((codes, Z[:, jj], group_labels(df, gt.group)))
        return X, out

    def set_marginalize(self, marginalize, solver="auto"):
        names = [c.name for c in self.classes]
        if marginalize is True:
            sel = names
        elif marginalize is False or marginalize is None:
            sel = []
        else:
            sel = [marginalize] if isinstance(marginalize, str) else list(marginalize)
            bad = set(sel) - set(names)
            if bad:
                raise ValueError(f"unknown grouping classes {sorted(bad)}; have {names}")
        self.marginalized = [c for c in self.classes if c.name in sel]
        self.sampled = [c for c in self.classes if c.name not in sel]
        self.marginal = (GaussianMarginal(len(self.y), self.marginalized, solver=solver)
                         if self.marginalized else None)
        return self

    def _default_priors(self):
        y = self.y
        mad = float(np.median(np.abs(y - np.median(y))) * 1.4826)
        s = max(2.5, round(mad, 1))
        return {"Intercept": dist.StudentT(3.0, float(np.round(np.median(y), 1)), s),
                "b": flat(), "sd": half_student_t(3.0, s), "sigma": half_student_t(3.0, s),
                "cor": 1.0}

    def _prior(self, *keys):
        for k in keys:
            if k is not None and k in self.priors:
                return self.priors[k]
        raise KeyError(keys)

    # ------------------------------------------------------------------
    def _params(self, site):
        """Shared parameter block. `site(name, dist)` samples or looks up."""
        b = [site(f"b_{n}", self._prior(f"b_{n}", "Intercept" if n == "Intercept" else None, "b"))
             for n in self.xnames]
        b = jnp.stack(b) if b else jnp.zeros(0)
        sigma = site("sigma", self._prior("sigma"))
        S = {}
        for c in self.classes:
            sds = []
            for t in c.terms:
                pr = self._prior(f"sd_{c.name}__{t}", f"sd_{c.name}", "sd")
                # a number instead of a distribution fixes the sd (e.g. 1.0)
                sds.append(jnp.asarray(float(pr)) if isinstance(pr, (int, float))
                           else site(f"sd_{c.name}__{t}", pr))
            sd = jnp.stack(sds)
            if c.d > 1:
                conc = self._prior(f"cor_{c.name}", "cor")
                L = site(f"L_{c.name}", dist.LKJCholesky(c.d, conc))
            else:
                L = jnp.ones((1, 1))
            S[c.name] = sd[:, None] * L
        return b, sigma, S

    def _sampled_effects(self, site, S):
        out = {}
        for c in self.sampled:
            z = site(f"z_{c.name}", dist.Normal(0, 1).expand([c.k, c.d]).to_event(2))
            out[c.name] = z @ S[c.name].T                  # non-centred
        return out

    def _eta_fixed_sampled(self, b, r):
        eta = jnp.asarray(self.X) @ b
        for c in self.sampled:
            eta = eta + jnp.sum(jnp.asarray(c.Z) * r[c.name][c.groups], axis=1)
        return eta

    def model(self):
        """The NumPyro model (no arguments; data are closed over)."""
        b, sigma, S = self._params(numpyro.sample)
        r = self._sampled_effects(numpyro.sample, S)
        for name, v in r.items():
            numpyro.deterministic(f"r_{name}", v)
        eta = self._eta_fixed_sampled(b, r)
        if self.marginal is None:
            lik = (dist.LogNormal if self.family == "lognormal" else dist.Normal)(eta, sigma)
            numpyro.sample("y", lik, obs=jnp.asarray(self.y_obs))
        else:
            resid = jnp.asarray(self.y) - eta
            S_m = [S[c.name] for c in self.marginalized]
            numpyro.factor("y_marginal", self.marginal.logp(resid, sigma, S_m) + self.jacobian)

    def recover(self, key, sample: dict):
        """Exact draw of the marginalized effects for one posterior sample."""
        look = lambda name, d: sample[name]
        b, sigma, S = self._params(look)
        r = {c.name: sample[f"r_{c.name}"] for c in self.sampled}
        resid = jnp.asarray(self.y) - self._eta_fixed_sampled(b, r)
        draws = self.marginal.sample(key, resid, sigma, [S[c.name] for c in self.marginalized])
        return {f"r_{c.name}": v for c, v in zip(self.marginalized, draws)}

    # ------------------------------------------------------------------
    def fit(self, chains=4, warmup=1000, samples=1000, seed=0, target_accept=0.8,
            max_tree_depth=10, chain_method="sequential", progress_bar=False, **nuts_kwargs):
        from .results import run_nuts
        return run_nuts(self, chains=chains, warmup=warmup, samples=samples, seed=seed,
                        target_accept=target_accept, max_tree_depth=max_tree_depth,
                        chain_method=chain_method, progress_bar=progress_bar, **nuts_kwargs)


def fit(formula: str, data, family: str = "gaussian", priors: dict | None = None,
        marginalize=True, solver: str = "auto", **kwargs):
    """Fit a mixed model with NUTS. See MixedModel and MixedModel.fit.

    >>> f = mixedjax.fit("rt ~ cond + (1 + cond | subj) + (1 + cond | item)", df,
    ...                  family="lognormal", marginalize=True)
    >>> f.summary()
    """
    return MixedModel(formula, data, family, priors, marginalize, solver).fit(**kwargs)
