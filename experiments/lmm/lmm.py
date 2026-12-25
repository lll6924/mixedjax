"""Linear mixed-effects models: vanilla HMC vs marginalizing ALL random effects.

Model (general LMM, as in Lai, Domke & Sheldon, NeurIPS 2024, Sec. 2):

    y = X beta + sum_c Z_c u_c + eps,        eps ~ N(0, sigma_e^2 I)
    u_{c,g} ~ N(mu_c e_1, Sigma_c),          g = 1..k_c   (d_c effects per group)
    Sigma_c = diag(tau_c) Omega_c diag(tau_c),  Omega_c ~ LKJ(2) if d_c > 1

Stacking all random effects into v (dimension D = sum_c k_c d_c), with
y ~ N(X beta + B v, sigma_e^2 I), the marginal likelihood is (determinant
and Woodbury lemmas, paper Sec. 3):

    log p(y | Theta) = -1/2 [ N log 2 pi + N log sigma_e^2 + log det Sigma_v
                              + log det F + r^T r / sigma_e^2 - x^T F^{-1} x ]
    F = Sigma_v^{-1} + B^T B / sigma_e^2,   r = y - X beta - B mu_v,
    x = B^T r / sigma_e^2.

The paper marginalizes all classes only when Sigma_v and Sigma_y are scaled
identities (Sec. 4, via an eigendecomposition of B^T B) and leaves the general
case open (Sec. 7.2). Here F is handled for ANY Sigma_v with the sparse
Cholesky library: its sparsity pattern (d x d blocks plus the pattern of
B^T B) is fixed, so the symbolic analysis is done once and every HMC step
does one differentiable sparse factorization.

Recovery: v | Theta, y ~ N(mu_v + F^{-1} x, F^{-1}).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import scipy.sparse as sp

import sparse_cholesky as sc


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class GroupClass:
    name: str
    groups: np.ndarray        # (N,) group index of each observation
    Z: np.ndarray             # (N, d) effect covariates; column 0 = 1 (intercept)
    k: int                    # number of groups
    has_mean: bool = False    # intercept mean mu_c (e.g. grouse model)
    fixed_tau: float | None = None    # known scale (e.g. ETH: u ~ N(0, 1)), not sampled
    tau_prior: tuple | None = None    # (kind, scale); default: the dataset's scale prior

    @property
    def d(self) -> int:
        return self.Z.shape[1]


@dataclass
class LMMData:
    name: str
    y: np.ndarray             # (N,)
    X: np.ndarray             # (N, p) fixed-effects design
    classes: list[GroupClass]
    scale_prior: str = "halfnormal"   # prior on tau_c and sigma_e
    scale_param: float = 1.0
    beta_scale: float | tuple = 5.0     # scalar or one per column of X
    beta_loc: float | tuple = 0.0
    sigma_prior: tuple | None = None    # (kind, scale); default: the dataset's scale prior
    lkj_conc: float = 2.0
    max_tree_depth: int = 10
    truth: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return self.y.shape[0]

    @property
    def D(self) -> int:
        return sum(c.k * c.d for c in self.classes)


# ---------------------------------------------------------------------------
# Synthetic datasets mirroring the paper's model structures
# ---------------------------------------------------------------------------

def make_crossed3(n_students=1000, n_profs=300, n_depts=14, per_student=10, seed=0):
    """ETH-instructor-evaluation-like: crossed students x professors, plus
    departments; fixed effects: intercept + 'teaching outside own dept'.
    Unlike the paper's version (unit variances), each class has its own
    scale tau_c, so the paper's all-effects method (Sec. 4) does not apply."""
    rng = np.random.default_rng(seed)
    prof_dept = rng.integers(0, n_depts, n_profs)
    s = np.repeat(np.arange(n_students), per_student)
    p = rng.integers(0, n_profs, s.size)
    dpt = np.where(rng.random(s.size) < 0.15, rng.integers(0, n_depts, s.size), prof_dept[p])
    t = (dpt != prof_dept[p]).astype(float)
    tau = np.array([0.3, 0.5, 0.2])
    u1, u2, u3 = (rng.normal(0, tau[i], k) for i, k in enumerate((n_students, n_profs, n_depts)))
    beta = np.array([3.0, -0.2])
    sigma = 1.0
    X = np.stack([np.ones(s.size), t], 1)
    y = X @ beta + u1[s] + u2[p] + u3[dpt] + rng.normal(0, sigma, s.size)
    one = np.ones((s.size, 1))
    return LMMData(
        "crossed3", y, X,
        [GroupClass("students", s, one, n_students), GroupClass("professors", p, one, n_profs),
         GroupClass("departments", dpt, one, n_depts)],
        truth=dict(tau=tau, beta=beta, sigma=sigma))


def make_cognitive(n_subj=40, n_items=48, n_obs=2855, seed=0):
    """dillonE1-like crossed subjects x items with correlated random
    intercepts AND slopes for both classes (d = 2), log-scale response."""
    rng = np.random.default_rng(seed)
    subj = rng.integers(0, n_subj, n_obs)
    item = rng.integers(0, n_items, n_obs)
    x = rng.choice([-0.5, 0.5], n_obs)                 # sum-coded condition
    def effects(k, tau, rho):
        S = np.array([[tau[0] ** 2, rho * tau[0] * tau[1]], [rho * tau[0] * tau[1], tau[1] ** 2]])
        return rng.multivariate_normal(np.zeros(2), S, k)
    tau_s, tau_i = np.array([0.25, 0.08]), np.array([0.15, 0.05])
    us, ui = effects(n_subj, tau_s, 0.4), effects(n_items, tau_i, -0.3)
    beta = np.array([6.0, 0.05])
    sigma = 0.4
    X = np.stack([np.ones(n_obs), x], 1)
    y = (X @ beta + us[subj, 0] + us[subj, 1] * x + ui[item, 0] + ui[item, 1] * x
         + rng.normal(0, sigma, n_obs))
    Z = np.stack([np.ones(n_obs), x], 1)
    return LMMData(
        "cognitive", y, X,
        [GroupClass("subjects", subj, Z, n_subj), GroupClass("items", item, Z, n_items)],
        truth=dict(tau_subjects=tau_s, tau_items=tau_i, beta=beta, sigma=sigma))


def make_grouse(n_loc=63, n_brood=118, n_obs=403, seed=0):
    """Grouse-ticks-like: broods nested in locations, intercept means mu_c,
    HalfCauchy(5) scale priors, fixed effects year and altitude. The location
    scale is small, which creates the funnel the paper discusses."""
    rng = np.random.default_rng(seed)
    brood_loc = np.concatenate([np.arange(n_loc), rng.integers(0, n_loc, n_brood - n_loc)])
    brood = np.concatenate([np.arange(n_brood), rng.integers(0, n_brood, n_obs - n_brood)])
    loc = brood_loc[brood]
    year = rng.integers(0, 3, n_obs).astype(float) - 1.0
    alt = rng.normal(0, 1, n_loc)[loc]
    tau = np.array([0.6, 0.15])
    mu = np.array([0.5, 0.3])
    u1, u2 = rng.normal(mu[0], tau[0], n_brood), rng.normal(mu[1], tau[1], n_loc)
    beta = np.array([0.3, -0.4])
    sigma = 0.5
    X = np.stack([year, alt], 1)
    y = X @ beta + u1[brood] + u2[loc] + rng.normal(0, sigma, n_obs)
    one = np.ones((n_obs, 1))
    return LMMData(
        "grouse", y, X,
        [GroupClass("broods", brood, one, n_brood, has_mean=True),
         GroupClass("locations", loc, one, n_loc, has_mean=True)],
        scale_prior="halfcauchy", scale_param=5.0, beta_scale=1.0,
        truth=dict(tau=tau, mu=mu, beta=beta, sigma=sigma))


DATASETS = {"crossed3": make_crossed3, "cognitive": make_cognitive, "grouse": make_grouse}


def get_dataset(name: str) -> LMMData:
    if name in DATASETS:
        return DATASETS[name]()
    import real_data
    return real_data.load(name)


# ---------------------------------------------------------------------------
# Shared priors over global parameters Theta
# ---------------------------------------------------------------------------

def _scale_dist(prior, shape=()):
    kind, scale = prior
    base = dist.HalfNormal(scale) if kind == "halfnormal" else dist.HalfCauchy(scale)
    return base.expand(shape).to_event(len(shape)) if shape else base


def sample_globals(data: LMMData):
    p = data.X.shape[1]
    default = (data.scale_prior, data.scale_param)
    loc = jnp.broadcast_to(jnp.asarray(data.beta_loc, float), (p,))
    scale = jnp.broadcast_to(jnp.asarray(data.beta_scale, float), (p,))
    beta = numpyro.sample("beta", dist.Normal(loc, scale).to_event(1))
    sigma = numpyro.sample("sigma", _scale_dist(data.sigma_prior or default))
    per_class = []
    for c in data.classes:
        if c.fixed_tau is not None:
            tau = jnp.full((c.d,), c.fixed_tau)
        else:
            tau = numpyro.sample(f"tau_{c.name}", _scale_dist(c.tau_prior or default, (c.d,)))
        L = (numpyro.sample(f"Lcorr_{c.name}", dist.LKJCholesky(c.d, data.lkj_conc))
             if c.d > 1 else jnp.ones((1, 1)))
        mu = numpyro.sample(f"mu_{c.name}", dist.Normal(0, 1)) if c.has_mean else 0.0
        per_class.append((tau[:, None] * L, mu))          # scale_tril S_c, mean
    return beta, sigma, per_class


def _linear_predictor(data: LMMData, beta, us):
    eta = jnp.asarray(data.X) @ beta
    for c, u in zip(data.classes, us):
        eta = eta + jnp.sum(jnp.asarray(c.Z) * u[c.groups], axis=1)
    return eta


# ---------------------------------------------------------------------------
# Vanilla models (sample every random effect)
# ---------------------------------------------------------------------------

def vanilla_centered(data: LMMData):
    beta, sigma, per_class = sample_globals(data)
    us = []
    for c, (S, mu) in zip(data.classes, per_class):
        loc = jnp.zeros(c.d).at[0].set(mu)
        us.append(numpyro.sample(f"u_{c.name}", dist.MultivariateNormal(loc, scale_tril=S)
                                 .expand([c.k]).to_event(1)))
    numpyro.sample("y", dist.Normal(_linear_predictor(data, beta, us), sigma), obs=data.y)


def vanilla_noncentered(data: LMMData):
    beta, sigma, per_class = sample_globals(data)
    us = []
    for c, (S, mu) in zip(data.classes, per_class):
        eps = numpyro.sample(f"z_{c.name}", dist.Normal(0, 1).expand([c.k, c.d]).to_event(2))
        u = eps @ S.T
        u = u.at[:, 0].add(mu)
        us.append(numpyro.deterministic(f"u_{c.name}", u))
    numpyro.sample("y", dist.Normal(_linear_predictor(data, beta, us), sigma), obs=data.y)


# ---------------------------------------------------------------------------
# Marginalized model (all random effects integrated out, sparse Cholesky)
# ---------------------------------------------------------------------------

class Marginalizer:
    """Precomputes everything that depends only on the data and the design,
    so that log p(y | Theta) costs one sparse factorization + two solves."""

    def __init__(self, data: LMMData, ordering="best"):
        self.data = data
        rows, cols, vals, offsets = [], [], [], []
        off = 0
        for c in data.classes:
            offsets.append(off)
            for j in range(c.d):
                rows.append(np.arange(data.N))
                cols.append(off + c.groups * c.d + j)
                vals.append(c.Z[:, j])
            off += c.k * c.d
        self.offsets = offsets
        self.B_rows = np.concatenate(rows)
        self.B_cols = np.concatenate(cols)
        self.B_vals = np.concatenate(vals)
        D = off
        B = sp.csr_matrix((self.B_vals, (self.B_rows, self.B_cols)), shape=(data.N, D))
        BtB = sp.csr_matrix(B.T @ B)
        # pattern of F = blocks of Sigma_v^{-1}  U  pattern of B^T B
        br, bc = [], []
        for c, o in zip(data.classes, offsets):
            ii, jj = np.meshgrid(np.arange(c.d), np.arange(c.d), indexing="ij")
            g = np.arange(c.k)[:, None, None] * c.d + o
            br.append((g + ii).ravel())
            bc.append((g + jj).ravel())
        blocks = sp.csr_matrix((np.ones(sum(x.size for x in br)),
                                (np.concatenate(br), np.concatenate(bc))), shape=(D, D))
        pattern = abs(BtB) + blocks
        self.sym = sc.analyze(pattern, ordering=ordering)
        self.btb_lower = jnp.asarray(self.sym.lower_values(BtB))
        # positions (in the lower-triangular value vector) of each class's
        # d x d block entries (i >= j), one per group
        lookup = {(r, c_): i for i, (r, c_) in enumerate(zip(self.sym.a_rows, self.sym.a_cols))}
        pos, src = [], []
        for ci, (c, o) in enumerate(zip(data.classes, offsets)):
            for i in range(c.d):
                for j in range(i + 1):
                    r = o + np.arange(c.k) * c.d + i
                    cc = o + np.arange(c.k) * c.d + j
                    pos.append(np.array([lookup[(a, b)] for a, b in zip(r, cc)]))
                    src.append(np.full(c.k, len(src)))     # which block entry
        self.block_pos = np.concatenate(pos)
        self.block_src = np.concatenate(src)
        # intercept positions of classes with a mean, for B mu_v and mu_v
        self.D = D

    # -- helpers -----------------------------------------------------------
    def _block_entries(self, per_class):
        """Lower-triangular entries of each Sigma_c^{-1}, flattened in the
        same (class, i, j<=i) order used for block_pos/block_src; plus
        log det Sigma_v."""
        entries, logdet = [], 0.0
        for c, (S, _) in zip(self.data.classes, per_class):
            Sinv = jax.scipy.linalg.solve_triangular(S, jnp.eye(c.d), lower=True)
            P = Sinv.T @ Sinv                                    # Sigma_c^{-1}
            for i in range(c.d):
                for j in range(i + 1):
                    entries.append(P[i, j])
            logdet = logdet + c.k * 2.0 * jnp.sum(jnp.log(jnp.diag(S)))
        return jnp.stack(entries), logdet

    def _residual(self, beta, per_class):
        r = jnp.asarray(self.data.y) - jnp.asarray(self.data.X) @ beta
        for c, (_, mu) in zip(self.data.classes, per_class):
            if c.has_mean:
                r = r - mu                                       # intercept col = 1
        return r

    def _Bt(self, r):
        return jax.ops.segment_sum(jnp.asarray(self.B_vals) * r[self.B_rows],
                                   self.B_cols, num_segments=self.D)

    def factor(self, sigma, per_class):
        entries, logdet_Sv = self._block_entries(per_class)
        a = self.btb_lower / sigma**2
        a = a.at[self.block_pos].add(entries[self.block_src])
        return sc.factorize(self.sym, a), logdet_Sv

    # -- public --------------------------------------------------------------
    def log_marginal(self, beta, sigma, per_class):
        N = self.data.N
        F, logdet_Sv = self.factor(sigma, per_class)
        r = self._residual(beta, per_class)
        x = self._Bt(r) / sigma**2
        quad = r @ r / sigma**2 - x @ sc.solve(self.sym, F, x)
        return -0.5 * (N * jnp.log(2 * jnp.pi) + 2 * N * jnp.log(sigma)
                       + logdet_Sv + sc.logdet(self.sym, F) + quad)

    def recover(self, key, beta, sigma, per_class):
        """One exact draw of all random effects from p(v | Theta, y)."""
        F, _ = self.factor(sigma, per_class)
        r = self._residual(beta, per_class)
        x = self._Bt(r) / sigma**2
        mean = sc.solve(self.sym, F, x)
        z = jax.random.normal(key, (self.D,))
        v = mean + sc.solve_Lt(self.sym, F, z)[self.sym.iperm]
        out = {}
        for c, o, (_, mu) in zip(self.data.classes, self.offsets, per_class):
            u = v[o:o + c.k * c.d].reshape(c.k, c.d)
            if c.has_mean:
                u = u.at[:, 0].add(mu)
            out[f"u_{c.name}"] = u
        return out

    def model(self):
        beta, sigma, per_class = sample_globals(self.data)
        numpyro.factor("y_marginal", self.log_marginal(beta, sigma, per_class))


def globals_from_samples(data: LMMData, s: dict, i):
    """Rebuild (beta, sigma, per_class) from posterior sample i."""
    per_class = []
    for c in data.classes:
        tau = (jnp.full((c.d,), c.fixed_tau) if c.fixed_tau is not None
               else s[f"tau_{c.name}"][i])
        L = s[f"Lcorr_{c.name}"][i] if c.d > 1 else jnp.ones((1, 1))
        mu = s[f"mu_{c.name}"][i] if c.has_mean else 0.0
        per_class.append((tau[:, None] * L, mu))
    return s["beta"][i], s["sigma"][i], per_class


def dense_log_marginal(data: LMMData, beta, sigma, per_class):
    """O(N^3) reference: y ~ N(X beta + B mu_v, sigma^2 I + B Sigma_v B^T)."""
    N = data.N
    mean = jnp.asarray(data.X) @ beta
    cov = sigma**2 * jnp.eye(N)
    for c, (S, mu) in zip(data.classes, per_class):
        G = jax.nn.one_hot(c.groups, c.k)                        # (N, k)
        Sigma = S @ S.T
        for i in range(c.d):
            for j in range(c.d):
                Zi, Zj = jnp.asarray(c.Z[:, i]), jnp.asarray(c.Z[:, j])
                cov = cov + Sigma[i, j] * (Zi[:, None] * G) @ (Zj[:, None] * G).T
        if c.has_mean:
            mean = mean + mu
    return jax.scipy.stats.multivariate_normal.logpdf(jnp.asarray(data.y), mean, cov)
