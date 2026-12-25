"""Gaussian marginal likelihood with random effects integrated out.

For r = y - (everything that is sampled) and stacked random effects
v ~ N(0, Sigma_v) entering as B v,

    log N(r; 0, sigma^2 I + B Sigma_v B^T)
      = -1/2 [ N log 2pi + N log sigma^2 + log det Sigma_v + log det F
               + r^T r / sigma^2 - x^T F^{-1} x ],
    F = Sigma_v^{-1} + B^T B / sigma^2,   x = B^T r / sigma^2,

(matrix determinant lemma + Woodbury). F has a fixed sparsity pattern:
B^T B plus the d x d blocks of Sigma_v^{-1}. With solver="sparse" it is
factorized by the differentiable supernodal Cholesky of `sparse_cholesky`
(symbolic analysis once, one numeric factorization per log-density
evaluation); with solver="dense" by jnp.linalg.cholesky.

Exact recovery: v | ... ~ N(F^{-1} x, F^{-1}).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp


@dataclass
class REClass:
    """One block of random effects: k groups, d correlated effects each."""
    name: str
    groups: np.ndarray        # (N,) group code of each observation
    Z: np.ndarray             # (N, d) effect covariates
    levels: list              # k group labels
    terms: list               # d effect names

    @property
    def k(self):
        return len(self.levels)

    @property
    def d(self):
        return self.Z.shape[1]


def _keys(r, c, D):
    return np.asarray(r, np.int64) * D + np.asarray(c, np.int64)


class GaussianMarginal:
    def __init__(self, N: int, classes: list, solver: str = "auto"):
        self.N = N
        self.classes = classes
        rows, cols, vals, self.offsets = [], [], [], []
        off = 0
        for c in classes:
            self.offsets.append(off)
            for j in range(c.d):
                rows.append(np.arange(N))
                cols.append(off + c.groups * c.d + j)
                vals.append(c.Z[:, j])
            off += c.k * c.d
        D = self.D = off
        self.B_rows = jnp.asarray(np.concatenate(rows))
        self.B_cols = jnp.asarray(np.concatenate(cols))
        self.B_vals = jnp.asarray(np.concatenate(vals), float)
        B = sp.csr_matrix((np.asarray(self.B_vals),
                           (np.asarray(self.B_rows), np.asarray(self.B_cols))), shape=(N, D))
        BtB = sp.coo_matrix(B.T @ B)
        br, bc = [], []
        for c, o in zip(classes, self.offsets):
            ii, jj = np.meshgrid(np.arange(c.d), np.arange(c.d), indexing="ij")
            g = np.arange(c.k)[:, None, None] * c.d + o
            br.append((g + ii).ravel())
            bc.append((g + jj).ravel())
        blocks = sp.coo_matrix((np.ones(sum(x.size for x in br)),
                                (np.concatenate(br), np.concatenate(bc))), shape=(D, D))
        pattern = sp.tril(abs(BtB).tocsr() + blocks.tocsr()).tocoo()
        order = np.argsort(_keys(pattern.row, pattern.col, D))
        self.prow, self.pcol = pattern.row[order], pattern.col[order]
        pkeys = _keys(self.prow, self.pcol, D)

        def where(r, c):
            k = _keys(r, c, D)
            i = np.searchsorted(pkeys, k)
            assert np.all(pkeys[i] == k)
            return i

        BtB = sp.tril(BtB.tocsr()).tocoo()
        self.btb_pos = jnp.asarray(where(BtB.row, BtB.col))
        self.btb_val = jnp.asarray(BtB.data, float)
        pos, src = [], []
        for c, o in zip(classes, self.offsets):
            for i in range(c.d):
                for j in range(i + 1):
                    g = o + np.arange(c.k) * c.d
                    pos.append(where(g + i, g + j))
                    src.append(np.full(c.k, len(src)))
        self.block_pos = jnp.asarray(np.concatenate(pos))
        self.block_src = jnp.asarray(np.concatenate(src))

        # "auto" = sparse: on the paper's datasets the supernodal factorization
        # was as fast as or faster than dense at every size (D = 40 ... 828).
        if solver not in ("auto", "sparse", "dense"):
            raise ValueError(f"solver must be auto, sparse or dense, not {solver!r}")
        solver = "sparse" if solver == "auto" else solver
        self.sym = None
        if solver == "sparse":
            import sparse_cholesky as sc
            full = pattern + sp.tril(pattern, -1).T
            self.sym = sc.analyze(full.tocsr(), ordering="best")
            self.to_sym = jnp.asarray(where(self.sym.a_rows, self.sym.a_cols))
        self.solver = solver

    # ------------------------------------------------------------------
    def _F_values(self, sigma, S_list):
        """Lower-triangular values of F (in pattern order) and log det Sigma_v."""
        entries, logdet = [], 0.0
        for c, S in zip(self.classes, S_list):
            Sinv = jax.scipy.linalg.solve_triangular(S, jnp.eye(c.d), lower=True)
            P = Sinv.T @ Sinv
            for i in range(c.d):
                for j in range(i + 1):
                    entries.append(P[i, j])
            logdet = logdet + c.k * 2.0 * jnp.sum(jnp.log(jnp.diag(S)))
        a = jnp.zeros(self.prow.size, dtype=jnp.result_type(sigma, float))
        a = a.at[self.btb_pos].add(self.btb_val / sigma**2)
        a = a.at[self.block_pos].add(jnp.stack(entries)[self.block_src])
        return a, logdet

    def _factor(self, a):
        if self.solver == "sparse":
            import sparse_cholesky as sc
            return sc.factorize(self.sym, a[self.to_sym])
        F = jnp.zeros((self.D, self.D), a.dtype).at[self.prow, self.pcol].set(a)
        F = F + jnp.tril(F, -1).T
        return jnp.linalg.cholesky(F)

    def _logdet_solve(self, L, x):
        if self.solver == "sparse":
            import sparse_cholesky as sc
            return sc.logdet(self.sym, L), sc.solve(self.sym, L, x)
        return (2 * jnp.sum(jnp.log(jnp.diag(L))),
                jax.scipy.linalg.cho_solve((L, True), x))

    def Bt(self, r):
        return jax.ops.segment_sum(self.B_vals * r[self.B_rows], self.B_cols,
                                   num_segments=self.D)

    def logp(self, r, sigma, S_list):
        """log N(r; 0, sigma^2 I + B Sigma_v B^T); S_list: scale_tril per class."""
        a, logdet_Sv = self._F_values(sigma, S_list)
        L = self._factor(a)
        x = self.Bt(r) / sigma**2
        logdet_F, Fx = self._logdet_solve(L, x)
        quad = r @ r / sigma**2 - x @ Fx
        return -0.5 * (self.N * jnp.log(2 * jnp.pi) + 2 * self.N * jnp.log(sigma)
                       + logdet_Sv + logdet_F + quad)

    def sample(self, key, r, sigma, S_list):
        """One exact draw of every class's (k, d) effects given r, sigma, S."""
        a, _ = self._F_values(sigma, S_list)
        L = self._factor(a)
        x = self.Bt(r) / sigma**2
        _, mean = self._logdet_solve(L, x)
        z = jax.random.normal(key, (self.D,), mean.dtype)
        if self.solver == "sparse":
            import sparse_cholesky as sc
            v = mean + sc.solve_Lt(self.sym, L, z)[self.sym.iperm]
        else:
            v = mean + jax.scipy.linalg.solve_triangular(L.T, z, lower=False)
        return [v[o:o + c.k * c.d].reshape(c.k, c.d) for c, o in zip(self.classes, self.offsets)]
