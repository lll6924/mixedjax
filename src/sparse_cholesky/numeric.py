"""Numeric (JAX) part: differentiable sparse Cholesky, solves and log-det.

The factorization is a level-scheduled left-looking Cholesky over a fixed
sparsity pattern. Each level does three vectorized steps on the flat value
array ``v`` of L (CSC order):

    1. v[tgt] -= v[s1] * v[s2]          (updates from finished descendants)
    2. v[diag] = sqrt(v[diag])
    3. v[off]  = v[off] / v[off_diag]

Differentiation
---------------
``cholesky`` carries a `jax.custom_jvp` rule: the tangent dL is obtained by
running the *linearized* level schedule (with L fixed),

    1. dv[tgt] -= dv[s1] * L[s2] + L[s1] * dv[s2]
    2. dv[diag] = dv[diag] / (2 L[diag])
    3. dv[off]  = (dv[off] - L[off] * dv[off_diag]) / L[off_diag]

which is linear in dv and built only from gathers, scatter-adds and
elementwise products. JAX transposes it automatically, so reverse mode
(`jax.grad`) costs one extra sweep and O(nnz(L)) memory, independent of
the number of levels, and never forms a dense matrix. Because the rule calls
`cholesky` itself, higher-order derivatives also work.

The default supernodal path lives in `blocked.py` (block storage, two
derivative rules); this module holds the column-level reference kernel and
the public API.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

import numpy as np

from . import blocked
from .symbolic import Symbolic


# ---------------------------------------------------------------------------
# Factor object (block storage)
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
class Factor:
    """A sparse Cholesky factor in supernodal block storage.

    Returned by `factorize`. It is a pytree (its only leaf is the value
    buffer), so it can be passed through `jit`, `vmap` and `grad`. Pass it to
    `solve`, `solve_L`, `solve_Lt`, `logdet`, ... directly: that avoids any
    conversion. ``F.values`` gives L's values in CSC order (as `cholesky`
    returns them) and ``F.to_dense()`` the dense factor.
    """

    def __init__(self, sym: Symbolic, buf: jax.Array):
        self.sym = sym
        self.buf = buf

    def tree_flatten(self):
        return (self.buf,), self.sym

    @classmethod
    def tree_unflatten(cls, sym, leaves):
        return cls(sym, leaves[0])

    @property
    def dtype(self):
        return self.buf.dtype

    @property
    def values(self) -> jax.Array:
        return self.buf[..., self.sym.supernodes.csc_to_buf]

    def to_dense(self) -> jax.Array:
        return self.sym.L_to_dense(self.values)

    def diag(self) -> jax.Array:
        return self.buf[..., _diag_buf(self.sym)]

    def __repr__(self):
        return f"Factor({self.sym!r}, buffer={self.buf.shape})"


def _diag_buf(sym: Symbolic) -> np.ndarray:
    return sym.supernodes.csc_to_buf[sym.L_indptr[:-1]]


def _buffer(sym: Symbolic, L) -> jax.Array:
    """Block buffer for either a Factor or CSC values."""
    if isinstance(L, Factor):
        return L.buf
    return blocked.csc_to_buffer(sym.supernodes, L)


def factorize(sym: Symbolic, a_values: jax.Array, ad: str = "vjp") -> Factor:
    """Supernodal sparse Cholesky factorization in block storage (fast path).

    Parameters
    ----------
    sym, a_values : as for `cholesky`.
    ad : "vjp" (default) | "jvp"
        Derivative rule. "vjp" is a hand-written reverse rule: fastest
        `jax.grad`, also supports reverse-over-reverse, but NOT forward mode
        (`jax.jvp`, `jax.jacfwd`, `jax.hessian`). "jvp" supports every mode and
        order; its reverse mode comes from automatic transposition and is
        somewhat slower.
    """
    a_values = jnp.asarray(a_values)
    info = sym.supernodes
    a_to_buf = info.csc_to_buf[sym.a_to_L]
    buf0 = blocked.init_buffer(info, a_to_buf, a_values)
    if ad == "vjp":
        buf = blocked.factor_vjp(info, buf0)
    elif ad == "jvp":
        buf = blocked.factor_jvp(info, buf0)
    else:
        raise ValueError(f"unknown ad mode {ad!r}; use 'vjp' or 'jvp'")
    return Factor(sym, buf)


def _set(x, idx, vals):
    """x.at[idx].set(vals) for unique idx, written as gather + scatter-add so
    it is trivially linear/transposable when used on tangents."""
    return x.at[idx].add(vals - x[idx])


def _bcast(x, b):
    """Reshape a length-m vector so it broadcasts against b[idx] (m, ...)."""
    return x.reshape(x.shape + (1,) * (b.ndim - 1))


# ---------------------------------------------------------------------------
# Factorization
# ---------------------------------------------------------------------------

@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _factor(sym: Symbolic, v: jax.Array) -> jax.Array:
    for lev in sym.levels:
        if lev.upd_tgt.size:
            v = v.at[lev.upd_tgt].add(-v[lev.upd_s1] * v[lev.upd_s2])
        v = v.at[lev.diag_idx].set(jnp.sqrt(v[lev.diag_idx]))
        if lev.off_idx.size:
            v = v.at[lev.off_idx].set(v[lev.off_idx] / v[lev.off_diag])
    return v


@_factor.defjvp
def _factor_jvp(sym, primals, tangents):
    (v0,), (dv,) = primals, tangents
    L = _factor(sym, v0)
    for lev in sym.levels:
        if lev.upd_tgt.size:
            dv = dv.at[lev.upd_tgt].add(
                -(dv[lev.upd_s1] * L[lev.upd_s2] + L[lev.upd_s1] * dv[lev.upd_s2])
            )
        dv = _set(dv, lev.diag_idx, dv[lev.diag_idx] / (2.0 * L[lev.diag_idx]))
        if lev.off_idx.size:
            dv = _set(
                dv, lev.off_idx,
                (dv[lev.off_idx] - L[lev.off_idx] * dv[lev.off_diag]) / L[lev.off_diag],
            )
    return L, dv


def cholesky(sym: Symbolic, a_values: jax.Array, method: str = "supernodal") -> jax.Array:
    """Sparse Cholesky factor of the matrix whose lower triangle is `a_values`.

    Parameters
    ----------
    sym : Symbolic
        Output of `analyze` (static).
    a_values : (nnz_A,) array
        Values of the lower triangle of A, in the order of
        ``(sym.a_rows, sym.a_cols)`` -- see `Symbolic.lower_values`.
        Derivatives are taken w.r.t. these entries treated as independent
        parameters (A[i, j] and A[j, i] share one parameter).
    method : "supernodal" (default) | "column"
        "supernodal" uses batched dense-block kernels (matmul / cholesky /
        triangular solve) per supernode, with the forward-and-reverse "jvp"
        rule; "column" is the scalar reference kernel. Both return identical
        values and derivatives.

    Returns
    -------
    (nnz_L,) array of L's values in CSC order, with
    ``A[perm][:, perm] = L @ L.T`` (see `Symbolic.L_to_dense`). For the fastest
    gradients use `factorize`, which returns a `Factor` in block storage.
    """
    a_values = jnp.asarray(a_values)
    if method == "supernodal":
        return factorize(sym, a_values, ad="jvp").values
    if method == "column":
        v0 = jnp.zeros(sym.nnz_L, a_values.dtype).at[sym.a_to_L].add(a_values)
        return _factor(sym, v0)
    raise ValueError(f"unknown method {method!r}")


# ---------------------------------------------------------------------------
# Triangular solves, log-determinant
# ---------------------------------------------------------------------------
# These are written in plain JAX ops (same level schedules as the factor) and
# differentiated by JAX directly w.r.t. both L and b.

def _as_2d(b, dtype):
    b = jnp.asarray(b, dtype=dtype)
    return (b[:, None], True) if b.ndim == 1 else (b, False)


def solve_L(sym: Symbolic, L, b: jax.Array,
            method: str = "supernodal") -> jax.Array:
    """Solve L y = b (permuted space). b has shape (n,) or (n, k).
    L is a `Factor` or CSC values; `method` only matters for CSC values."""
    if isinstance(L, Factor) or method == "supernodal":
        B, vec = _as_2d(b, L.dtype)
        Y = blocked.solve_L_blocks(sym.supernodes, _buffer(sym, L), B)
        return Y[:, 0] if vec else Y
    y = jnp.asarray(b, dtype=L.dtype)
    for lev in sym.levels:
        y = _set(y, lev.cols, y[lev.cols] / _bcast(L[lev.diag_idx], y))
        if lev.off_idx.size:
            y = y.at[lev.off_row].add(-_bcast(L[lev.off_idx], y) * y[lev.off_col])
    return y


def solve_Lt(sym: Symbolic, L, y: jax.Array,
             method: str = "supernodal") -> jax.Array:
    """Solve L^T x = y (permuted space). y has shape (n,) or (n, k).
    L is a `Factor` or CSC values; `method` only matters for CSC values."""
    if isinstance(L, Factor) or method == "supernodal":
        Y, vec = _as_2d(y, L.dtype)
        X = blocked.solve_Lt_blocks(sym.supernodes, _buffer(sym, L), Y)
        return X[:, 0] if vec else X
    x = jnp.asarray(y, dtype=L.dtype)
    for lev in reversed(sym.levels):
        acc = x[lev.cols]
        if lev.off_idx.size:
            contrib = _bcast(L[lev.off_idx], x) * x[lev.off_row]
            # segment-sum contributions into the level's own columns
            s = jnp.zeros_like(x).at[lev.off_col].add(contrib)
            acc = acc - s[lev.cols]
        x = _set(x, lev.cols, acc / _bcast(L[lev.diag_idx], x))
    return x


def solve(sym: Symbolic, L, b: jax.Array,
          method: str = "supernodal") -> jax.Array:
    """Solve A x = b in the ORIGINAL ordering, given L = factorize(sym, a)
    (a `Factor`) or L = cholesky(sym, a) (CSC values)."""
    b = jnp.asarray(b, dtype=L.dtype)
    if isinstance(L, Factor) or method == "supernodal":
        buf = _buffer(sym, L)                 # convert CSC -> blocks only once
        B, vec = _as_2d(b[sym.perm], L.dtype)
        Z = blocked.solve_Lt_blocks(sym.supernodes, buf,
                                    blocked.solve_L_blocks(sym.supernodes, buf, B))
        z = Z[:, 0] if vec else Z
    else:
        z = solve_Lt(sym, L, solve_L(sym, L, b[sym.perm], method), method)
    return z[sym.iperm]


def diag_L(sym: Symbolic, L) -> jax.Array:
    """Diagonal of L (permuted space)."""
    if isinstance(L, Factor):
        return L.diag()
    return L[sym.L_indptr[:-1]]


def logdet(sym: Symbolic, L) -> jax.Array:
    """log det A = 2 * sum(log diag L)."""
    return 2.0 * jnp.sum(jnp.log(diag_L(sym, L)))


# ---------------------------------------------------------------------------
# Failure detection
# ---------------------------------------------------------------------------
# A matrix that is not positive definite produces sqrt(negative) = NaN at
# some pivot; the NaN then spreads to every ancestor column. Both helpers
# below are jit-compatible (they return arrays rather than raising).

def is_positive_definite(sym: Symbolic, L) -> jax.Array:
    """True iff the factorization succeeded (all pivots finite and > 0)."""
    vals = L.buf if isinstance(L, Factor) else L
    return jnp.all(jnp.isfinite(vals)) & jnp.all(diag_L(sym, L) > 0)


def failed_pivot(sym: Symbolic, L) -> jax.Array:
    """Index (in the ORIGINAL ordering) of the first failed pivot, in
    elimination order, or -1 if the factorization succeeded.

    Guarantee (similar to CHOLMOD's `L->minor`): with j = sym.iperm[k], the
    leading j x j principal submatrix of A[perm][:, perm] is positive
    definite. With method="column", j is exactly the failing pivot. With
    method="supernodal", XLA's dense Cholesky reports failure for a whole
    block, so j may be the first column of the supernode that contains the
    failing pivot."""
    d = diag_L(sym, L)
    bad = ~(jnp.isfinite(d) & (d > 0))
    j = jnp.argmax(bad)                      # first bad column (permuted)
    return jnp.where(bad.any(), jnp.asarray(sym.perm)[j], -1)


def check_factor(sym: Symbolic, L):
    """Return L unchanged, or raise ValueError (outside jit) if the matrix was
    not positive definite."""
    k = int(failed_pivot(sym, L))
    if k >= 0:
        raise ValueError(f"matrix is not positive definite: pivot for row/column "
                         f"{k} (original ordering) is not positive")
    return L
