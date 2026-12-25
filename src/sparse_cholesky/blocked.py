"""Supernodal factorization on block storage.

The factor lives in one flat buffer in which every dense bucket of the
schedule owns a contiguous ``(S, W+M, W)`` region (see `SupernodeInfo`). The
dense step of a bucket therefore reads and writes its blocks with a *static
slice* / ``dynamic_update_slice`` instead of element-wise gathers and
scatters. Element-wise indexing remains only where it is inherent: reading
descendant rows and scattering update products into the target supernode.

Two derivative rules are provided for the same forward computation:

* ``ad="jvp"``: a `jax.custom_jvp` rule (the linearized schedule). Supports
  forward mode, reverse mode (by automatic transposition), and any order.
* ``ad="vjp"``: a hand-written reverse rule (`jax.custom_vjp`). For each
  supernode, in reverse level order,

      Ē  = L̄_E L_D⁻¹
      L̄_D ← tril(L̄_D − Ēᵀ L_E)
      G  = L_D⁻ᵀ Φ(L_Dᵀ L̄_D) L_D⁻¹          Φ = lower triangle, halved diagonal
      D̄  = tril(G + Gᵀ) − diag(G)          (gradient w.r.t. the lower triangle)

  and for each update C = X_m X_kᵀ subtracted into the target,
  X̄_m −= C̄ X_k, X̄_k −= C̄ᵀ X_m. It needs fewer ops than the transposed JVP.
  Reverse mode only (reverse-over-reverse works; forward mode does not).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .supernodal import SupernodeInfo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(buf, b):
    S, W, M = b.shape
    return lax.slice_in_dim(buf, b.off, b.off + b.size).reshape(S, W + M, W)


def _write(buf, b, blk):
    return lax.dynamic_update_slice_in_dim(buf, blk.reshape(-1), b.off, axis=0)


def _sym_lower(D):
    return jnp.tril(D) + jnp.swapaxes(jnp.tril(D, -1), -1, -2)


def _T(X):
    return jnp.swapaxes(X, -1, -2)


def _phi(X):
    """Lower triangle with halved diagonal (batched)."""
    return jnp.tril(X) - 0.5 * X * jnp.eye(X.shape[-1], dtype=X.dtype)


def _trsm(Lj, B, *, left, transpose):
    """Solve with lower-triangular Lj: left: op(Lj) X = B; right: X op(Lj) = B."""
    return lax.linalg.triangular_solve(Lj, B, left_side=left, lower=True,
                                       transpose_a=transpose)


def init_buffer(info: SupernodeInfo, a_to_buf, a):
    """Buffer holding A's lower triangle (and 1 on padded diagonals)."""
    buf = jnp.zeros(info.buf_size + 1, a.dtype).at[info.pad_one_idx].set(1.0)
    return buf.at[a_to_buf].add(a)


def csc_to_buffer(info: SupernodeInfo, L):
    """Block buffer from CSC values of L (used when solving with a CSC L)."""
    buf = jnp.zeros(info.buf_size + 1, L.dtype).at[info.pad_one_idx].set(1.0)
    return buf.at[info.csc_to_buf].add(L)


# ---------------------------------------------------------------------------
# Forward factorization
# ---------------------------------------------------------------------------

def _factor(info: SupernodeInfo, buf):
    for lev in info.levels:
        for u in lev.updates:
            C = jnp.einsum("pmw,pkw->pmk", buf[u.bxm_idx], buf[u.bxk_idx])
            buf = buf.at[u.btgt_idx].add(jnp.where(u.tgt_mask, -C, 0.0))
        for b in lev.dense:
            _, W, _ = b.shape
            blk = _block(buf, b)
            Lj = jnp.tril(lax.linalg.cholesky(_sym_lower(blk[:, :W]),
                                              symmetrize_input=False))
            Lb = _trsm(Lj, blk[:, W:], left=False, transpose=True)
            buf = _write(buf, b, jnp.concatenate([Lj, Lb], axis=1))
    return buf


# ---- ad="jvp" ------------------------------------------------------------

@partial(jax.custom_jvp, nondiff_argnums=(0,))
def factor_jvp(info: SupernodeInfo, buf):
    return _factor(info, buf)


@factor_jvp.defjvp
def _factor_jvp_rule(info, primals, tangents):
    (buf0,), (dv,) = primals, tangents
    L = factor_jvp(info, buf0)
    for lev in info.levels:
        for u in lev.updates:
            dC = (jnp.einsum("pmw,pkw->pmk", dv[u.bxm_idx], L[u.bxk_idx])
                  + jnp.einsum("pmw,pkw->pmk", L[u.bxm_idx], dv[u.bxk_idx]))
            dv = dv.at[u.btgt_idx].add(jnp.where(u.tgt_mask, -dC, 0.0))
        for b in lev.dense:
            _, W, _ = b.shape
            blk, dblk = _block(L, b), _block(dv, b)
            Lj, Lb = blk[:, :W], blk[:, W:]
            T = _trsm(Lj, _sym_lower(dblk[:, :W]), left=True, transpose=False)
            T = _trsm(Lj, T, left=False, transpose=True)
            dLj = Lj @ _phi(T)
            dLb = _trsm(Lj, dblk[:, W:] - Lb @ _T(dLj), left=False, transpose=True)
            dv = _write(dv, b, jnp.concatenate([dLj, dLb], axis=1))
    return L, dv


# ---- ad="vjp" ------------------------------------------------------------

@partial(jax.custom_vjp, nondiff_argnums=(0,))
def factor_vjp(info: SupernodeInfo, buf):
    return _factor(info, buf)


def _factor_vjp_fwd(info, buf):
    L = _factor(info, buf)
    return L, L


def _factor_vjp_bwd(info, L, g):
    for lev in reversed(info.levels):
        for b in lev.dense:
            _, W, _ = b.shape
            blk, gblk = _block(L, b), _block(g, b)
            Lj, Lb = blk[:, :W], blk[:, W:]
            Ebar = _trsm(Lj, gblk[:, W:], left=False, transpose=False)
            Ljbar = jnp.tril(gblk[:, :W] - _T(Ebar) @ Lb)
            P = _phi(_T(Lj) @ Ljbar)
            G = _trsm(Lj, _trsm(Lj, P, left=True, transpose=True),
                      left=False, transpose=False)
            Dbar = jnp.tril(G + _T(G)) - G * jnp.eye(W, dtype=G.dtype)
            g = _write(g, b, jnp.concatenate([Dbar, Ebar], axis=1))
        for u in lev.updates:
            Cbar = jnp.where(u.tgt_mask, g[u.btgt_idx], 0.0)
            Xm, Xk = L[u.bxm_idx], L[u.bxk_idx]
            g = g.at[u.bxm_idx].add(-jnp.einsum("pmk,pkw->pmw", Cbar, Xk))
            g = g.at[u.bxk_idx].add(-jnp.einsum("pmk,pmw->pkw", Cbar, Xm))
    return (g.at[-1].set(0.0),)


factor_vjp.defvjp(_factor_vjp_fwd, _factor_vjp_bwd)


# ---------------------------------------------------------------------------
# Triangular solves on block storage (differentiated by JAX autodiff)
# ---------------------------------------------------------------------------

def _pad1(x):
    return jnp.concatenate([x, jnp.zeros((1,) + x.shape[1:], x.dtype)])


def solve_L_blocks(info: SupernodeInfo, buf, B):
    """Solve L Y = B for B of shape (n, k), level by level, ascending."""
    Y = _pad1(B)                                   # row n is a dummy zero row
    for lev in info.levels:
        for b in lev.dense:
            _, W, _ = b.shape
            blk = _block(buf, b)
            yJ = _trsm(blk[:, :W], Y[b.j_rows], left=True, transpose=False)
            Y = Y.at[b.j_rows].add(jnp.where(b.pad_diag[..., None], 0.0, yJ - Y[b.j_rows]))
            Y = Y.at[b.e_rows].add(-jnp.einsum("smw,swk->smk", blk[:, W:], yJ))
            Y = Y.at[-1].set(0.0)
    return Y[:-1]


def solve_Lt_blocks(info: SupernodeInfo, buf, Y):
    """Solve L^T X = Y for Y of shape (n, k), level by level, descending."""
    X = _pad1(Y)
    for lev in reversed(info.levels):
        for b in lev.dense:
            _, W, _ = b.shape
            blk = _block(buf, b)
            rhs = X[b.j_rows] - jnp.einsum("smw,smk->swk", blk[:, W:], X[b.e_rows])
            xJ = _trsm(blk[:, :W], rhs, left=True, transpose=True)
            X = X.at[b.j_rows].add(jnp.where(b.pad_diag[..., None], 0.0, xJ - X[b.j_rows]))
    return X[:-1]
