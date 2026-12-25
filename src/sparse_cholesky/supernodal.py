"""Supernodal sparse Cholesky: dense-block kernels on a static schedule.

A *supernode* is a run of consecutive columns J = [f, l) of L that share the
same sparsity pattern below the diagonal block (column j has pattern
{j} ∪ pattern(j+1), and parent(j) = j+1). Its entries form a dense
trapezoid

        [ D ]   w x w   lower-triangular diagonal block (rows J)
        [ E ]   m x w   dense block below it            (rows R \\ J)

so the factorization can be written with dense matmul / Cholesky /
triangular-solve, which map onto BLAS-3 / tensor cores instead of scalar
gathers.

Schedule (left-looking, per level of the *supernodal* elimination tree)
-----------------------------------------------------------------------
1. Updates: for every descendant supernode d whose rows hit J_s,
       C = X_m X_k^T,   X_m = L_d[rows >= f_s, :],  X_k = L_d[rows in J_s, :]
   scatter-subtracted into supernode s.
2. Dense step for every supernode s at this level:
       D <- chol(D),    E <- E D^{-T}

Static shapes: supernodes / update pairs of one level have different
sizes, so they are *bucketed* and padded (`bucketize`): fine seed buckets
are greedily merged while the padded work a merge adds is below the modelled
fixed cost of one extra batch (`bucket_cost`).
Each bucket becomes one batched einsum / cholesky / triangular_solve. Padded
gathers read a dummy zero slot appended to the value array (index nnz_L);
padded writes are masked out.

This module builds the static schedule and the block layout; the numeric
kernels that run on it are in `blocked.py`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import numpy as np


# ---------------------------------------------------------------------------
# Static data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UpdateBatch:
    """P padded update pairs (d -> s): C = Xm @ Xk^T, v[tgt] -= C * mask."""
    xm_idx: np.ndarray    # (P, M, W)  rows of L_d at/after f_s
    xk_idx: np.ndarray    # (P, K, W)  rows of L_d inside J_s
    tgt_idx: np.ndarray   # (P, M, K)
    tgt_mask: np.ndarray  # (P, M, K)  bool
    # the same indices, into the block-layout buffer (see SupernodeInfo)
    bxm_idx: np.ndarray = None
    bxk_idx: np.ndarray = None
    btgt_idx: np.ndarray = None


@dataclass(frozen=True)
class DenseBatch:
    """S padded supernodes: D (W x W, lower) and E (M x W)."""
    d_idx: np.ndarray     # (S, W, W)
    d_mask: np.ndarray    # (S, W, W) bool, real lower-triangular entries
    pad_diag: np.ndarray  # (S, W)    bool, padded diagonal (set to 1)
    e_idx: np.ndarray     # (S, M, W)
    e_mask: np.ndarray    # (S, M, W) bool
    j_rows: np.ndarray    # (S, W) row numbers of J_s   (padding -> n)
    e_rows: np.ndarray    # (S, M) row numbers below J_s (padding -> n)
    off: int = 0          # offset of this bucket's (S, W+M, W) region in the buffer

    @property
    def shape(self):
        S, W, _ = self.d_idx.shape
        return S, W, self.e_idx.shape[1]

    @property
    def size(self):
        S, W, M = self.shape
        return S * (W + M) * W


@dataclass(frozen=True)
class SnLevel:
    updates: tuple[UpdateBatch, ...]
    dense: tuple[DenseBatch, ...]


@dataclass(frozen=True, eq=False)
class SupernodeInfo:
    sn_ptr: np.ndarray            # supernode s = columns [sn_ptr[s], sn_ptr[s+1])
    sn_parent: np.ndarray
    levels: tuple[SnLevel, ...]
    padded_flops: int             # work actually executed (incl. padding)
    true_flops: int
    # Block layout: every dense bucket owns a contiguous (S, W+M, W) region
    # of one flat buffer (row-major; rows 0..W-1 = D, rows W.. = E). Padded
    # diagonal entries hold 1, everything else padded holds 0, and slot
    # `buf_size` is a dummy zero used by padded gathers / masked scatters.
    buf_size: int = 0
    csc_to_buf: np.ndarray = None  # CSC position -> buffer position
    pad_one_idx: np.ndarray = None # buffer positions of padded diagonals

    @property
    def n_supernodes(self) -> int:
        return int(self.sn_ptr.size - 1)

    @property
    def n_levels(self) -> int:
        return len(self.levels)


# ---------------------------------------------------------------------------
# Symbolic construction
# ---------------------------------------------------------------------------

def round_size(x: int, bits: int) -> int:
    """Round x up to the nearest integer with at most `bits` significant
    binary digits. bits=1 gives powers of two (up to 2x padding per
    dimension); bits=b bounds the per-dimension padding by 1 + 2^-(b-1)
    (bits=3: at most 25%). Sizes <= 2^bits are kept exactly."""
    x = int(x)
    if x <= (1 << bits):
        return max(x, 1)
    e = x.bit_length() - bits
    return ((x + (1 << e) - 1) >> e) << e


def find_supernodes(parent, col_rows, max_width: int | None = None) -> np.ndarray:
    """Fundamental supernode partition (requires a postordered etree)."""
    n = len(col_rows)
    if n == 0:
        return np.zeros(1, np.int64)
    cc = np.array([c.size for c in col_rows])
    ptr = [0]
    for j in range(1, n):
        width = j - ptr[-1]
        merge = parent[j - 1] == j and cc[j - 1] == cc[j] + 1
        if not merge or (max_width is not None and width >= max_width):
            ptr.append(j)
    ptr.append(n)
    return np.asarray(ptr, dtype=np.int64)


def relax_supernodes(parent, col_rows, relax=((4, 1.0), (16, 0.8), (48, 0.1),
                                              (np.inf, 0.05))):
    """Relaxed supernode amalgamation (in the spirit of Ashcraft & Grimes /
    CHOLMOD).

    Starting from fundamental supernodes, a child is merged into its parent
    when it immediately precedes it in the (postordered) column order and the
    merged block would contain at most a fraction `z` of explicit zeros, where
    `z` depends on the merged width via the `relax` table ((width, z), ...).

    Returns the *enlarged* column patterns (sorted, diagonal first). Explicit
    zeros are ordinary structural entries of L afterwards: they stay exactly 0
    in the factor, but let wider dense blocks be used.
    """
    n = len(col_rows)
    if n == 0:
        return col_rows
    sn_ptr = find_supernodes(parent, col_rows)
    ns = sn_ptr.size - 1
    sn_of = np.repeat(np.arange(ns), np.diff(sn_ptr))
    sn_parent = np.array([sn_of[parent[sn_ptr[s + 1] - 1]]
                          if parent[sn_ptr[s + 1] - 1] != -1 else -1
                          for s in range(ns)])
    true_nnz = np.array([sum(col_rows[j].size for j in range(sn_ptr[s], sn_ptr[s + 1]))
                         for s in range(ns)])

    # group: [first_col, last_col_excl, below_rows (m), true_nnz, rep]
    stack: list[list] = []
    for p in range(ns):
        f, l = sn_ptr[p], sn_ptr[p + 1]
        g = [f, l, col_rows[f].size - (l - f), true_nnz[p], p]
        while stack:
            c = stack[-1]
            if sn_parent[c[4]] != g[4] or c[1] != g[0]:
                break
            w = g[1] - c[0]
            total = w * (w + 1) // 2 + w * g[2]
            zeros = 1.0 - (c[3] + g[3]) / total
            z_max = next(z for wmax, z in relax if w <= wmax)
            if zeros > z_max:
                break
            stack.pop()
            g = [c[0], g[1], g[2], c[3] + g[3], g[4]]
        stack.append(g)

    new_rows = list(col_rows)
    for f, l, _, _, rep in stack:
        if l - f == sn_ptr[rep + 1] - sn_ptr[rep]:
            continue                                   # not merged
        top = sn_ptr[rep]                              # parent's first column
        R = np.concatenate([np.arange(f, l), col_rows[top][l - top:]])
        for j in range(f, l):
            new_rows[j] = R[j - f:]
    return new_rows


def _update_cost(S):
    """Cost model of one padded update item of shape (M, K, W): matmul flops
    plus gathered / scattered elements."""
    M, K, W = S[..., 0], S[..., 1], S[..., 2]
    return M * K * W + M * K + M * W + K * W


def _dense_cost(S):
    """Cost model of one padded dense item of shape (W, M)."""
    W, M = S[..., 0], S[..., 1]
    return W**3 / 3 + M * W * W + W * W + M * W


def bucketize(dims: np.ndarray, cost_fn, bucket_cost: float, bits: int = 4):
    """Group items with exact shapes `dims` (N, D) into padded batches.

    1. Seed buckets by rounding every dimension to `bits` significant bits.
    2. Greedily merge the pair of buckets whose merge adds the least padded
       cost, while that increase is below `bucket_cost` (the modelled fixed
       overhead -- kernel launch, compile time -- of one extra batch).

    A bucket's shape is the elementwise max of its items' exact shapes.
    Returns a list of (shape, item_indices).
    """
    N = dims.shape[0]
    if N == 0:
        return []
    keys = defaultdict(list)
    for i, d in enumerate(dims):
        keys[tuple(round_size(x, bits) for x in d)].append(i)
    members = list(keys.values())
    S = np.array([dims[m].max(axis=0) for m in members], dtype=np.float64)
    cnt = np.array([len(m) for m in members], dtype=np.float64)
    B = len(members)
    if B > 1 and bucket_cost > 0:
        cost = cnt * cost_fn(S)
        Smax = np.maximum(S[:, None, :], S[None, :, :])
        delta = (cnt[:, None] + cnt[None, :]) * cost_fn(Smax) - cost[:, None] - cost[None, :]
        np.fill_diagonal(delta, np.inf)
        alive = np.ones(B, bool)
        while True:
            flat = int(np.argmin(delta))
            i, j = divmod(flat, B)
            if not delta[i, j] < bucket_cost:
                break
            # merge j into i
            S[i] = np.maximum(S[i], S[j])
            cnt[i] += cnt[j]
            members[i] = members[i] + members[j]
            alive[j] = False
            delta[j, :] = delta[:, j] = np.inf
            cost[i] = cnt[i] * cost_fn(S[i])
            row = (cnt[i] + cnt) * cost_fn(np.maximum(S[i][None, :], S)) - cost[i] - cost
            row[~alive] = np.inf
            row[i] = np.inf
            delta[i, :] = delta[:, i] = row
        members = [m for m, a in zip(members, alive) if a]
        S = S[alive]
    return [(tuple(int(x) for x in sh), m) for sh, m in zip(S, members)]


def build_schedule(parent, col_rows, row_struct, L_indptr,
                   max_width: int | None = None,
                   bucket_cost: float = 5e4) -> SupernodeInfo:
    n = len(col_rows)
    nnz = int(L_indptr[-1])
    DUMMY = nnz
    sn_ptr = find_supernodes(parent, col_rows, max_width)
    ns = sn_ptr.size - 1
    sn_of = np.repeat(np.arange(ns), np.diff(sn_ptr))
    rows = [col_rows[sn_ptr[s]] for s in range(ns)]          # R_s
    width = np.diff(sn_ptr)

    sn_parent = np.full(ns, -1, dtype=np.int64)
    for s in range(ns):
        p = parent[sn_ptr[s + 1] - 1]
        if p != -1:
            sn_parent[s] = sn_of[p]
    height = np.zeros(ns, dtype=np.int64)
    for s in range(ns):                                       # children < parent
        if sn_parent[s] != -1:
            height[sn_parent[s]] = max(height[sn_parent[s]], height[s] + 1)

    def colpos(c, rowpos):
        """Flat position of the entry at row index `rowpos` (into R of c's
        supernode) of column c."""
        s = sn_of[c]
        return L_indptr[c] + rowpos - (c - sn_ptr[s])

    true_flops = 0
    padded_flops = 0
    levels = []
    for h in range(int(height.max()) + 1 if ns else 0):
        sns = np.flatnonzero(height == h)
        upd_items, upd_dims, den_items, den_dims = [], [], [], []

        for s in sns:
            f, l, w = sn_ptr[s], sn_ptr[s + 1], width[s]
            Rs = rows[s]
            m_s = Rs.size - w

            # ---- dense step
            b = np.arange(w)
            a = np.arange(w)
            d_idx = np.where(a[:, None] >= b[None, :],
                             colpos(f + b[None, :], a[:, None]), DUMMY)
            e_idx = colpos(f + b[None, :], (w + np.arange(m_s))[:, None])
            den_items.append((d_idx, e_idx, w, m_s, Rs))
            den_dims.append((w, m_s))
            true_flops += w**3 // 3 + m_s * w * w

            # ---- updates from descendants
            desc = set()
            for j in range(f, l):
                for k in row_struct[j]:
                    if sn_of[k] != s:
                        desc.add(int(sn_of[k]))
            for d in sorted(desc):
                Rd, fd, wd = rows[d], sn_ptr[d], width[d]
                p0 = np.searchsorted(Rd, f)
                p1 = np.searchsorted(Rd, l)
                m, k = Rd.size - p0, p1 - p0
                c = np.arange(wd)
                xm = colpos(fd + c[None, :], (p0 + np.arange(m))[:, None])
                xk = xm[:k]
                rr = Rd[p0:]                                  # target rows
                jj = rr[:k]                                   # target cols
                rpos = np.searchsorted(Rs, rr)                # row index in R_s
                valid = rr[:, None] >= jj[None, :]
                tgt = L_indptr[jj][None, :] + rpos[:, None] - (jj - f)[None, :]
                tgt = np.where(valid, tgt, DUMMY)
                upd_items.append((xm, xk, tgt, valid))
                upd_dims.append((m, k, wd))
                true_flops += m * k * wd

        updates = []
        for (M, K, W), idx in bucketize(np.array(upd_dims).reshape(-1, 3),
                                        _update_cost, bucket_cost):
            items = [upd_items[i] for i in idx]
            P = len(items)
            xm_idx = np.full((P, M, W), DUMMY, np.int64)
            xk_idx = np.full((P, K, W), DUMMY, np.int64)
            tgt_idx = np.full((P, M, K), DUMMY, np.int64)
            tgt_mask = np.zeros((P, M, K), bool)
            for i, (xm, xk, tgt, valid) in enumerate(items):
                xm_idx[i, :xm.shape[0], :xm.shape[1]] = xm
                xk_idx[i, :xk.shape[0], :xk.shape[1]] = xk
                tgt_idx[i, :tgt.shape[0], :tgt.shape[1]] = tgt
                tgt_mask[i, :valid.shape[0], :valid.shape[1]] = valid
            padded_flops += P * M * K * W
            updates.append(UpdateBatch(xm_idx.astype(np.int32), xk_idx.astype(np.int32),
                                       tgt_idx.astype(np.int32), tgt_mask))

        dense = []
        for (W, M), idx in bucketize(np.array(den_dims).reshape(-1, 2),
                                     _dense_cost, bucket_cost):
            items = [den_items[i] for i in idx]
            S = len(items)
            d_idx = np.full((S, W, W), DUMMY, np.int64)
            e_idx = np.full((S, M, W), DUMMY, np.int64)
            pad_diag = np.ones((S, W), bool)
            j_rows = np.full((S, W), n, np.int64)
            e_rows = np.full((S, M), n, np.int64)
            for i, (di, ei, w, m_s, Rs) in enumerate(items):
                d_idx[i, :w, :w] = di
                e_idx[i, :m_s, :w] = ei
                pad_diag[i, :w] = False
                j_rows[i, :w] = Rs[:w]
                e_rows[i, :m_s] = Rs[w:]
            padded_flops += S * (W**3 // 3 + M * W * W)
            dense.append(DenseBatch(d_idx.astype(np.int32), d_idx != DUMMY, pad_diag,
                                    e_idx.astype(np.int32), e_idx != DUMMY,
                                    j_rows.astype(np.int32), e_rows.astype(np.int32)))
        levels.append(SnLevel(tuple(updates), tuple(dense)))

    # ---- block layout
    off = 0
    csc_to_buf = np.full(nnz, -1, np.int64)
    pad_one = []
    new_levels = []
    for lev in levels:
        dense = []
        for b in lev.dense:
            S, W, M = b.shape
            blk = np.concatenate([b.d_idx, b.e_idx], axis=1).astype(np.int64)
            pos = off + np.arange(S * (W + M) * W).reshape(S, W + M, W)
            valid = blk != DUMMY
            csc_to_buf[blk[valid]] = pos[valid]
            si, ci = np.nonzero(b.pad_diag)
            pad_one.append(pos[si, ci, ci])
            dense.append(replace(b, off=off))
            off += S * (W + M) * W
        new_levels.append(SnLevel(lev.updates, tuple(dense)))
    assert (csc_to_buf >= 0).all(), "every entry of L must live in a block"
    ext = np.concatenate([csc_to_buf, [off]]).astype(np.int32)   # DUMMY -> off
    levels = [SnLevel(tuple(replace(u, bxm_idx=ext[u.xm_idx], bxk_idx=ext[u.xk_idx],
                                    btgt_idx=ext[u.tgt_idx]) for u in lev.updates),
                      lev.dense) for lev in new_levels]

    return SupernodeInfo(sn_ptr=sn_ptr, sn_parent=sn_parent, levels=tuple(levels),
                         padded_flops=int(padded_flops), true_flops=int(true_flops),
                         buf_size=int(off), csc_to_buf=csc_to_buf.astype(np.int32),
                         pad_one_idx=(np.concatenate(pad_one) if pad_one
                                      else np.zeros(0)).astype(np.int32))
