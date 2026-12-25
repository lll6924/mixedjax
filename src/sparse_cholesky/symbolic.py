"""Symbolic analysis for sparse Cholesky factorization.

Everything in this module runs once, on the host, in NumPy. It depends only on
the *sparsity pattern* of A, never on its values, so its output can be treated
as static by JAX: the numeric factorization is then a fixed sequence of
gathers / scatters that `jax.jit` compiles and `jax.grad` differentiates.

Pipeline
--------
1. Fill-reducing ordering           P            (A_p = P A P^T)
2. Elimination tree                 parent[j]
3. Row / column structure of L      pattern of L (includes fill-in)
4. Level schedule                   columns with equal etree height are
                                    independent and are processed together
5. Update lists                     for every level, the flat index triples
                                    (target, src1, src2) of
                                    L[i,j] -= L[i,k] * L[j,k]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

from .supernodal import SupernodeInfo, build_schedule, relax_supernodes


@dataclass(frozen=True)
class Level:
    """Static index arrays describing one level of the elimination tree.

    All indices point into the flat value array of L (CSC order), except
    ``cols``, ``off_row`` and ``off_col`` which are row/column numbers.
    """

    cols: np.ndarray       # columns eliminated at this level
    diag_idx: np.ndarray   # position of L[j, j] for j in cols
    off_idx: np.ndarray    # positions of strictly-lower entries of these cols
    off_diag: np.ndarray   # position of the diagonal of the same column
    off_row: np.ndarray    # row number of each off-diagonal entry
    off_col: np.ndarray    # column number of each off-diagonal entry
    upd_tgt: np.ndarray    # L[tgt] -= L[s1] * L[s2]
    upd_s1: np.ndarray
    upd_s2: np.ndarray


@dataclass(frozen=True, eq=False)
class Symbolic:
    """Result of symbolic analysis. Hashable by identity, so it can be used as
    a static argument / pytree aux-data under `jax.jit`."""

    n: int
    perm: np.ndarray        # A_p = A[perm][:, perm]
    iperm: np.ndarray
    a_rows: np.ndarray      # lower-triangular pattern of the ORIGINAL A
    a_cols: np.ndarray      # (a_rows >= a_cols), the order of `a_values`
    a_to_L: np.ndarray      # position in L of each A entry (after permuting)
    L_indptr: np.ndarray    # CSC pattern of L (permuted space), diag first
    L_indices: np.ndarray
    parent: np.ndarray      # elimination tree (postordered)
    levels: tuple[Level, ...] = field(repr=False)
    supernodes: SupernodeInfo = field(repr=False, default=None)

    # ------------------------------------------------------------------ info
    @property
    def nnz_A(self) -> int:
        return int(self.a_rows.size)

    @property
    def nnz_L(self) -> int:
        return int(self.L_indices.size)

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    def __repr__(self) -> str:
        sn = self.supernodes
        return (f"Symbolic(n={self.n}, nnz(tril A)={self.nnz_A}, "
                f"nnz(L)={self.nnz_L}, levels={self.n_levels}, "
                f"supernodes={sn.n_supernodes}, sn_levels={sn.n_levels})")

    # --------------------------------------------------------------- helpers
    def lower_values(self, A) -> np.ndarray:
        """Extract the values of A (dense or scipy.sparse) on the stored
        lower-triangular pattern, in the order expected by `cholesky`."""
        if sp.issparse(A):
            A = sp.csr_matrix(A)
            return np.asarray(A[self.a_rows, self.a_cols]).ravel()
        A = np.asarray(A)
        return A[self.a_rows, self.a_cols]

    def A_to_dense(self, a_values):
        """Symmetric dense A (original ordering) from lower-triangular values."""
        import jax.numpy as jnp

        M = jnp.zeros((self.n, self.n), dtype=a_values.dtype)
        M = M.at[self.a_rows, self.a_cols].set(a_values)
        off = self.a_rows != self.a_cols
        return M.at[self.a_cols[off], self.a_rows[off]].set(a_values[off])

    def L_to_dense(self, L_values):
        """Dense lower-triangular factor (permuted space: A_p = L L^T)."""
        import jax.numpy as jnp

        cols = np.repeat(np.arange(self.n), np.diff(self.L_indptr))
        M = jnp.zeros((self.n, self.n), dtype=L_values.dtype)
        return M.at[self.L_indices, cols].set(L_values)


# Symbolic carries no array leaves: it is pure static metadata.
jax.tree_util.register_pytree_node(
    Symbolic, lambda s: ((), s), lambda s, _: s
)


# ---------------------------------------------------------------------------
# Graph algorithms
# ---------------------------------------------------------------------------

def _etree(upper: sp.csc_matrix) -> np.ndarray:
    """Elimination tree (Liu's algorithm with path compression).

    `upper` is the upper triangle of the symmetric matrix in CSC form, i.e.
    column k holds row indices i <= k.
    """
    n = upper.shape[0]
    parent = np.full(n, -1, dtype=np.int64)
    ancestor = np.full(n, -1, dtype=np.int64)
    indptr, indices = upper.indptr, upper.indices
    for k in range(n):
        for p in range(indptr[k], indptr[k + 1]):
            i = indices[p]
            while i != -1 and i < k:
                inext = ancestor[i]
                ancestor[i] = k
                if inext == -1:
                    parent[i] = k
                i = inext
    return parent


def _row_structures(lower_csr: sp.csr_matrix, parent: np.ndarray):
    """Row k of L = union of etree paths from each i (A[k,i] != 0, i<k) to k."""
    n = lower_csr.shape[0]
    mark = np.full(n, -1, dtype=np.int64)
    rows = []
    indptr, indices = lower_csr.indptr, lower_csr.indices
    for k in range(n):
        mark[k] = k
        s = []
        for p in range(indptr[k], indptr[k + 1]):
            i = indices[p]
            while i < k and mark[i] != k:
                s.append(i)
                mark[i] = k
                i = parent[i]
        s.sort()
        rows.append(np.asarray(s, dtype=np.int64))
    return rows


def _nested_dissection(adj: sp.csr_matrix, min_size: int = 16,
                       balance: float = 0.49) -> np.ndarray:
    """Nested dissection by BFS level-set separators.

    For each connected subgraph:

    1. BFS from a pseudo-peripheral node gives level sets; each level is a
       vertex separator between the levels before and after it.
    2. Pick the *smallest* level whose split leaves at least a fraction
       `balance` of the nodes on each side (falls back to the middle level).
       The default 0.49 stays close to the middle level: smaller values
       (e.g. 1/3) find smaller separators and cut flops a lot on irregular
       meshes, but on regular grids they fragment supernodes and run slower.
    3. Thin the separator: a separator node with no neighbour on one side is
       moved to the other side (it no longer separates anything).

    The two halves are ordered first, recursively, and the separator last.
    This keeps fill low and the elimination tree short and bushy, which is
    what the level-scheduled factorization needs for parallelism.
    """
    from scipy.sparse.csgraph import connected_components, shortest_path

    out: list[np.ndarray] = []

    def bfs(sub, start):
        d = shortest_path(sub, unweighted=True, indices=start)
        return np.where(np.isinf(d), -1, d).astype(np.int64)

    def choose_level(d):
        n = d.size
        sizes = np.bincount(d)
        before = np.cumsum(sizes) - sizes           # nodes in levels < l
        after = n - before - sizes                  # nodes in levels > l
        ok = (before >= balance * n) & (after >= balance * n)
        if not ok.any():
            return int(d.max()) // 2
        cand = np.flatnonzero(ok)
        # smallest separator; ties broken towards the most balanced split
        key = sizes[cand] * (n + 1) + np.abs(before[cand] - after[cand])
        return int(cand[np.argmin(key)])

    def thin(sub, side):
        """side: 0 = left, 1 = separator, 2 = right (modified in place)."""
        indptr, indices = sub.indptr, sub.indices
        for v in np.flatnonzero(side == 1):
            nb = side[indices[indptr[v]:indptr[v + 1]]]
            if not (nb == 2).any():
                side[v] = 0
            elif not (nb == 0).any():
                side[v] = 2

    def rec(nodes: np.ndarray):
        if nodes.size <= min_size:
            out.append(nodes)
            return
        sub = sp.csr_matrix(adj[nodes][:, nodes])
        ncomp, labels = connected_components(sub, directed=False)
        if ncomp > 1:
            for c in range(ncomp):
                rec(nodes[labels == c])
            return
        d = bfs(sub, 0)
        d = bfs(sub, int(np.argmax(d)))      # pseudo-peripheral start
        lvl = choose_level(d)
        side = np.where(d < lvl, 0, np.where(d == lvl, 1, 2))
        thin(sub, side)
        left, sep, right = side == 0, side == 1, side == 2
        if not left.any() or not right.any():
            out.append(nodes)
            return
        rec(nodes[left])
        rec(nodes[right])
        out.append(nodes[sep])

    rec(np.arange(adj.shape[0]))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _postorder(parent: np.ndarray) -> np.ndarray:
    """A postorder of the forest given by `parent` (children before parents,
    every subtree contiguous)."""
    n = parent.size
    children: list[list[int]] = [[] for _ in range(n)]
    roots = []
    for j in range(n):
        (children[parent[j]] if parent[j] != -1 else roots).append(j)
    out = []
    for r in reversed(roots):
        stack = [r]
        while stack:
            node = stack.pop()
            out.append(node)
            stack.extend(children[node])
    return np.asarray(out[::-1], dtype=np.int64)


def _structure(pat: sp.csr_matrix, perm: np.ndarray):
    """Elimination tree and row structures of L for A[perm][:, perm]."""
    pp = pat[perm][:, perm]
    lower_p = sp.tril(pp, format="csr")
    lower_p.sort_indices()
    upper_p = sp.triu(pp, format="csc")
    upper_p.sort_indices()
    parent = _etree(upper_p)
    return parent, _row_structures(lower_p, parent)


def predict_cost(pattern, perm) -> dict:
    """Predicted cost of factoring A[perm][:, perm], from the elimination tree
    alone (no numeric work): nnz(L), flops (sum of squared column counts),
    and the etree height (= number of sequential column levels)."""
    pat = sp.csr_matrix(pattern)
    n = pat.shape[0]
    parent, row_struct = _structure(pat, np.asarray(perm))
    cc = np.ones(n)
    for r in row_struct:
        cc[r] += 1
    height = np.zeros(n, dtype=np.int64)
    for j in range(n):
        if parent[j] != -1:
            height[parent[j]] = max(height[parent[j]], height[j] + 1)
    return {"nnz_L": int(cc.sum()), "flops": float((cc**2).sum()),
            "levels": int(height.max()) + 1 if n else 0}


# Candidates tried by ordering="best".
_BEST_CANDIDATES = (
    ("nd", dict(min_size=16, balance=0.49)),
    ("nd", dict(min_size=16, balance=1 / 3)),
    ("nd", dict(min_size=64, balance=0.49)),
    ("rcm", {}),
)


def _best_ordering(pattern, tol: float = 0.05):
    """Try the candidate orderings and keep the one with the fewest predicted
    flops; among those within `tol` of the best, prefer fewer levels."""
    perms, costs = [], []
    for name, kw in _BEST_CANDIDATES:
        perm = _resolve_ordering(pattern, name, **kw)
        perms.append(perm)
        costs.append(predict_cost(pattern, perm))
    fmin = min(c["flops"] for c in costs)
    ok = [i for i, c in enumerate(costs) if c["flops"] <= (1 + tol) * fmin]
    best = min(ok, key=lambda i: (costs[i]["levels"], costs[i]["flops"]))
    return perms[best]


def _resolve_ordering(pattern: sp.csr_matrix, ordering, **nd_kwargs) -> np.ndarray:
    n = pattern.shape[0]
    if ordering is None:
        return np.arange(n)
    if isinstance(ordering, str):
        if ordering == "best":
            return _best_ordering(pattern)
        if ordering == "natural":
            return np.arange(n)
        if ordering == "rcm":
            return np.asarray(
                reverse_cuthill_mckee(pattern, symmetric_mode=True), dtype=np.int64
            )
        if ordering == "nd":
            adj = sp.csr_matrix(pattern - sp.diags(pattern.diagonal()))
            adj.eliminate_zeros()
            return _nested_dissection(adj, **nd_kwargs)
        raise ValueError(f"unknown ordering {ordering!r}; use 'nd', 'best', "
                         "'rcm', 'natural' or an explicit permutation array")
    perm = np.asarray(ordering, dtype=np.int64)
    if perm.shape != (n,) or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError("ordering must be a permutation of range(n)")
    return perm


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def analyze(A, ordering="nd", relax: bool = True,
            max_supernode_width: int | None = None,
            bucket_cost: float = 5e4) -> Symbolic:
    """Symbolic analysis of a symmetric sparse matrix.

    Parameters
    ----------
    A : scipy.sparse matrix or dense array
        Only the sparsity pattern is used (the union of A and A^T; explicit
        zeros count as structural nonzeros). The diagonal is always included.
    ordering : "nd" | "best" | "rcm" | "natural" | array of int
        Fill-reducing permutation, ``A_p = A[perm][:, perm] = L L^T``. "nd"
        (nested dissection, default) gives low fill AND a short elimination
        tree (= few sequential levels); "rcm" gives low fill but a path-like
        tree with ~n levels. "best" tries several nested-dissection variants
        and RCM and keeps the one with the fewest predicted flops (slower
        symbolic phase). The permutation is post-composed with an etree
        postorder (fill is unchanged) so that supernodes are contiguous.
    relax : bool
        Relaxed supernode amalgamation (default True): store a few explicit
        zeros in L so that supernodes become wider. Values of L are
        unchanged (the extra entries are exactly zero).
    max_supernode_width : int, optional
        Split supernodes wider than this (limits padding of dense blocks).
    bucket_cost : float
        Modelled fixed cost (in flop-equivalents) of one extra padded batch.
        Blocks of a level are batched by greedily merging size buckets while
        the padded work a merge adds stays below this. Smaller values pad less
        but create more batches (slower compile, more kernel launches); 0
        disables merging. Values never change; only speed and compile time do.
    """
    A = sp.csr_matrix(A)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("A must be square")

    # Symmetric pattern with a full diagonal; values are irrelevant.
    pat = abs(A) + abs(A.T) + sp.eye(n, format="csr")
    pat = sp.csr_matrix((np.ones(pat.nnz), pat.indices, pat.indptr), shape=(n, n))
    pat.sort_indices()

    perm = _resolve_ordering(pat, ordering)
    parent, _ = _structure(pat, perm)
    perm = perm[_postorder(parent)]
    parent, row_struct = _structure(pat, perm)
    iperm = np.empty(n, dtype=np.int64)
    iperm[perm] = np.arange(n)

    # Pattern of the original lower triangle: defines the order of a_values.
    low = sp.tril(pat, format="coo")
    order = np.lexsort((low.row, low.col))           # column-major
    a_rows = low.row[order].astype(np.int64)
    a_cols = low.col[order].astype(np.int64)

    # Column structure of L: walking rows in increasing order keeps each
    # column's row list sorted. Column k is still empty at step k (it only
    # receives rows > k later), so its diagonal always comes first.
    col_rows: list[list[int]] = [[] for _ in range(n)]
    for k in range(n):
        for j in row_struct[k]:
            col_rows[j].append(k)
        col_rows[k].append(k)
    col_rows = [np.asarray(c, dtype=np.int64) for c in col_rows]

    if relax:
        # Enlarge the pattern with explicit zeros so supernodes get wider,
        # then rebuild the etree / row structures from the new pattern.
        col_rows = relax_supernodes(parent, col_rows)
        parent = np.array([c[1] if c.size > 1 else -1 for c in col_rows],
                          dtype=np.int64)
        rs: list[list[int]] = [[] for _ in range(n)]
        for j in range(n):
            for i in col_rows[j][1:]:
                rs[i].append(j)
        row_struct = [np.asarray(r, dtype=np.int64) for r in rs]

    L_indptr = np.zeros(n + 1, dtype=np.int64)
    L_indptr[1:] = np.cumsum([c.size for c in col_rows])
    L_indices = np.concatenate(col_rows) if n else np.zeros(0, np.int64)

    def pos(i, j):
        """Flat position(s) of L[i, j] (i may be an array)."""
        lo = L_indptr[j]
        return lo + np.searchsorted(col_rows[j], i)

    # Map entries of A into L (permuted space, lower triangle).
    pi, pj = iperm[a_rows], iperm[a_cols]
    li, lj = np.maximum(pi, pj), np.minimum(pi, pj)
    a_to_L = np.array([pos(i, j) for i, j in zip(li, lj)], dtype=np.int64)

    # Level schedule: height in the etree (leaves are level 0).
    height = np.zeros(n, dtype=np.int64)
    for j in range(n):
        p = parent[j]
        if p != -1:
            height[p] = max(height[p], height[j] + 1)

    levels = []
    for h in range(int(height.max()) + 1 if n else 0):
        cols = np.flatnonzero(height == h)
        diag_idx = L_indptr[cols]
        off_idx, off_diag, off_row, off_col = [], [], [], []
        tgt, s1, s2 = [], [], []
        for j in cols:
            lo, hi = L_indptr[j], L_indptr[j + 1]
            off_idx.append(np.arange(lo + 1, hi))
            off_diag.append(np.full(hi - lo - 1, lo))
            off_row.append(col_rows[j][1:])
            off_col.append(np.full(hi - lo - 1, j))
            # Left-looking update of column j from every k with L[j,k] != 0:
            #   L[i, j] -= L[i, k] * L[j, k]   for i >= j in column k
            for k in row_struct[j]:
                rk = col_rows[k]
                start = np.searchsorted(rk, j)
                rows_ij = rk[start:]
                src_ik = L_indptr[k] + np.arange(start, rk.size)
                tgt.append(pos(rows_ij, j))
                s1.append(src_ik)
                s2.append(np.full(rows_ij.size, L_indptr[k] + start))  # L[j,k]
        cat = lambda xs: (np.concatenate(xs) if xs else np.zeros(0)).astype(np.int32)
        levels.append(Level(
            cols=cols.astype(np.int32), diag_idx=diag_idx.astype(np.int32),
            off_idx=cat(off_idx), off_diag=cat(off_diag),
            off_row=cat(off_row), off_col=cat(off_col),
            upd_tgt=cat(tgt), upd_s1=cat(s1), upd_s2=cat(s2),
        ))

    return Symbolic(
        n=n, perm=perm, iperm=iperm, a_rows=a_rows, a_cols=a_cols,
        a_to_L=a_to_L.astype(np.int32), L_indptr=L_indptr,
        L_indices=L_indices, parent=parent, levels=tuple(levels),
        supernodes=build_schedule(parent, col_rows, row_struct, L_indptr,
                                  max_width=max_supernode_width,
                                  bucket_cost=bucket_cost),
    )
