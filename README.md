# Differentiable Sparse Cholesky Decomposition

A JAX library for factoring sparse symmetric positive-definite matrices
`A = L Lᵀ` that is **jit-compilable, vmappable, and differentiable** (forward,
reverse and higher order) while exploiting sparsity: no dense `n × n` matrix is
ever formed, and gradients cost O(nnz(L)) memory.

Cholesky decomposition is at the core of Gaussian processes, Gaussian Markov
random fields, Kalman smoothers, sparse least squares, implicit layers and
second-order optimizers. `jnp.linalg.cholesky` is differentiable but dense
(O(n³) time, O(n²) memory); classic sparse solvers (CHOLMOD, etc.) are fast but
opaque to autodiff. This project aims to connect the two.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/python examples/gmrf_fit.py
```

```python
import jax, jax.numpy as jnp, scipy.sparse as sp
import sparse_cholesky as sc

sym = sc.analyze(A_scipy)                   # symbolic: pattern only, once
a   = jnp.asarray(sym.lower_values(A_scipy))  # values of tril(A)

def loss(a):
    F = sc.factorize(sym, a)                # Factor (supernodal block storage)
    x = sc.solve(sym, F, b)                 # A⁻¹ b
    return x @ x + sc.logdet(sym, F)

jax.grad(loss)(a)                           # d loss / d tril(A)

F = sc.factorize(sym, a)
F.values                                    # L's values in CSC order
F.to_dense()                                # dense L (permuted space)
sc.cholesky(sym, a)                         # CSC values directly (forward mode too)

L = F
sc.is_positive_definite(sym, L)             # jit-able bool
sc.failed_pivot(sym, L)                     # jit-able: first failed pivot, or -1
sc.check_factor(sym, L)                     # raises ValueError outside jit
```

## Design

The work is split into a **symbolic** phase (host, NumPy, pattern-only) and a
**numeric** phase (JAX, traced once per pattern).

| Phase | File | What it does |
|---|---|---|
| Ordering | `symbolic.py` | Fill-reducing permutation: nested dissection (default), `"best"` of several, RCM, natural, or user-supplied |
| Elimination tree | `symbolic.py` | Liu's algorithm with path compression |
| Fill pattern of L | `symbolic.py` | Row structures from etree reachability |
| Postorder | `symbolic.py` | Etree postorder (fill unchanged) so supernodes are contiguous |
| Supernodes | `supernodal.py` | Fundamental supernodes + relaxed amalgamation |
| Level schedule | `symbolic.py`, `supernodal.py` | Nodes with equal (super)node-etree height are independent and form one *level* |
| Factorization | `blocked.py` (default; schedule from `supernodal.py`), `numeric.py` (`method="column"`) | Per level: batched dense update `C = X_m X_kᵀ`, batched `cholesky` + `triangular_solve` |
| Solves, log-det | `blocked.py`, `numeric.py` | Same schedule for `L y = b` and `Lᵀ x = y` |

Because the sparsity pattern is fixed, each level is just a static set of
gathers, scatter-adds and dense ops, which `jit` compiles once and `vmap`
batches.

### Supernodes

A *supernode* is a run of consecutive columns with the same pattern below
the diagonal block. Its entries form a dense trapezoid `[D; E]`, so its
factorization uses dense matrix kernels:

```
for each level of the supernodal etree:
    for each descendant d updating supernode s:   C = X_m X_kᵀ,  scatter −C into s
    for each supernode s:                         D ← chol(D),   E ← E D⁻ᵀ
```

Blocks in one level have different shapes, but XLA needs static shapes. So
blocks are **bucketed** by size and padded. Each bucket becomes one batched
`einsum`, `cholesky` or `triangular_solve`. Padded reads hit a dummy zero slot,
and padded writes are masked out.

Bucketing trades padded work against the number of buckets, since each bucket
is a separate kernel to compile and launch. `bucketize` starts from fine
buckets (every size rounded to 4 significant bits) and greedily merges the
pair whose merge adds the least padded work. It stops when the cheapest merge
would add more than `bucket_cost`, the modelled fixed cost of one extra
bucket in flop-equivalents (`analyze(..., bucket_cost=5e4)` by default).
`bucket_cost=0` gives exact shapes with no padding and many buckets. Larger
values give fewer buckets and faster compiles, at the cost of more padding.

Sweep on the 15³ grid (CPU; gradient compile is for `logdet + solve`):

| bucketing | padded / true work | buckets | grad compile |
|---|---|---|---|
| powers of two (previous) | 4.15× | 484 | 24 s |
| 4 significant bits, no merging | 1.08× | 1160 | 139 s |
| cost model, `bucket_cost=2e4` | 1.08× | 226 | 16 s |
| cost model, `bucket_cost=1e5` | 1.27× | 110 | 7 s |

**Relaxed amalgamation** (`analyze(..., relax=True)`, the default) merges a
child supernode into its parent when that adds only a bounded fraction of
explicit zeros (thresholds similar to CHOLMOD's). Those entries stay
exactly 0 in `L`. On the 60×60 grid it reduces supernodes from 2605 to 348
and sequential levels from 29 to 9, at the cost of storing 47% more entries.
Pass `relax=False` to keep the minimal pattern.

The supernodal JVP is the blocked form of the scalar rule:

```
dC   = dX_m X_kᵀ + X_m dX_kᵀ
dL_D = L_D Φ(L_D⁻¹ dD L_D⁻ᵀ)          Φ = lower triangle, halved diagonal
dL_E = (dE − L_E dL_Dᵀ) L_D⁻ᵀ
```

These steps are all matmuls and triangular solves that are linear in the
tangents, so reverse mode again comes from automatic transposition.

### Block storage and the hand-written reverse rule

`factorize` keeps the factor in **block storage**: one flat buffer in which
each dense bucket owns a contiguous `(S, W+M, W)` region, with the D rows
first and the E rows after. Each dense step therefore reads its blocks with a
static slice and writes them back with `dynamic_update_slice`, instead of
gathering and scattering individual entries. Element-wise indexing remains
only for reading descendant rows and scattering update products. The result
is a `Factor` pytree that `solve`, `logdet` and the other functions accept
directly. `F.values` converts it to CSC, which is what `cholesky` returns.
The buffer is about 1.9× nnz(L), because it also stores the zero upper
triangles of the diagonal blocks plus padding.

`factorize(..., ad="vjp")` (the default) uses a **hand-written reverse rule**
instead of the transposed JVP. In reverse level order, per supernode:

```
Ē   = L̄_E L_D⁻¹
L̄_D ← tril(L̄_D − Ēᵀ L_E)
G   = L_D⁻ᵀ Φ(L_Dᵀ L̄_D) L_D⁻¹
D̄   = tril(G + Gᵀ) − diag(G)            gradient w.r.t. the lower triangle of D
```

Per update `C = X_m X_kᵀ`: `X̄_m −= C̄ X_k` and `X̄_k −= C̄ᵀ X_m`. This needs fewer
ops than the automatically transposed JVP. It supports reverse-over-reverse
(Hessian-vector products via `grad(grad)`), but **not forward mode**. For
`jax.jvp`, `jacfwd` or `jax.hessian`, use `factorize(..., ad="jvp")` or
`cholesky`, which support every mode and order.

### Derivatives

`cholesky` has a `jax.custom_jvp` rule: the tangent `dL` comes from running the
**linearized** level schedule with `L` held fixed,

```
dv[tgt]  -= dv[s1]·L[s2] + L[s1]·dv[s2]
dv[diag]  = dv[diag] / (2 L[diag])
dv[off]   = (dv[off] − L[off]·dv[off_diag]) / L[off_diag]
```

This is linear in `dv` and built only from gathers, scatter-adds and products,
so JAX **transposes it automatically** to get reverse mode. The cost is one extra
sweep and O(nnz(L)) memory, no matter how many levels there are. This matches
the sparse analogue of the dense result
`Ā = Φ(L⁻ᵀ Φ(Lᵀ L̄) L⁻¹)` (Murray 2016), but it never forms `L⁻¹`. The rule
calls `cholesky` recursively, so Hessians work too.

Gradients are taken with respect to the **lower-triangle entries** of `A`, each
treated as an independent parameter (so `A[i,j]` and `A[j,i]` share one
parameter). This avoids any ambiguity about symmetrization.

### Why the ordering matters twice

The ordering controls **fill** (memory and flops), and here it also controls the
**number of sequential levels** (the etree height), which sets jit compile time
and how much parallelism each step has. On a 60×60 grid Laplacian:

| ordering | nnz(L) | levels |
|---|---|---|
| natural | 216,059 | 3600 |
| RCM | 149,330 | 3600 |
| nested dissection | 64,948 | 179 |

Because RCM produces a band, its etree is a path, so it gives no parallelism.

**Nested dissection details.** Each subgraph is split at a level of a BFS
from a pseudo-peripheral node; every such level is a vertex separator. The
code picks the *smallest* level that leaves at least a fraction `balance` of
the nodes on each side. It then **thins** the separator: a separator node with
neighbours on only one side moves to that side. Compared with always cutting
at the middle level, this saves 46% of flops on an irregular k-NN mesh when
`balance=1/3`. On regular grids, though, off-center cuts split into more,
smaller supernodes and run *slower*. So the default is `balance=0.49` (close
to the middle level, plus thinning). It was not slower than the old version on any benchmark
problem, and it still saves 32% of flops on the k-NN mesh.

**`ordering="best"`** works like CHOLMOD: it tries several nested-dissection
variants and RCM, predicts each one's cost from the elimination tree alone
(`sc.predict_cost`), and keeps the one with the fewest flops, breaking ties by
fewer levels. It is a good choice for irregular graphs. On regular grids
"fewest flops" is not always "fastest", for the reason above.

**Failure detection.** If `A` is not positive definite, a pivot's square root
produces NaN, which then spreads to every ancestor column.
`is_positive_definite`, `failed_pivot` and `check_factor` report this.
`failed_pivot` gives the same guarantee as CHOLMOD's `L->minor`: the leading
principal submatrix before it (in the permuted ordering) is positive definite.
With `method="column"` it is exactly the failing pivot. XLA's batched dense
Cholesky marks a whole block as failed, so with `method="supernodal"` it can be
the first column of the supernode that contains the failing pivot.

### Benchmarks (CPU, float64, nested dissection; `benchmarks/bench.py`)

Steady-state time per call. "grad" is the gradient of `logdet(A) + ‖A⁻¹b‖²`
with respect to all entries of `A`.

`factorize` uses the default `ad="vjp"`. The "flat supernodal" columns are the
previous version, which stored the factor in the flat CSC array and
differentiated by transposing the JVP.

| problem | n | nnz(L) | column factor | flat supernodal factor | **`factorize`** | dense factor | column grad | flat supernodal grad | **`factorize` grad** | dense grad |
|---|---|---|---|---|---|---|---|---|---|---|
| 2D grid 30² | 900 | 20k | 0.62 ms | 0.58 ms | **0.47 ms** | 4.9 ms | 2.2 ms | 1.8 ms | **1.2 ms** | 34 ms |
| 2D grid 60² | 3,600 | 95k | 3.9 ms | 1.9 ms | **1.6 ms** | 285 ms | 15 ms | 6.0 ms | **4.3 ms** | 2,020 ms |
| 2D grid 100² | 10,000 | 293k | 11.9 ms | 4.7 ms | **4.0 ms** | – | 49 ms | 15.1 ms | **11.1 ms** | – |
| 3D grid 10³ | 1,000 | 49k | 3.2 ms | 1.2 ms | **1.0 ms** | 6.6 ms | 12.7 ms | 3.6 ms | **2.5 ms** | 47 ms |
| 3D grid 15³ | 3,375 | 243k | 22.1 ms | 5.2 ms | **4.4 ms** | 234 ms | 95 ms | 17.2 ms | **13.4 ms** | 1,740 ms |
| k-NN mesh | 5,000 | 168k | 6.7 ms | 4.0 ms | **3.1 ms** | – | 31 ms | 13.6 ms | **9.7 ms** | – |

Compared with the flat version, block storage makes the factorization 14–23%
faster. Together with the hand-written reverse rule, gradients are 22–33%
faster and gradient compiles 35–49% faster (100² grid: 3.9 s → 2.5 s).
`factorize(..., ad="jvp")` lands between the two: it gets the block-storage
gain but not the leaner reverse pass.

Full output, including compile times, is in `benchmarks/results_cpu.txt`.

### Where the time goes (CPU profile, `benchmarks/profile_overhead.py`)

**It is overhead-bound.** Batching B matrices that share a pattern with
`vmap` and fitting `T(B) = T_fixed + B·T_marginal` shows that **85–93% of
single-matrix time is fixed cost**, which does not grow with the numeric work.
The per-matrix arithmetic runs at only about 9–22 GFLOP/s. As a result:

- `vmap` over 16 matrices already gives about 2.7× throughput
  (100² grid: 4.7 → 1.7 ms per factor, 15.1 → 6.1 ms per gradient).
- float32 saves only 5–10% for a single matrix.
- Reducing flops (for example with a better ordering) can speed up at most
  the roughly 10–15% of time that scales with the work.

**XLA trace of one factorization** (100² grid, about 1000 ops per call):

| op | share | notes |
|---|---|---|
| scatter into flat L | 21% | 105 per call, ~11 µs each |
| copies / layout changes | 14–19% | ~250 small ops |
| gather from flat L | 7% | |
| dense `cholesky` | 25% | 21 batched calls, ~64 µs each |
| `einsum` updates | 15% | |
| `triangular_solve` | 5% | |

About 45% of the time moves values in and out of the flat CSC array. For the
gradient (`logdet + ‖A⁻¹b‖²`, 15 ms), about 85% is the reverse pass of the
factorization (12.7 ms), with the same mix of ops. Only about 2.6 ms is the
solves.

**After block storage** (same problem, `factorize`):

| op | share | notes |
|---|---|---|
| dense `cholesky` | 29% | unchanged: 21 batched calls, ~63 µs each |
| `einsum` updates | 18% | |
| scatter | 14% | 65 per call (was 105) |
| block write-back (`dynamic_update_slice`) | 9% | replaces the dense-step scatters |
| gather | 9% | |
| copies | 6% | was 14–19% |
| `triangular_solve` | 6% | |

Data movement is down from about 45% to about 38%. Writing blocks back
offsets part of the gain, and XLA's batched dense `cholesky` is now the single
largest cost.

## Example: learning GMRF hyper-parameters

`examples/gmrf_fit.py` fits `(κ, τ)` of a Matérn-like precision
`Q = τ(κ² I + Δ)` on a 30×30 grid. It maximizes the exact log-likelihood
(which needs `log det Q`) by gradient descent through the sparse factorization.
It recovers the true parameters, its gradients match a dense reference to
about 7 digits, and it runs 400 Adam steps in about 0.9 s on CPU, compile time
included.

## Application: mixedjax, brms-style mixed models

[`src/mixedjax`](src/mixedjax) is a small brms-style library built on this
package. It fits lme4/brms formulas such as
`rt ~ cond + (1 + cond | subj) + (1 + cond | item)` with NumPyro NUTS. A
single argument, `marginalize=True|False`, chooses whether all varying
effects are integrated out exactly inside HMC (via `factorize` on the
Woodbury matrix) or sampled as usual. See [MIXEDJAX.md](MIXEDJAX.md), and
[experiments/lmm](experiments/lmm/README.md) for the comparison on the real
datasets of Lai, Domke & Sheldon (NeurIPS 2024).

## Tests

`tests/test_cholesky.py` checks the following against dense `jnp.linalg`, over
several matrices, every ordering, both kernels (`supernodal` and `column`),
and both pattern modes (relaxed and minimal):
factor values, `L Lᵀ = A`, JVPs, VJPs, solves, log-det, the gradient of the
Gaussian NLL, second-order `check_grads` through the factor and the solve,
`jit`, and `vmap`. It also checks that the supernode partition is valid,
that the explicit zeros added by amalgamation stay exactly zero, that the
bucketing setting never changes results, that orderings are valid on
irregular graphs, that `"best"` is never worse in predicted flops, and that
failure detection meets its guarantee for both kernels. Both `factorize`
derivative rules are checked against dense JAX (values, solves, gradients),
including reverse-over-reverse Hessian-vector products for `ad="vjp"`. The
tests also check that `Factor` works under `jit` and `vmap`, and that
`ad="vjp"` rejects forward mode.

## Limitations and roadmap

- **Hand-set bucketing cost.** `bucket_cost` is a fixed flop-equivalent
  chosen from CPU sweeps. On small problems it merges aggressively (2× padding
  on the 30² grid, which is slightly slower than power-of-two buckets there,
  though it compiles faster). The right value depends on hardware and could be
  calibrated automatically, or made relative to the size of each level.
- **Dense `cholesky` is now the top cost** (29% of factorization time). XLA's
  CPU batched Cholesky takes about 63 µs per call even for small blocks. An
  alternative formulation for small blocks (for example unrolled or
  right-looking) might help, but is untested.
- **`ad="vjp"` has no forward mode.** JAX allows only one custom derivative
  rule per function, so forward mode needs `ad="jvp"`. Combining the two (for
  example with `jax.custom_transpose`) would avoid having to choose.
- **Block storage memory.** The buffer is about 1.9× nnz(L).
- **No GPU/TPU numbers yet.** The dense-block design is aimed at accelerators,
  but it has only been benchmarked on CPU.
- **Unrolled levels.** Each level is unrolled in the trace, so compile time
  grows with etree height. Nested dissection keeps the height at about O(√n)
  for 2D meshes. Padding levels and using `lax.scan` would bound compile time.
- **Ordering quality.** The BFS-separator nested dissection has no
  multilevel or Fiduccia–Mattheyses refinement, and leaves of up to 16 nodes
  are ordered arbitrarily, not by minimum degree. METIS or AMD would cut fill
  further, especially on irregular graphs.
- **Python symbolic phase.** It is fine up to roughly 10⁵ nonzeros. A
  vectorized version, or a binding to METIS/AMD, would be needed for very
  large problems.
- **The solves are differentiated by plain autodiff.** Custom VJPs (where the
  adjoint of a solve is a transposed solve) would cut memory and gradient
  compile time (still 3–8 s for the larger problems).
- Possible future work: a selected sparse inverse (Takahashi equations) for
  marginal variances, a `jax.experimental.sparse` BCOO interface, an
  implicit-differentiation `sparse_solve` primitive, and benchmarks against
  CHOLMOD and dense JAX.

## References

- T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM 2006.
- I. Murray, *Differentiation of the Cholesky decomposition*, arXiv:1602.07527, 2016.
- S. P. Smith, *Differentiation of the Cholesky algorithm*, JCGS 1995.
- J. W. H. Liu, *The role of elimination trees in sparse factorization*, SIMAX 1990.
- C. Ashcraft, R. Grimes, *The influence of relaxed supernode partitions on the
  multifrontal method*, ACM TOMS 1989.
- Y. Chen, T. A. Davis, W. Hager, S. Rajamanickam, *CHOLMOD: supernodal sparse
  Cholesky factorization and update/downdate*, ACM TOMS 2008.
