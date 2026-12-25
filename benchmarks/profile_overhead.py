"""Is the factorization limited by fixed per-op overhead or by arithmetic?

Batch B matrices that share one sparsity pattern with `vmap` and fit
    T(B) = T_fixed + B * T_marginal.
T_fixed is per-call cost that does not grow with the amount of numeric work
(kernel launches, dispatch, small-op bookkeeping); T_marginal is the real
per-matrix work (arithmetic and memory traffic).

Usage: python benchmarks/profile_overhead.py [--dtype float64|float32]
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import sparse_cholesky as sc
from bench import grid2d, grid3d, knn_mesh

ap = argparse.ArgumentParser()
ap.add_argument("--dtype", default="float64")
ap.add_argument("--batches", type=int, nargs="*", default=[1, 2, 4, 8, 16])
args = ap.parse_args()
if args.dtype == "float64":
    jax.config.update("jax_enable_x64", True)
dtype = jnp.dtype(args.dtype)


def best_time(f, x, reps=7):
    jax.block_until_ready(f(x))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(x))
        ts.append(time.perf_counter() - t0)
    return min(ts)


def fit(Bs, Ts):
    slope, intercept = np.polyfit(Bs, Ts, 1)
    return intercept, slope


print(f"backend {jax.default_backend()}, dtype {dtype}")
for name, A in [("2D grid 100^2", grid2d(100)), ("3D grid 15^3", grid3d(15)),
                ("k-NN n=5000", knn_mesh(5000))]:
    sym = sc.analyze(A)
    a0 = jnp.asarray(sym.lower_values(A), dtype=dtype)
    b = jnp.ones(sym.n, dtype)
    info = sym.supernodes
    n_ops = sum(len(l.updates) + len(l.dense) for l in info.levels)
    print(f"\n== {name}: {sym}, {n_ops} batched blocks, "
          f"{info.true_flops / 1e6:.1f}M true / {info.padded_flops / 1e6:.1f}M padded flops")

    def loss(a):
        L = sc.cholesky(sym, a)
        return sc.logdet(sym, L) + jnp.sum(sc.solve(sym, L, b) ** 2)

    for label, fn in [("factor", lambda a: sc.cholesky(sym, a)),
                      ("grad", jax.grad(loss))]:
        f = jax.jit(jax.vmap(fn))
        Ts = []
        for B in args.batches:
            scale = 1.0 + 0.01 * jnp.arange(B, dtype=dtype)[:, None]
            Ts.append(best_time(f, a0[None] * scale))
        t_fixed, t_marg = fit(np.array(args.batches), np.array(Ts))
        t1 = Ts[0]
        print(f"  {label:6s} T(1)={t1 * 1e3:7.2f}ms  fixed={t_fixed * 1e3:7.2f}ms "
              f"({100 * t_fixed / t1:4.0f}% of T(1))  marginal={t_marg * 1e3:6.2f}ms/matrix  "
              f"T({args.batches[-1]})/B={Ts[-1] / args.batches[-1] * 1e3:6.2f}ms  "
              + ("" if label != "factor" else
                 f"| marginal rate {info.padded_flops / t_marg / 1e9:5.1f} GFLOP/s"))
