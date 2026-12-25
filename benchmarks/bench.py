"""Compare column vs supernodal sparse Cholesky vs dense JAX on 2D/3D grids
and an irregular k-NN mesh.

Usage:  python benchmarks/bench.py [--sizes 30 60 100] [--3d 10 15] [--knn 5000]
Reports symbolic time, JIT compile time and steady-state run time of the
factorization and of a full gradient (logdet + solve loss).
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import sparse_cholesky as sc

jax.config.update("jax_enable_x64", True)


def lap1d(m):
    return sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))


def grid2d(m):
    I = sp.eye(m)
    return sp.csr_matrix(sp.kron(I, lap1d(m)) + sp.kron(lap1d(m), I) + 0.1 * sp.eye(m * m))


def grid3d(m):
    I, T = sp.eye(m), lap1d(m)
    A = sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(I, I), T)
    return sp.csr_matrix(A + 0.1 * sp.eye(m**3))


def knn_mesh(n, k=6, seed=0):
    """Irregular mesh-like graph: k nearest neighbours of random 2D points."""
    from scipy.spatial import cKDTree

    pts = np.random.default_rng(seed).random((n, 2))
    _, nb = cKDTree(pts).query(pts, k + 1)
    r = np.repeat(np.arange(n), k)
    G = sp.csr_matrix((np.ones(r.size), (r, nb[:, 1:].ravel())), shape=(n, n))
    return sp.csr_matrix(G + G.T + 10 * sp.eye(n))


def timeit(f, *args, reps=5):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))          # compile + first run
    t_compile = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t0)
    return t_compile, min(ts)


def run(name, A, dense_max=4000):
    t0 = time.perf_counter()
    sym = sc.analyze(A, ordering="nd")
    t_sym = time.perf_counter() - t0
    a = jnp.asarray(sym.lower_values(A))
    b = jnp.ones(sym.n)
    info = sym.supernodes
    print(f"\n== {name}: {sym}  symbolic {t_sym:.2f}s, "
          f"padding overhead {info.padded_flops / info.true_flops:.2f}x")

    variants = {
        # label: function a -> L (CSC values or Factor)
        "column": lambda a: sc.cholesky(sym, a, method="column"),
        "cholesky": lambda a: sc.cholesky(sym, a),               # blocks -> CSC
        "fact-jvp": lambda a: sc.factorize(sym, a, ad="jvp"),
        "fact-vjp": lambda a: sc.factorize(sym, a, ad="vjp"),
    }

    def loss(a, fn):
        L = fn(a)
        return sc.logdet(sym, L) + jnp.sum(sc.solve(sym, L, b) ** 2)

    for label, fn in variants.items():
        fac = jax.jit(fn)
        grd = jax.jit(jax.grad(lambda a: loss(a, fn)))
        cf, rf = timeit(fac, a)
        cg, rg = timeit(grd, a)
        print(f"  {label:10s}  factor: compile {cf:6.2f}s run {rf * 1e3:8.2f}ms | "
              f"grad: compile {cg:6.2f}s run {rg * 1e3:8.2f}ms")

    if sym.n <= dense_max:
        Ad = sym.A_to_dense(a)
        fac = jax.jit(jnp.linalg.cholesky)
        grd = jax.jit(jax.grad(lambda a: jnp.linalg.slogdet(sym.A_to_dense(a))[1]
                               + jnp.sum(jnp.linalg.solve(sym.A_to_dense(a), b) ** 2)))
        cf, rf = timeit(fac, Ad)
        cg, rg = timeit(grd, a)
        print(f"  {'dense':10s}  factor: compile {cf:6.2f}s run {rf * 1e3:8.2f}ms | "
              f"grad: compile {cg:6.2f}s run {rg * 1e3:8.2f}ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[30, 60, 100])
    ap.add_argument("--3d", dest="sizes3d", type=int, nargs="*", default=[10, 15])
    ap.add_argument("--knn", type=int, nargs="*", default=[5000])
    args = ap.parse_args()
    print("backend:", jax.default_backend())
    for m in args.sizes:
        run(f"2D grid {m}x{m}", grid2d(m))
    for m in args.sizes3d:
        run(f"3D grid {m}^3", grid3d(m))
    for m in args.knn:
        run(f"k-NN mesh n={m}", knn_mesh(m))
