"""Fit the hyper-parameters of a Gaussian Markov random field by gradient descent.

Model: x ~ N(0, Q(theta)^{-1}) on an m x m grid, with sparse precision

    Q(theta) = tau * (kappa^2 I + Lap)          (a Matern-like SPDE prior)

The exact negative log-likelihood of N samples is

    NLL = 0.5 * sum_n x_n^T Q x_n  -  N/2 * log det Q   (+ const)

log det Q needs a Cholesky factor; gradients w.r.t. (kappa, tau) flow through
the sparse factorization. The dense alternative would cost O(n^3) per step.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import sparse_cholesky as sc

jax.config.update("jax_enable_x64", True)

m = 30                      # grid side -> n = 900 nodes
n = m * m
I1 = sp.eye(m)
T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
Lap = sp.csr_matrix(sp.kron(I1, T) + sp.kron(T, I1))

t0 = time.perf_counter()
sym = sc.analyze(Lap, ordering="nd")
print(f"symbolic analysis: {sym}  ({time.perf_counter() - t0:.2f}s)")

a_I = jnp.asarray(sym.lower_values(sp.eye(n)))
a_Lap = jnp.asarray(sym.lower_values(Lap))
off = jnp.asarray(sym.a_rows != sym.a_cols)
rows, cols = jnp.asarray(sym.a_rows), jnp.asarray(sym.a_cols)


def precision_values(log_kappa, log_tau):
    kappa, tau = jnp.exp(log_kappa), jnp.exp(log_tau)
    return tau * (kappa**2 * a_I + a_Lap)


def quad_form(a, X):
    """sum_n x_n^T A x_n using only the stored lower triangle of A."""
    w = jnp.where(off, 2.0, 1.0) * a
    return jnp.sum(w[:, None] * X[rows] * X[cols])


def sample(a, key, num):
    """x = P^T L^{-T} z  has covariance A^{-1}."""
    L = sc.factorize(sym, a)
    z = jax.random.normal(key, (n, num))
    return sc.solve_Lt(sym, L, z)[sym.iperm]


@jax.jit
def nll(params, X):
    a = precision_values(*params)
    L = sc.factorize(sym, a)
    return 0.5 * quad_form(a, X) - 0.5 * X.shape[1] * sc.logdet(sym, L)


true = jnp.array([jnp.log(0.3), jnp.log(2.0)])
X = sample(precision_values(*true), jax.random.PRNGKey(0), num=50)

params = jnp.array([0.0, 0.0])           # kappa = tau = 1 initially
grad_fn = jax.jit(jax.value_and_grad(nll))
lr, beta1, beta2 = 0.05, 0.9, 0.999      # a tiny hand-rolled Adam
mom, vel = jnp.zeros(2), jnp.zeros(2)
t0 = time.perf_counter()
for it in range(1, 401):
    val, g = grad_fn(params, X)
    mom = beta1 * mom + (1 - beta1) * g
    vel = beta2 * vel + (1 - beta2) * g**2
    params = params - lr * (mom / (1 - beta1**it)) / (jnp.sqrt(vel / (1 - beta2**it)) + 1e-8)
    if it % 50 == 0 or it == 1:
        k, t = jnp.exp(params)
        print(f"iter {it:4d}  nll={val:12.3f}  kappa={k:.4f}  tau={t:.4f}")
print(f"optimization: {time.perf_counter() - t0:.2f}s (includes JIT compile)")
print(f"true:      kappa={jnp.exp(true[0]):.4f}  tau={jnp.exp(true[1]):.4f}")

# Sanity check the gradient against a dense computation at the solution.
def nll_dense(params):
    a = precision_values(*params)
    Q = sym.A_to_dense(a)
    return 0.5 * jnp.sum(X * (Q @ X)) - 0.5 * X.shape[1] * jnp.linalg.slogdet(Q)[1]

g_sparse = jax.grad(nll)(params, X)
g_dense = jax.grad(nll_dense)(params)
print("grad (sparse):", np.asarray(g_sparse))
print("grad (dense): ", np.asarray(g_dense))
