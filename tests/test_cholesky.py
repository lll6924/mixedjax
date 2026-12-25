import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
from jax.test_util import check_grads

import sparse_cholesky as sc

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- fixtures
def random_spd(n, density, seed):
    rng = np.random.default_rng(seed)
    M = sp.random(n, n, density=density, random_state=rng, format="csr")
    M = M + M.T
    d = np.asarray(abs(M).sum(axis=1)).ravel() + 1.0
    return sp.csr_matrix(M + sp.diags(d))


def grid_laplacian(m, shift=0.5):
    I = sp.eye(m)
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    return sp.csr_matrix(sp.kron(I, T) + sp.kron(T, I) + shift * sp.eye(m * m))


MATRICES = {
    "random30": lambda: random_spd(30, 0.08, 0),
    "random60": lambda: random_spd(60, 0.04, 1),
    "grid6x6": lambda: grid_laplacian(6),
    "tridiag": lambda: sp.csr_matrix(sp.diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(20, 20))),
}
ORDERINGS = ["natural", "rcm", "nd", "random"]


def make(name, ordering, relax=True):
    A = MATRICES[name]()
    if ordering == "random":
        ordering = np.random.default_rng(42).permutation(A.shape[0])
    sym = sc.analyze(A, ordering=ordering, relax=relax)
    a = jnp.asarray(sym.lower_values(A))
    return A, sym, a


def dense_Ap(sym, a):
    A = sym.A_to_dense(a)
    return A[sym.perm][:, sym.perm]


params = pytest.mark.parametrize(
    "name,ordering", [(m, o) for m in MATRICES for o in ORDERINGS]
)
methods = pytest.mark.parametrize("method", ["supernodal", "column"])
relaxes = pytest.mark.parametrize("relax", [True, False])


# ------------------------------------------------------------------ tests
@params
@methods
@relaxes
def test_factor_matches_dense(name, ordering, method, relax):
    _, sym, a = make(name, ordering, relax)
    L = sc.cholesky(sym, a, method)
    Ld = sym.L_to_dense(L)
    ref = jnp.linalg.cholesky(dense_Ap(sym, a))
    np.testing.assert_allclose(Ld, ref, atol=1e-10)
    np.testing.assert_allclose(Ld @ Ld.T, dense_Ap(sym, a), atol=1e-10)


@params
@methods
@relaxes
def test_grad_matches_dense(name, ordering, method, relax):
    _, sym, a = make(name, ordering, relax)
    w = jax.random.normal(jax.random.PRNGKey(0), (sym.nnz_L,))
    W = sym.L_to_dense(w)

    f_sparse = lambda a: jnp.sum(jnp.sin(sc.cholesky(sym, a, method)) * w)
    f_dense = lambda a: jnp.sum(jnp.sin(jnp.linalg.cholesky(dense_Ap(sym, a))) * W)

    np.testing.assert_allclose(f_sparse(a), f_dense(a), rtol=1e-10)
    np.testing.assert_allclose(jax.grad(f_sparse)(a), jax.grad(f_dense)(a),
                               rtol=1e-8, atol=1e-10)


@params
@methods
@relaxes
def test_jvp_matches_dense(name, ordering, method, relax):
    _, sym, a = make(name, ordering, relax)
    da = jax.random.normal(jax.random.PRNGKey(1), a.shape)
    _, dL = jax.jvp(lambda a: sc.cholesky(sym, a, method), (a,), (da,))
    _, dLd = jax.jvp(lambda a: jnp.linalg.cholesky(dense_Ap(sym, a)), (a,), (da,))
    np.testing.assert_allclose(sym.L_to_dense(dL), dLd, atol=1e-9)


@params
@methods
@relaxes
def test_solve_and_logdet(name, ordering, method, relax):
    A, sym, a = make(name, ordering, relax)
    L = sc.cholesky(sym, a, method)
    Ad = A.toarray()
    b = np.random.default_rng(3).normal(size=(sym.n, 3))
    np.testing.assert_allclose(sc.solve(sym, L, b, method), np.linalg.solve(Ad, b), atol=1e-9)
    np.testing.assert_allclose(sc.solve(sym, L, b[:, 0], method),
                               np.linalg.solve(Ad, b[:, 0]), atol=1e-9)
    np.testing.assert_allclose(sc.logdet(sym, L), np.linalg.slogdet(Ad)[1], rtol=1e-10)


@params
def test_gaussian_nll_grad(name, ordering):
    """Gradient of a GMRF / GP negative log-likelihood w.r.t. A's entries."""
    _, sym, a = make(name, ordering)
    y = jax.random.normal(jax.random.PRNGKey(2), (sym.n,))

    def nll_sparse(a):  # A is the precision matrix
        L = sc.cholesky(sym, a)
        Ay = sym.A_to_dense(a) @ y  # cheap here; real code would use a SpMV
        return 0.5 * y @ Ay - 0.5 * sc.logdet(sym, L)

    def nll_dense(a):
        A = sym.A_to_dense(a)
        return 0.5 * y @ A @ y - 0.5 * jnp.linalg.slogdet(A)[1]

    np.testing.assert_allclose(jax.grad(nll_sparse)(a), jax.grad(nll_dense)(a),
                               rtol=1e-8, atol=1e-10)

    def solve_loss(a):
        return jnp.sum(sc.solve(sym, sc.cholesky(sym, a), y) ** 2)

    def solve_loss_dense(a):
        return jnp.sum(jnp.linalg.solve(sym.A_to_dense(a), y) ** 2)

    np.testing.assert_allclose(jax.grad(solve_loss)(a), jax.grad(solve_loss_dense)(a),
                               rtol=1e-7, atol=1e-10)


@methods
def test_higher_order_and_jit(method):
    _, sym, a = make("random30", "nd")
    f = jax.jit(lambda a: sc.cholesky(sym, a, method))
    np.testing.assert_allclose(f(a), sc.cholesky(sym, a, method))
    check_grads(lambda a: sc.cholesky(sym, a, method), (a,), order=2, modes=("fwd", "rev"))
    b = jnp.linspace(-1.0, 1.0, sym.n)
    check_grads(lambda a: sc.solve(sym, sc.cholesky(sym, a, method), b, method), (a,),
                order=2, modes=("fwd", "rev"))


def test_relaxed_pattern_holds_exact_zeros():
    """Explicit zeros added by amalgamation stay exactly zero in L."""
    A, sym_r, a_r = make("grid6x6", "nd", relax=True)
    sym_f = sc.analyze(A, ordering=sym_r.perm, relax=False)
    np.testing.assert_array_equal(sym_f.perm, sym_r.perm)
    assert sym_r.nnz_L > sym_f.nnz_L
    assert sym_r.supernodes.n_supernodes < sym_f.supernodes.n_supernodes
    Lr = sym_r.L_to_dense(sc.cholesky(sym_r, a_r))
    Lf = sym_f.L_to_dense(sc.cholesky(sym_f, jnp.asarray(sym_f.lower_values(A))))
    np.testing.assert_allclose(Lr, Lf, atol=1e-12)


def test_supernode_partition_is_valid():
    _, sym, _ = make("random60", "nd")
    info = sym.supernodes
    assert info.sn_ptr[0] == 0 and info.sn_ptr[-1] == sym.n
    for s in range(info.n_supernodes):
        f, l = info.sn_ptr[s], info.sn_ptr[s + 1]
        rows_f = sym.L_indices[sym.L_indptr[f]:sym.L_indptr[f + 1]]
        for j in range(f, l):
            rows_j = sym.L_indices[sym.L_indptr[j]:sym.L_indptr[j + 1]]
            np.testing.assert_array_equal(rows_j, rows_f[j - f:])


def test_vmap_batch():
    _, sym, a = make("grid6x6", "rcm")
    scales = jnp.linspace(1.0, 2.0, 4)[:, None]
    Ls = jax.vmap(lambda a: sc.cholesky(sym, a))(a[None] * scales)
    for s, L in zip(scales[:, 0], Ls):
        np.testing.assert_allclose(L, sc.cholesky(sym, a * s), rtol=1e-12)


def test_fill_in_is_reduced_by_rcm():
    A = grid_laplacian(12)
    rng = np.random.default_rng(0)
    bad = sc.analyze(A, ordering=rng.permutation(A.shape[0]))
    good = sc.analyze(A, ordering="rcm")
    assert good.nnz_L < bad.nnz_L


def test_nested_dissection_shortens_etree():
    A = grid_laplacian(20)
    nd = sc.analyze(A, ordering="nd")
    rcm = sc.analyze(A, ordering="rcm")
    assert nd.n_levels < rcm.n_levels / 4
    assert nd.nnz_L < rcm.nnz_L


@pytest.mark.parametrize("bucket_cost", [0.0, 5e4, 1e12])
def test_bucketing_does_not_change_results(bucket_cost):
    A = grid_laplacian(8)
    sym = sc.analyze(A, bucket_cost=bucket_cost)
    ref = sc.analyze(A, bucket_cost=0.0)
    np.testing.assert_array_equal(sym.perm, ref.perm)
    a = jnp.asarray(sym.lower_values(A))
    np.testing.assert_allclose(sc.cholesky(sym, a), sc.cholesky(ref, a), atol=1e-13)
    g = jax.grad(lambda a: sc.logdet(sym, sc.cholesky(sym, a)))(a)
    g0 = jax.grad(lambda a: sc.logdet(ref, sc.cholesky(ref, a)))(a)
    np.testing.assert_allclose(g, g0, atol=1e-12)
    if bucket_cost == 0.0:
        assert sym.supernodes.padded_flops == sym.supernodes.true_flops


def test_bucketize_partitions_items():
    from sparse_cholesky.supernodal import _update_cost, bucketize

    dims = np.random.default_rng(0).integers(1, 40, size=(200, 3))
    for cost in (0.0, 1e3, 1e5, 1e12):
        groups = bucketize(dims, _update_cost, cost)
        idx = np.sort(np.concatenate([np.asarray(m) for _, m in groups]))
        np.testing.assert_array_equal(idx, np.arange(len(dims)))
        for shape, m in groups:
            assert np.all(dims[m] <= np.asarray(shape))
    assert len(bucketize(dims, _update_cost, 1e12)) == 1


@methods
def test_failure_detection(method):
    A = grid_laplacian(10, shift=0.0)                 # eigenvalues in (0, 8)
    sym = sc.analyze(A)
    good = jnp.asarray(sym.lower_values(A + 0.1 * sp.eye(A.shape[0])))
    bad_A = A - 1.0 * sp.eye(A.shape[0])              # indefinite
    bad = jnp.asarray(sym.lower_values(bad_A))

    L = sc.cholesky(sym, good, method)
    assert bool(sc.is_positive_definite(sym, L))
    assert int(sc.failed_pivot(sym, L)) == -1
    assert sc.check_factor(sym, L) is L

    Lb = sc.cholesky(sym, bad, method)
    assert not bool(sc.is_positive_definite(sym, Lb))
    k = int(jax.jit(lambda L: sc.failed_pivot(sym, L))(Lb))
    assert k >= 0
    j = int(sym.iperm[k])
    Ap = bad_A.toarray()[sym.perm][:, sym.perm]
    if j > 0:
        assert np.linalg.eigvalsh(Ap[:j, :j]).min() > 0
    if method == "column":
        assert np.linalg.eigvalsh(Ap[:j + 1, :j + 1]).min() <= 0
    with pytest.raises(ValueError, match="not positive definite"):
        sc.check_factor(sym, Lb)


def test_best_ordering_and_predict_cost():
    A = grid_laplacian(12)
    best = sc.analyze(A, ordering="best")
    for o in ("nd", "rcm"):
        other = sc.analyze(A, ordering=o)
        assert sc.predict_cost(A, best.perm)["flops"] <= \
            1.05 * sc.predict_cost(A, other.perm)["flops"]
    c = sc.predict_cost(A, best.perm)
    sym = sc.analyze(A, ordering=best.perm, relax=False)
    assert c["nnz_L"] == sym.nnz_L and c["levels"] == sym.n_levels
    a = jnp.asarray(best.lower_values(A))
    Ld = best.L_to_dense(sc.cholesky(best, a))
    np.testing.assert_allclose(Ld @ Ld.T, best.A_to_dense(a)[best.perm][:, best.perm], atol=1e-10)


def test_nd_separators_are_valid():
    """Every separator returned by nested dissection really separates: the
    ordering must give an etree whose fill matches a correct factorization."""
    from scipy.spatial import cKDTree
    pts = np.random.default_rng(0).random((400, 2))
    _, nb = cKDTree(pts).query(pts, 6)
    r = np.repeat(np.arange(400), 5)
    G = sp.csr_matrix((np.ones(r.size), (r, nb[:, 1:].ravel())), shape=(400, 400))
    A = sp.csr_matrix(G + G.T + 20 * sp.eye(400))
    for o in ("nd", "best"):
        sym = sc.analyze(A, ordering=o)
        assert np.array_equal(np.sort(sym.perm), np.arange(400))
        a = jnp.asarray(sym.lower_values(A))
        Ld = sym.L_to_dense(sc.cholesky(sym, a))
        np.testing.assert_allclose(Ld @ Ld.T, A.toarray()[sym.perm][:, sym.perm], atol=1e-9)


# ------------------------------------------------- factorize / Factor (blocks)
ads = pytest.mark.parametrize("ad", ["vjp", "jvp"])


@params
@ads
def test_factorize_matches_dense(name, ordering, ad):
    A, sym, a = make(name, ordering)
    y = jnp.sin(jnp.arange(sym.n, dtype=a.dtype))
    w = jax.random.normal(jax.random.PRNGKey(5), (sym.nnz_L,))
    F = sc.factorize(sym, a, ad)
    Ap = dense_Ap(sym, a)
    np.testing.assert_allclose(F.to_dense(), jnp.linalg.cholesky(Ap), atol=1e-10)
    np.testing.assert_allclose(sc.solve(sym, F, y), np.linalg.solve(A.toarray(), y), atol=1e-9)
    np.testing.assert_allclose(sc.logdet(sym, F), np.linalg.slogdet(A.toarray())[1], rtol=1e-10)

    f = lambda a: jnp.sum(jnp.sin(sc.factorize(sym, a, ad).values) * w)
    fd = lambda a: jnp.sum(jnp.sin(jnp.linalg.cholesky(dense_Ap(sym, a))) * sym.L_to_dense(w))
    np.testing.assert_allclose(jax.grad(f)(a), jax.grad(fd)(a), rtol=1e-8, atol=1e-10)

    def nll(a):
        F = sc.factorize(sym, a, ad)
        return sc.logdet(sym, F) + jnp.sum(sc.solve(sym, F, y) ** 2)

    def nll_d(a):
        Ad = sym.A_to_dense(a)
        return jnp.linalg.slogdet(Ad)[1] + jnp.sum(jnp.linalg.solve(Ad, y) ** 2)

    np.testing.assert_allclose(jax.grad(nll)(a), jax.grad(nll_d)(a), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("relax", [True, False])
def test_vjp_second_order_reverse(relax):
    A, sym, a = make("random60", "nd", relax)
    v = jnp.cos(0.3 * jnp.arange(a.size))
    hvp = lambda f: jax.grad(lambda a: jnp.vdot(jax.grad(f)(a), v))(a)
    h_sparse = hvp(lambda a: sc.logdet(sym, sc.factorize(sym, a, "vjp")))
    h_dense = hvp(lambda a: jnp.linalg.slogdet(sym.A_to_dense(a))[1])
    np.testing.assert_allclose(h_sparse, h_dense, rtol=1e-8, atol=1e-10)
    check_grads(lambda a: sc.factorize(sym, a, "vjp").values, (a,), order=2, modes=("rev",))
    check_grads(lambda a: sc.factorize(sym, a, "jvp").values, (a,), order=2, modes=("fwd", "rev"))


def test_factor_is_a_pytree():
    _, sym, a = make("grid6x6", "nd")
    F = jax.jit(lambda a: sc.factorize(sym, a))(a)
    assert isinstance(F, sc.Factor)
    np.testing.assert_allclose(F.values, sc.cholesky(sym, a), atol=1e-12)
    scales = jnp.linspace(1.0, 2.0, 3)[:, None]
    Fs = jax.vmap(lambda a: sc.factorize(sym, a))(a[None] * scales)
    ld = jax.vmap(lambda F: sc.logdet(sym, F))(Fs)
    for s, l in zip(scales[:, 0], ld):
        np.testing.assert_allclose(l, sc.logdet(sym, sc.factorize(sym, a * s)), rtol=1e-12)
    # CSC values and Factor give the same solves and pivot checks
    b = jnp.ones(sym.n)
    np.testing.assert_allclose(sc.solve(sym, F, b), sc.solve(sym, F.values, b), atol=1e-12)
    assert bool(sc.is_positive_definite(sym, F)) and int(sc.failed_pivot(sym, F)) == -1


def test_vjp_mode_rejects_forward_mode():
    _, sym, a = make("grid6x6", "nd")
    with pytest.raises(TypeError):
        jax.jvp(lambda a: sc.factorize(sym, a, "vjp").values, (a,), (a,))
