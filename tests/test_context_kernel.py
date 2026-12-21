import numpy as np
import pytest
from scipy import sparse

from cell_eval2.context import _cell_mean_moments


def _brute(X, ts):
    X = np.asarray(X, dtype=np.float64)
    L = X.sum(1, keepdims=True)
    F = np.divide(X, L, out=np.zeros_like(X), where=L > 0)
    n = len(F)
    loo = np.array([np.log1p(ts * np.delete(F, i, 0).mean(0)) for i in range(n)])
    return np.log1p(ts * F.mean(0)), (n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0)


def _retired_private_kernel(X, group_codes, n_groups, *, bulk_target_sum, jackknife=True):
    """The family's private kernel before the swap to the shared one (main 324d65cd): its
    arithmetic verbatim, input checks omitted (the tests below cover the wrapper's own).

    Kept as the parity oracle of spec §5.4: the swap may move values by float noise only.
    """
    if not sparse.isspmatrix_csr(X):
        X = sparse.csr_matrix(X)
    codes = np.asarray(group_codes)
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(n_groups + 1))
    means = np.empty((n_groups, X.shape[1]), dtype=np.float64)
    q = np.empty_like(means) if jackknife else None
    for group in range(n_groups):
        F = X[order[starts[group]:starts[group + 1]]].astype(np.float64, copy=False)
        n, genes = F.shape
        F.sum_duplicates()
        library = np.asarray(F.sum(axis=1)).ravel()
        F.data *= np.repeat(1 / np.where(library > 0, library, 1), np.diff(F.indptr))
        total = np.asarray(F.sum(axis=0)).ravel()
        means[group] = np.log1p(bulk_target_sum * total / n)
        if jackknife:
            base = np.log1p(bulk_target_sum * total / (n - 1))
            cols = F.indices
            d = np.log1p(bulk_target_sum * np.maximum(total[cols] - F.data, 0) / (n - 1)) - base[cols]
            s1 = np.bincount(cols, weights=d, minlength=genes)
            s2 = np.bincount(cols, weights=d * d, minlength=genes)
            q[group] = np.maximum((n - 1) / n * (s2 - s1 * s1 / n), 0)
    return means, q


@pytest.mark.parametrize('ts', [1e4, 5e4])
def test_matches_brute_force_sparse_and_dense(ts):
    X = np.random.default_rng(0).poisson(1.5, (24, 11))
    codes = np.repeat(np.arange(3), [2, 5, 17])
    order = np.random.default_rng(1).permutation(len(X))
    X, codes = X[order], codes[order]
    for matrix in (X, sparse.csr_matrix(X), sparse.csc_matrix(X), sparse.coo_matrix(X)):
        means, q = _cell_mean_moments(matrix, codes, 3, target_sum=ts)
        for g in range(3):
            m_ref, q_ref = _brute(X[codes == g], ts)
            np.testing.assert_allclose(means[g], m_ref, rtol=1e-10, atol=1e-14)
            np.testing.assert_allclose(q[g], q_ref, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize('ts', [1e4, 5e4])
@pytest.mark.parametrize('dense', [False, True])
def test_matches_the_retired_private_kernel(ts, dense):
    rng = np.random.default_rng(7)
    share = rng.lognormal(0, 1.5, 150)
    X = rng.poisson(rng.integers(200, 2000, (600, 1)) * share / share.sum()).astype(np.float32)
    X[3] = 0  # an all-zero cell: zeros, kept in its group's size
    X[:, 5] = 0  # a gene with no counts
    codes = rng.integers(-1, 5, 600)  # -1: a cell outside every group
    matrix = X if dense else sparse.csr_matrix(X)
    means, q = _cell_mean_moments(matrix, codes, 5, target_sum=ts)
    m_old, q_old = _retired_private_kernel(matrix, codes, 5, bulk_target_sum=ts)
    np.testing.assert_allclose(means, m_old, rtol=1e-9, atol=0)
    np.testing.assert_allclose(q, q_old, rtol=1e-9, atol=0)
    m_only, no_q = _cell_mean_moments(matrix, codes, 5, target_sum=ts, jackknife=False)
    assert no_q is None
    np.testing.assert_array_equal(m_only, means)


def test_all_zero_cell_counts_as_zero():
    X = np.random.default_rng(0).poisson(1.5, (6, 11))
    X[0] = 0
    m, q = _cell_mean_moments(X, np.zeros(6, dtype=int), 1, target_sum=1e4)
    expected = _brute(X, 1e4)
    np.testing.assert_allclose(m[0], expected[0])
    np.testing.assert_allclose(q[0], expected[1])
    assert np.isfinite(q).all()


def test_brute_force_check_exercises_each_input_format(monkeypatch):
    formats = []
    original = _cell_mean_moments

    def spy(matrix, codes, *args, **kwargs):
        formats.append(matrix.format if sparse.issparse(matrix) else 'dense')
        assert np.any(np.diff(codes) < 0)
        return original(matrix, codes, *args, **kwargs)

    monkeypatch.setitem(globals(), '_cell_mean_moments', spy)
    test_matches_brute_force_sparse_and_dense(1e4)
    assert formats == ['dense', 'csr', 'csc', 'coo']


def test_negative_codes_are_ignored():
    X = np.array([[1, 2], [2, 1], [100, 0]])
    m, q = _cell_mean_moments(X, np.array([0, 0, -1]), 1, target_sum=1e4)
    expected = _brute(X[:2], 1e4)
    np.testing.assert_allclose(m[0], expected[0])
    np.testing.assert_allclose(q[0], expected[1])


def test_refuses_single_cell_group_for_jackknife():
    # The shared kernel returns q = 0 for a one-cell group and means = 0 for an empty one,
    # silently; the family refuses both.
    with pytest.raises(ValueError, match='needs >= 2 cells'):
        _cell_mean_moments(np.ones((1, 2)), np.array([0]), 1, target_sum=1e4)
    m, q = _cell_mean_moments(np.ones((1, 2)), np.array([0]), 1, target_sum=1e4, jackknife=False)
    assert q is None
    np.testing.assert_allclose(m, np.log1p(5000))
    with pytest.raises(ValueError, match='needs >= 1 cells'):
        _cell_mean_moments(np.ones((1, 2)), np.array([0]), 2, target_sum=1e4, jackknife=False)


def test_negative_jackknife_residue_is_clipped(monkeypatch):
    # The shared kernel's per-gene sums leave rounding residue of either sign (-3.7e-17 for
    # identical cells); the family keeps q >= 0, as the retired private kernel did.
    from cell_eval2 import context as ctx

    def residue(*args, **kwargs):
        return np.zeros(1), np.array([[-3.7e-17, 0., 2.]])

    monkeypatch.setattr(ctx, 'cell_mean_jackknife', residue)
    _, q = ctx._cell_mean_moments(np.ones((3, 3)), np.zeros(3, dtype=int), 1, target_sum=1e4)
    np.testing.assert_array_equal(q, [[0., 0., 2.]])


def test_identical_cells_have_nonnegative_variances():
    # Identical cells have zero jackknife variance; whatever the residue's sign, none is negative.
    X = np.tile(np.array([1., 2., 3., 4.]), (3, 1))
    _, q = _cell_mean_moments(X, np.zeros(3, dtype=int), 1, target_sum=1e4)
    assert (q >= 0).all()
    np.testing.assert_allclose(q, 0, atol=1e-15)


def test_unsigned_group_codes_match_signed():
    # NumPy 1.26 (the package floor) refuses np.bincount on uint64; any integer dtype is valid here.
    X = np.random.default_rng(0).poisson(2., (8, 5))
    codes = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    for a, b in zip(_cell_mean_moments(X, codes.astype(np.uint64), 2, target_sum=1e4),
                    _cell_mean_moments(X, codes, 2, target_sum=1e4)):
        np.testing.assert_array_equal(a, b)


def test_zero_gene_in_group():
    m, q = _cell_mean_moments(np.array([[1, 0], [2, 0]]), np.zeros(2, dtype=int), 1, target_sum=1e4)
    assert m[0, 1] == q[0, 1] == 0


def test_csr_is_not_converted_whole_and_matches_old_formula(monkeypatch):
    X = sparse.csr_matrix(np.array([[1, 2, 0], [4, 0, 1], [0, 3, 2], [2, 1, 4]], dtype=np.float32))
    before = X.copy()
    conversions = []
    original = sparse.csr_matrix.__init__

    def spy(self, arg1, *args, **kwargs):
        if arg1 is X:
            conversions.append(kwargs.get('dtype'))
        original(self, arg1, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, '__init__', spy)
    means, q = _cell_mean_moments(X, np.array([0, 1, 0, 1]), 2, target_sum=5e4)
    # Saved from the original whole-matrix float64 implementation, at ts 5e4.
    np.testing.assert_array_equal(means, [
        [9.028138807982804, 10.363051460363332, 9.210440366976517],
        [10.20890604351392, 8.18100091560234, 9.867171758872844]])
    np.testing.assert_array_equal(q, [
        [23.625558706324593, 0.0027750339723994766, 24.52001400743382],
        [0.2650058712287813, 19.687005053107963, 0.2754975074116709]])
    np.testing.assert_array_equal(X.toarray(), before.toarray())
    assert not conversions, 'the full CSR matrix must not be converted'
