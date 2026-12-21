import warnings

import numpy as np
import pytest
from scipy import sparse

from cell_eval2.moments import (
    cell_fractions, group_fraction_sums, cell_mean_means, cell_mean_jackknife,
    cell_mean_jackknife_update, cell_mean_jackknife_finalize, cell_mean_moments,
)


def _brute(X, ts=1e4, input_type="counts"):
    X = np.asarray(X, dtype=np.float64)
    if input_type == "lognorm":
        X = np.expm1(X)
    L = X.sum(1, keepdims=True)
    F = np.divide(X, L, out=np.zeros_like(X), where=L > 0)
    n = len(F)
    if n < 2:
        return np.log1p(ts * F.mean(0)), np.zeros(X.shape[1])
    loo = np.array([np.log1p(ts * np.delete(F, i, 0).mean(0)) for i in range(n)])
    return np.log1p(ts * F.mean(0)), (n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0)


def _data():
    X = np.random.default_rng(0).poisson(1.5, (24, 11))
    codes = np.repeat(np.arange(3), [2, 5, 17])
    order = np.random.default_rng(1).permutation(len(X))
    return X[order], codes[order]


@pytest.mark.parametrize("fmt", ["dense", "csr", "csc", "coo"])
def test_means_and_both_jackknives_match_brute_force(fmt):
    X, codes = _data()
    matrix = X if fmt == "dense" else getattr(sparse, f"{fmt}_matrix")(X)
    sums, counts, sumsq = group_fraction_sums(matrix, codes, 3)
    means = cell_mean_means(sums, counts, 1e4)
    jk, q = cell_mean_jackknife(matrix, codes, 3, sums, counts, 1e4, per_gene=True)
    s1, s2 = np.zeros_like(sums), np.zeros_like(sums)
    F = cell_fractions(matrix)
    for start in range(0, len(X), 4):
        assert cell_mean_jackknife_update(s1, s2, F[start:start+4], codes[start:start+4],
                                          sums, counts, 1e4) == min(4, len(X)-start)
    block_jk, block_q = cell_mean_jackknife_finalize(s1, s2, counts, per_gene=True)
    for p in range(3):
        m_ref, q_ref = _brute(X[codes == p])
        np.testing.assert_allclose(means[p], m_ref, rtol=1e-10)
        for actual in (q[p], block_q[p]):
            np.testing.assert_allclose(actual, q_ref, rtol=1e-10, atol=1e-14)
        for actual in (jk[p], block_jk[p]):
            np.testing.assert_allclose(actual, q_ref.sum(), rtol=1e-10)
        np.testing.assert_allclose(sumsq[p], F[codes == p].power(2).sum())


def test_lognorm_input_recovers_the_counts_fractions():
    X, codes = _data()
    logged = np.log1p(37.5 * X / X.sum(1, keepdims=True))
    for a, b in zip(group_fraction_sums(X, codes, 3),
                    group_fraction_sums(logged, codes, 3, input_type="lognorm")):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    for a, b in zip(cell_mean_moments(X, codes, 3, target_sum=1e4),
                    cell_mean_moments(logged, codes, 3, target_sum=1e4, input_type="lognorm")):
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_singleton_and_all_zero_groups():
    X = np.array([[1, 3], *([[0, 0]] * 4), [0, 0], [2, 1], [1, 4]])
    codes = np.array([0, 1, 1, 1, 1, 2, 2, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sums, counts, _ = group_fraction_sums(X, codes, 4)
        means = cell_mean_means(sums, counts, 1e4)
        jk, q = cell_mean_jackknife(X, codes, 4, sums, counts, 1e4, per_gene=True)
    assert counts.tolist() == [1, 4, 3, 0]
    assert jk[0] == jk[1] == jk[3] == 0
    assert not q[[0, 1, 3]].any()
    assert not means[[1, 3]].any()
    assert all(np.isfinite(a).all() for a in (means, jk, q))
    np.testing.assert_allclose(means[2], _brute(X[codes == 2])[0])


def test_rows_coded_minus_one_are_excluded():
    X, codes = _data()
    with_extra = np.vstack([X, np.full((1, X.shape[1]), 100)])
    for a, b in zip(cell_mean_moments(X, codes, 3, target_sum=1e4),
                    cell_mean_moments(with_extra, np.r_[codes, -1], 3, target_sum=1e4)):
        np.testing.assert_array_equal(a, b)


def test_duplicate_csr_coordinates_are_summed_on_a_copy():
    X = sparse.csr_matrix(([1., 2., 4.], [0, 0, 1], [0, 3]), shape=(1, 2))
    np.testing.assert_array_equal(cell_fractions(X).toarray(), [[3/7, 4/7]])
    assert X.nnz == 3
    assert X.data.tolist() == [1., 2., 4.]


def test_parity_with_the_context_family_private_kernel():
    from cell_eval2.context import _cell_mean_moments
    X, codes = _data()
    m_new, q_new = cell_mean_moments(X, codes, 3, target_sum=5e4)
    m_ctx, q_ctx = _cell_mean_moments(X, codes, 3, target_sum=5e4)
    np.testing.assert_allclose(m_new, m_ctx, rtol=1e-9, atol=0)
    np.testing.assert_allclose(np.maximum(q_new, 0), q_ctx, rtol=1e-9, atol=1e-15)


def test_the_scalar_is_the_clamped_sum_of_the_terms():
    s1 = np.array([[1., 2.]])
    s2 = np.array([[0.5 - 1e-15, 3.]])
    jk, q = cell_mean_jackknife_finalize(s1, s2, np.array([2.]), per_gene=True)
    assert q[0, 0] < 0  # terms are deliberately NOT clamped
    np.testing.assert_array_equal(jk, np.maximum(q.sum(1), 0))


@pytest.mark.parametrize("target", [0, -1, np.nan, np.inf])
def test_cell_mean_means_refuses_a_bad_target(target):
    with pytest.raises(ValueError):
        cell_mean_means(np.ones((1, 2)), np.array([2]), target)
