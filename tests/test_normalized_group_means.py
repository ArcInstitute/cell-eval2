"""normalized_group_means: per-group means of normalized cells, the `cell_mean` baseline helper."""
import inspect

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import cell_eval2
from cell_eval2 import EvalConfig, normalized_group_means
from cell_eval2.prep import pseudobulk_cell_mean


def _adata(X, labels, *, csr=False):
    obs = pd.DataFrame({"target": labels}, index=[f"c{i}" for i in range(X.shape[0])])
    var = pd.DataFrame(index=[f"g{j}" for j in range(X.shape[1])])
    return ad.AnnData(X=sparse.csr_matrix(X) if csr else X, obs=obs, var=var)


def _data():
    """30 cells x 7 genes of counts in 3 groups, rows shuffled; no zero-library cell."""
    rng = np.random.default_rng(0)
    X = rng.poisson(1.5, (30, 7)).astype(np.float32)
    X[X.sum(1) == 0, 0] = 1
    labels = np.array(["non-targeting"] * 12 + ["A"] * 10 + ["B"] * 8)
    order = rng.permutation(len(X))
    return X[order], labels[order]


def _brute(X, labels, ts):
    X = np.asarray(X, dtype=np.float64)
    L = X.sum(1, keepdims=True)
    F = np.divide(X, L, out=np.zeros_like(X), where=L > 0)
    groups = np.unique(labels)
    return groups, np.stack([ts * F[labels == g].mean(0) for g in groups])


@pytest.mark.parametrize("csr", [False, True])
@pytest.mark.parametrize("ts", [1e4, 2500.0])
def test_matches_the_definition(csr, ts):
    X, labels = _data()
    X[3] = 0  # a zero-library cell contributes zeros and still counts in its group
    before = X.copy()
    adata = _adata(X, labels, csr=csr)
    got = normalized_group_means(adata, "target", target_sum=ts)
    groups, expected = _brute(X, labels, ts)
    assert list(got.index) == list(groups) == ["A", "B", "non-targeting"]
    assert got.index.name == "target"
    assert list(got.columns) == list(adata.var_names)
    assert (got.dtypes == np.float64).all()
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-12)
    np.testing.assert_array_equal(adata.X.toarray() if csr else adata.X, before)


@pytest.mark.parametrize("input_type", ["counts", "lognorm"])
@pytest.mark.parametrize("ts", [1e4, 5e4])
def test_log1p_is_the_metrics_pseudobulk_bit_for_bit(input_type, ts):
    X, labels = _data()
    if input_type == "lognorm":
        X = np.log1p(1e4 * X / X.sum(1, keepdims=True))
    adata = _adata(X, labels, csr=True)
    got = normalized_group_means(adata, "target", target_sum=ts, input_type=input_type)
    perts, means = pseudobulk_cell_mean(adata, "target", cell_mean_target_sum=ts,
                                        input_type=input_type)
    assert list(got.index) == list(perts)
    np.testing.assert_array_equal(np.log1p(got.to_numpy()), means)


def test_the_default_target_sum_is_the_metrics_default():
    default = inspect.signature(normalized_group_means).parameters["target_sum"].default
    assert default == EvalConfig().cell_mean_target_sum == 1e4


def test_lognorm_input_gives_the_counts_profiles():
    X, labels = _data()
    X[3] = 0
    X = X.astype(np.float64)
    L = X.sum(1, keepdims=True)
    logged = np.log1p(np.divide(37.5 * X, L, out=np.zeros_like(X), where=L > 0))
    counts = normalized_group_means(_adata(X, labels), "target")
    lognorm = normalized_group_means(_adata(logged, labels), "target", input_type="lognorm")
    np.testing.assert_allclose(lognorm.to_numpy(), counts.to_numpy(), rtol=1e-12)


def test_a_baseline_built_from_the_means_passes_the_check_and_a_log_space_one_fails():
    X, labels = _data()
    target = normalized_group_means(_adata(X, labels), "target")
    rng = np.random.default_rng(1)
    reps = 6
    depths = rng.uniform(500, 5000, size=(len(target), reps, 1))
    groups = np.repeat(target.index.to_numpy(), reps)

    def emit(profiles):  # each emitted cell = the group's profile at its own depth
        fractions = profiles / profiles.sum(1, keepdims=True)
        return (fractions[:, None, :] * depths).reshape(-1, X.shape[1])

    check = normalized_group_means(_adata(emit(target.to_numpy()), groups), "target")
    np.testing.assert_allclose(check.to_numpy(), target.to_numpy(), rtol=1e-12)

    F = X / X.sum(1, keepdims=True)
    log_space = np.stack([np.expm1(np.log1p(1e4 * F[labels == g]).mean(0))
                          for g in target.index])
    miss = normalized_group_means(_adata(emit(log_space), groups), "target").to_numpy()
    gap = np.abs(miss - target.to_numpy()).sum(1) / target.to_numpy().sum(1)
    assert (gap > 0.01).all()


def test_labels_are_sorted_strings_and_unused_categories_are_dropped():
    X, labels = _data()
    numbers = np.select([labels == "A", labels == "B"], [10, 2], default=1)
    assert list(normalized_group_means(_adata(X, numbers), "target").index) == ["1", "10", "2"]
    cats = pd.Categorical(labels, categories=["A", "B", "non-targeting", "unused"])
    got = normalized_group_means(_adata(X, cats), "target")
    assert list(got.index) == ["A", "B", "non-targeting"]


def test_a_group_with_a_zero_library_cell_has_less_mass_than_a_tiled_baseline_can_emit():
    source = np.array([[1.0, 1.0], [0.0, 0.0]])
    target = normalized_group_means(_adata(source, ["p", "p"]), "target")
    np.testing.assert_allclose(target.to_numpy(), [[2500.0, 2500.0]])
    tiled = target.to_numpy() / 1e4 * np.array([[300.0], [700.0]])
    check = normalized_group_means(_adata(tiled, ["p", "p"]), "target")
    np.testing.assert_allclose(check.to_numpy(), [[5000.0, 5000.0]])


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "1e4", None])
def test_refuses_a_bad_target_sum(bad):
    X, labels = _data()
    with pytest.raises(ValueError, match="target_sum"):
        normalized_group_means(_adata(X, labels), "target", target_sum=bad)


def test_refuses_a_missing_column_missing_labels_and_an_unknown_input_type():
    X, labels = _data()
    adata = _adata(X, labels)
    with pytest.raises(KeyError, match="no column"):
        normalized_group_means(adata, "missing")
    with pytest.raises(ValueError, match="input_type"):
        normalized_group_means(adata, "target", input_type="raw")
    holes = labels.astype(object)
    holes[0] = None
    with pytest.raises(ValueError, match="missing labels"):
        normalized_group_means(_adata(X, holes), "target")


def test_exported_from_the_package():
    assert "normalized_group_means" in cell_eval2.__all__
    assert cell_eval2.normalized_group_means is normalized_group_means
