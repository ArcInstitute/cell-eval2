"""Cell-space profiles, fitted pool emission, and template-depth tile emission."""
from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from cell_eval2 import baseline as b
from cell_eval2.config import EvalConfig
from cell_eval2.moments import cell_fractions


def _adata(X, labels, *, input_type="counts"):
    X = np.asarray(X, dtype=np.float64)
    if input_type == "lognorm":
        X = np.log1p(X)
    return ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({"target": labels},
                     index=[f"c{i}" for i in range(len(labels))]),
                     var=pd.DataFrame(index=[f"g{i}" for i in range(X.shape[1])]))


def _mean(X):
    return np.asarray(cell_fractions(X).mean(axis=0)).ravel()


def _emit(pool, target):
    pool = np.asarray(pool, dtype=float)
    template = _adata(np.vstack([pool, np.ones((200, pool.shape[1]))]),
                      ["ctrl"] * len(pool) + ["g0"] * 200)
    profile = b.GenericProfile(np.array(target), np.array(template.var_names), 1, False, 0,
                               space="fractions")
    pred = b.build_baseline_prediction(profile, template, pert_col="target", control="ctrl")
    X = pred.X[len(pool):]
    assert np.isfinite(X.data).all()
    assert (np.asarray(X.sum(1)).ravel() > 0).all()
    return pred.uns["baseline_emission"]


def test_the_fraction_profile_is_renormalized_after_exclusion():
    real = _adata([[1, 1], [1, 9], [9, 1]], ["ctrl", "g0", "g1"])
    p = b.generic_response_profile(real, pert_col="target", control="ctrl", space="fractions")
    np.testing.assert_allclose(p.values, [.5, .5], rtol=1e-12)
    assert p.n_excluded == 2
    assert p.space == "fractions" and p.input_type == "counts"


@pytest.mark.parametrize("excluded_counts", [[1, 2], [1, 3, 9]])
def test_excluded_fraction_contributions_leave_exact_zeros(excluded_counts):
    labels = [f"construct{i}" for i in range(len(excluded_counts))]
    real = _adata([[1, 0], [0, 1]] + [[x, 10 - x] for x in excluded_counts] + [[0, 10]],
                  ["ctrl", "ctrl", *labels, "g1"])
    profile = b.generic_response_profile(
        real, pert_col="target", control="ctrl", space="fractions",
        target_gene_map={label: "g0" for label in labels},
    )
    assert profile.values[0] == 0.0
    np.testing.assert_array_equal(profile.values, [0.0, 1.0])
    assert profile.n_excluded == len(excluded_counts) + 1
    scale, diagnostics = b._fit_fraction_scale(real.X[:2], profile.values)
    np.testing.assert_array_equal(scale, [0.0, 1.0])
    assert diagnostics["n_control_off_support_excluded"] == 1
    assert diagnostics["fit_converged"]


def test_the_fit_matches_a_reachable_target():
    pool = np.array([[2, 4, 7], [8, 2, 1], [1, 8, 2]], dtype=float)
    target = _mean(np.array([[8, 4, 2], [6, 5, 2]], dtype=float))
    s, d = b._fit_fraction_scale(pool, target)
    assert d["fit_converged"]
    assert d["fit_l1_residual"] <= 1e-6
    assert np.abs(_mean(pool * s) - target).sum() <= 1e-6
    np.testing.assert_allclose((pool * s).sum(), pool.sum(), rtol=1e-12)


def test_an_unreachable_composition_is_reported_not_forced(caplog):
    pool = [[1, 0], [0, 1]]
    _, d = b._fit_fraction_scale(pool, [.9, .1])
    assert d["fit_converged"] is False
    assert d["fit_stop"] == "stagnated"
    assert d["fit_iterations"] <= 21
    assert d["fit_l1_residual"] == pytest.approx(.8, abs=1e-6)
    assert "stagnated" in caplog.text and "residual" in caplog.text
    _emit(pool, [.9, .1])


def test_a_collapsing_coordinate_never_emits_a_zero_row():
    pool = [[1, 0, 0]] + [[0, 1, 0]] * 8 + [[0, 1, 1]]
    d = _emit(pool, [1e-6, .8, .199999])
    assert d["fit_stop"] in {"ineligible", "stagnated", "converged"}


def test_the_selected_iterate_keeps_the_pool_total():
    pool = np.array([[10, 0], [0, 1]])
    s, d = b._fit_fraction_scale(pool, [.9, .1])
    assert d["fit_stop"] == "stagnated"
    np.testing.assert_allclose((pool * s).sum(), 11., rtol=1e-12)


def test_unreachable_genes_are_reported_and_the_rest_renormalized():
    pool = np.array([[1, 2, 0], [3, 1, 0]])
    s, d = b._fit_fraction_scale(pool, [.3, .5, .2])
    assert d["profile_mass_unreachable"] == pytest.approx(.2)
    assert d["n_genes_control_zero"] == 1
    assert d["genes_control_zero"] == [2]
    assert np.abs(_mean(pool * s) - [.375, .625, 0]).sum() <= 1e-6


def test_cells_that_would_emit_zero_rows_leave_the_pool():
    d = _emit([[0, 0, 0], [0, 0, 3], [2, 1, 0], [1, 2, 0]], [.4, .6, 0])
    assert d["n_control_zero_library_excluded"] == 1
    assert d["n_control_off_support_excluded"] == 1


@pytest.mark.parametrize("pool,target", [([[1, 2]], [0, 0]), ([[1, 0]], [0, 1]),
                                         (np.empty((0, 2)), [.5, .5]),
                                         ([[1, 0], [0, 1]], [1e-50, 1])])
def test_degenerate_targets_raise(pool, target):
    with pytest.raises(ValueError):
        b._fit_fraction_scale(pool, target)


@pytest.mark.parametrize("input_type", ["counts", "lognorm"])
def test_tile_carries_the_target_at_each_template_depth(input_type):
    raw = np.array([[2, 4], [1, 9], [20, 2], [0, 0]], dtype=float)
    template = _adata(raw, ["ctrl", "g0", "g1", "g1"], input_type=input_type)
    target = np.array([.3, .7])
    profile = b.GenericProfile(target, np.array(template.var_names), 2, False, 0,
                               space="fractions", input_type=input_type)
    with pytest.warns(DeprecationWarning):
        pred = b.build_constant_prediction(profile, template, pert_col="target", control="ctrl")
    emitted = np.expm1(pred.X) if input_type == "lognorm" else pred.X
    np.testing.assert_allclose(emitted[1:3] / emitted[1:3].sum(1)[:, None],
                               np.tile(target, (2, 1)), rtol=1e-6)
    np.testing.assert_allclose(emitted.sum(1), raw.sum(1), rtol=1e-6)
    np.testing.assert_array_equal(pred.X[0], template.X.toarray()[0].astype(np.float32))
    assert (pred.X[3] == 0).all()
    if input_type == "lognorm":
        with pytest.raises(ValueError, match="counts"):
            b.build_baseline_prediction(profile, template, pert_col="target", control="ctrl")


def test_group_sum_baselines_are_unchanged(counts_bundle_inputs, tmp_path):
    _, real, _ = counts_bundle_inputs
    cfg = EvalConfig(expr_pseudobulk="group_sum", metrics=["delta_mse"], device="cpu")
    result = b.build_generic_baseline(real, config=cfg, seed=17, save_pred=str(tmp_path / "pred.h5ad"))
    profile = b.generic_response_profile(real, pert_col=cfg.pert_col, control=cfg.control,
                                         space="counts")
    expected = b.build_baseline_prediction(profile, real, pert_col=cfg.pert_col,
                                            control=cfg.control, seed=17)
    got = ad.read_h5ad(tmp_path / "pred.h5ad")
    np.testing.assert_array_equal(
        got.X.toarray() if sp.issparse(got.X) else got.X,
        expected.X.toarray() if sp.issparse(expected.X) else expected.X)
    assert result.meta["profile_space"] == "counts"


def test_a_cell_mean_baseline_builds_and_scores(counts_bundle_inputs):
    _, real, _ = counts_bundle_inputs
    cfg = EvalConfig(expr_pseudobulk="cell_mean", device="cpu",
                     metrics=["expr_mse_unbiased_capped_norm", "delta_mse", "delta_pearson"])
    result = b.build_generic_baseline(real, config=cfg)
    assert result.meta["comparator"] == "cell_mean_lognorm"
    assert result.meta["profile_space"] == "fractions"
    assert np.isfinite(result.agg.filter(result.agg["statistic"] == "mean")
                       .select(result.meta["metrics"]).to_numpy()).all()
    # The cell-mean switch is inert for v1, including profile selection.
    v1 = replace(EvalConfig.v1(), expr_pseudobulk="cell_mean", metrics=["expr_mae"], device="cpu")
    assert b.build_generic_baseline(real, config=v1, emit="tile").meta["profile_space"] == "counts"


def test_iteration_limit_returns_the_best_normalized_eligible_scale(caplog):
    pool = np.array([[2, 4, 7], [8, 2, 1], [1, 8, 2]], dtype=float)
    target = np.array([.7, .2, .1])
    expected = target / _mean(pool)
    expected *= pool.sum() / (pool * expected).sum()
    s, d = b._fit_fraction_scale(sp.csr_matrix(pool), target, max_iter=1)
    np.testing.assert_allclose(s, expected, rtol=1e-12)
    assert d["fit_stop"] == "max_iter" and d["fit_iterations"] == 1
    assert not d["fit_converged"]
    assert "max_iter" in caplog.text
    assert d["fit_l1_residual"] == pytest.approx(np.abs(_mean(pool * s) - target).sum())


def test_lognorm_fraction_profiles_recover_counts_and_zero_mass_is_refused():
    X = [[1, 1], [1, 9], [9, 1]]
    profiles = [b.generic_response_profile(
        _adata(X, ["ctrl", "g0", "g1"], input_type=kind), pert_col="target", control="ctrl",
        space="fractions", input_type=kind) for kind in ("counts", "lognorm")]
    np.testing.assert_allclose(profiles[0].values, profiles[1].values, rtol=1e-12)
    with pytest.raises(ValueError, match="mass"):
        b.generic_response_profile(_adata(np.zeros((3, 2)), ["ctrl", "g0", "g1"]),
                                   pert_col="target", control="ctrl", space="fractions")


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_tile_blocks_rows_and_sums_duplicate_lognorm_coordinates(monkeypatch, fmt):
    """Copilot, #439: the fraction tile works in row blocks, and a duplicate lognorm coordinate
    (stored a and b) carries depth expm1(a + b), not expm1(a) + expm1(b). A CSR template is
    sliced through its indptr (Gemini, #439), other formats through scipy; either way the
    template itself is left untouched."""
    a, b_ = np.log1p(3.0), np.log1p(5.0)
    # row 1 stores (a, b_) at the SAME coordinate (gene 0) plus log1p(4) at gene 1
    data = np.array([np.log1p(2.0), np.log1p(2.0), a, b_, np.log1p(4.0), np.log1p(6.0),
                     np.log1p(1.0)])
    indices = np.array([0, 1, 0, 0, 1, 0, 1])
    indptr = np.array([0, 2, 5, 7])
    X = sp.csr_matrix((data, indices, indptr), shape=(3, 2))
    X = {"csr": X, "csc": X.tocsc(), "dense": X.toarray()}[fmt]
    template = ad.AnnData(X=X, obs=pd.DataFrame({"target": ["ctrl", "g0", "g1"]},
                                                index=["c0", "c1", "c2"]),
                          var=pd.DataFrame(index=["g0", "g1"]))
    before = ([template.X.data.copy(), template.X.indices.copy(), template.X.indptr.copy()]
              if fmt != "dense" else [template.X.copy()])
    target = np.array([.25, .75])
    profile = b.GenericProfile(target, np.array(template.var_names), 2, False, 0,
                               space="fractions", input_type="lognorm")
    monkeypatch.setattr(b, "_TILE_BLOCK_ROWS", 1)
    with pytest.warns(DeprecationWarning):
        pred = b.build_constant_prediction(profile, template, pert_col="target", control="ctrl")
    after = ([template.X.data, template.X.indices, template.X.indptr]
             if fmt != "dense" else [template.X])
    for got, want in zip(after, before):
        np.testing.assert_array_equal(got, want)
    depth_row1 = np.expm1(a + b_) + 4.0
    np.testing.assert_allclose(np.expm1(pred.X[1]).sum(), depth_row1, rtol=1e-6)
    np.testing.assert_allclose(np.expm1(pred.X[1]) / depth_row1, target, rtol=1e-6)
    np.testing.assert_allclose(np.expm1(pred.X[2]).sum(), 7.0, rtol=1e-6)
