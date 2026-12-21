from dataclasses import replace
import inspect
import itertools
import logging

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import pytest

from cell_eval2 import cli, norm, prep, run, partition_inmem
from cell_eval2.baseline import config_digest
from cell_eval2.cache import CacheStore, config_hash
from cell_eval2.catalog import CATALOG, resolve_metrics
from cell_eval2.config import EvalConfig
from cell_eval2.moments import (group_fraction_sums, cell_mean_means, cell_mean_jackknife,
                                correction_for, correction_per_gene_for)
from cell_eval2.settings import build_settings, settings_to_config

CM = "cell_mean_lognorm"


def _cfg(**kw):
    return EvalConfig(**{"expr_pseudobulk": "cell_mean", "device": "cpu",
                         "metrics": ["delta_mse"], **kw})


def _mixed():
    rng = np.random.default_rng(12)
    y = rng.poisson(rng.uniform(1, 10, (80, 40))).astype(float)
    labels = np.repeat(["non-targeting", "G0", "G1", "G2"], 20)
    obs = pd.DataFrame({"target": labels}, index=[f"c{i}" for i in range(80)])
    var = pd.DataFrame(index=[f"G{i}" for i in range(30)])
    a = ad.AnnData(y[:, :30].copy(), obs=obs, var=var)
    b = ad.AnnData(np.log1p(1e4 * y / y.sum(1, keepdims=True))[:, :30], obs=obs, var=var)
    real = ad.AnnData(rng.poisson(5, (80, 30)).astype(float), obs=obs, var=var)
    return a, b, real


def test_resolution_matrix(caplog):
    for version, pred, real, mode in itertools.product(
            ["v1", "v2"], norm.INPUT_TYPES, norm.INPUT_TYPES, ["group_sum", "cell_mean"]):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            got = norm.resolve_comparator(version=version, pred_input_type=pred,
                                          real_input_type=real, expr_pseudobulk=mode)
        want = ("lognorm" if version == "v1" else CM if mode == "cell_mean"
                else "bulk_lognorm" if pred == real == "counts" else "lognorm")
        assert got == want
        assert bool(caplog.records) == (version == "v2" and mode == "group_sum" and pred != real)
    with pytest.raises(ValueError, match="expr_pseudobulk"):
        norm.resolve_comparator(version="v2", pred_input_type="counts", real_input_type="counts",
                                expr_pseudobulk="junk")


def test_expr_pseudobulk_defaults_to_the_config_default():
    # A caller written for 0.22.0 passes only the version and the input types (arcbench-nf's
    # scorer wrapper does): it must keep working and get the default config's comparator.
    default = inspect.signature(norm.resolve_comparator).parameters["expr_pseudobulk"].default
    assert default == EvalConfig().expr_pseudobulk == "cell_mean"
    for version, pred, real in itertools.product(["v1", "v2"], norm.INPUT_TYPES, norm.INPUT_TYPES):
        assert norm.resolve_comparator(version=version, pred_input_type=pred,
                                       real_input_type=real) == norm.resolve_comparator(
            version=version, pred_input_type=pred, real_input_type=real,
            expr_pseudobulk=EvalConfig().expr_pseudobulk)
    assert norm.resolve_comparator(version="v2", pred_input_type="counts",
                                   real_input_type="counts") == CM


def test_the_in_ram_bulks_are_the_kernel(synthetic_counts_pair):
    _, real = synthetic_counts_pair
    bulks, moms = run._side_bulks(real, fp=None, store=None, norms=[CM], cfg=_cfg(), side="real",
                                  moment_norms={CM})
    perts, codes = np.unique(real.obs.target.astype(str), return_inverse=True)
    sums, counts, _ = group_fraction_sums(real.X, codes, len(perts))
    np.testing.assert_array_equal(bulks[CM][0], perts)
    np.testing.assert_allclose(bulks[CM][1], cell_mean_means(sums, counts, 1e4), rtol=1e-12)
    np.testing.assert_allclose(moms[CM].jk,
                              cell_mean_jackknife(real.X, codes, len(perts), sums, counts, 1e4),
                              rtol=1e-12)


def test_lognorm_normalized_over_a_wider_panel_scores_as_its_counts(caplog):
    a, b, real = _mixed()
    names, _ = resolve_metrics("full", version="v2")
    cfg = _cfg(autodetect_input_type=True,
               metrics=[n for n in names if CATALOG[n].kind == "anndata"])
    first, fa = run._compute_metrics_with_facts(a, real, config=cfg)
    second, fb = run._compute_metrics_with_facts(b, real, config=cfg)
    assert fa.input_type_pred == fa.input_type_real == fb.input_type_real == "counts"
    assert fb.input_type_pred == "lognorm"
    assert fa.comparator == fb.comparator == CM
    cols = ["metric", "perturbation"]
    np.testing.assert_allclose(first.sort(cols)["value"], second.sort(cols)["value"], rtol=1e-9)
    assert "#288" not in caplog.text and "#193" not in caplog.text
    assert "library scale" not in caplog.text and "falls back" not in caplog.text


def test_the_mixed_scale_warning_fires_only_on_the_lognorm_comparator(caplog):
    _, b, real = _mixed()
    for mode, ts in [("group_sum", 1e6), ("cell_mean", 1e6), ("group_sum", None)]:
        caplog.clear()
        _, facts = run._compute_metrics_with_facts(
            b, real, config=_cfg(expr_pseudobulk=mode, target_sum=ts, autodetect_input_type=True))
        assert facts.comparator == (CM if mode == "cell_mean" else "lognorm")
        assert ("target_sum=None" in caplog.text) == (mode == "group_sum" and ts is not None)


@pytest.mark.parametrize("mode,comparator", [("group_sum", CM), ("cell_mean", "bulk_lognorm"),
                                             ("cell_mean", "lognorm")])
def test_a_one_sided_comparator_must_match_the_config(mode, comparator, synthetic_counts_pair, tmp_path):
    cfg = _cfg(expr_pseudobulk=mode, cache_real=str(tmp_path))
    with pytest.raises(ValueError):
        partition_inmem._one_sided_comparator(cfg.metrics, comparator, cfg=cfg, caller="test",
                                              fallback="lognorm", effective_input_type="counts")
    with pytest.raises(ValueError):
        run.precompute_cache(synthetic_counts_pair[1], side="real", config=cfg, comparator=comparator)


def _de_table():
    return pl.DataFrame({"target": ["GENE1", "GENE1", "GENE2", "GENE2", "GENE3", "GENE3"],
                         "feature": ["g0", "g1"] * 3, "p_adj": [0.001, 0.002] * 3,
                         "p_value": [0.001, 0.002] * 3, "log2_fold_change": [1., 2.] * 3})


def test_precompute_cache_warms_de_only_under_cell_mean(tmp_path, synthetic_pair, monkeypatch):
    pred, real = synthetic_pair
    de = _de_table()
    cfg = _cfg(metrics=["overlap_at_N"], input_type="lognorm", cache_real=str(tmp_path / "r"),
               cache_pred=str(tmp_path / "p"))
    run.precompute_cache(real, side="real", de=de, config=cfg)
    calls = []
    original = run.rank_de_side
    def spy(*a, **kw):
        calls.append(1)
        return original(*a, **kw)
    monkeypatch.setattr(run, "rank_de_side", spy)
    run.compute_metrics(pred, real, de_pred=de, de_real=de, config=cfg)
    assert calls == [1]


def test_a_de_only_partition_keeps_its_inert_fallback(tmp_path, synthetic_counts_pair, monkeypatch):
    pred, real = synthetic_counts_pair
    monkeypatch.setattr(partition_inmem, "_resolve_backend", lambda _: "gpudge")
    monkeypatch.setattr(partition_inmem, "compute_de", lambda *a, **kw: _de_table())
    cfg = _cfg(metrics=["overlap_at_N"])
    root = str(tmp_path / "bundle")
    partition_inmem.build_reference(real, config=cfg, cache_dir=root, control_format="h5ad")
    piece = pred[pred.obs.target.astype(str) != cfg.control].copy()
    assert partition_inmem.score_piece(piece, root, config=cfg).height > 0


@pytest.mark.parametrize("input_type,target", [("counts", 10), ("lognorm", None)])
def test_mass_ratio_is_one_under_cell_mean(input_type, target):
    a, b, _ = _mixed()
    data = a if input_type == "counts" else b
    cfg = _cfg(metrics=["expr_real_mass_ratio"], input_type=input_type, target_sum=target,
               cell_mean_target_sum=25000)
    result = run.compute_metrics(data, data, config=cfg)
    np.testing.assert_allclose(result["value"], 1., rtol=1e-12)
    assert run._mass_target(cfg, CM) == 25000
    assert run._mass_target(cfg, "bulk_lognorm") == cfg.bulk_target_sum
    assert run._mass_target(cfg, "lognorm") == target


def test_the_active_target_sum_enters_the_identity():
    a, b = _cfg(), _cfg(cell_mean_target_sum=25000)
    assert config_hash(a.to_dict()) != config_hash(b.to_dict())
    assert config_digest(a, comparator=CM) != config_digest(b, comparator=CM)
    assert config_hash(cli._apply_set_overrides(a, ["cell_mean_target_sum=1e4"]).to_dict()) == config_hash(a.to_dict())


def test_a_warm_cache_is_not_reused_across_cell_mean_target_sums(tmp_path, synthetic_counts_pair, monkeypatch):
    _, real = synthetic_counts_pair
    store = CacheStore(str(tmp_path))
    seen = []
    original = store.get_or_compute
    def spy(key, **kw):
        seen.append((key, kw["params"].copy()))
        return original(key, **kw)
    monkeypatch.setattr(store, "get_or_compute", spy)
    for ts in (1e4, 2.5e4):
        out = run._side_bulks(real, fp="same", store=store, norms=[CM],
                              cfg=_cfg(cell_mean_target_sum=ts), side="real")
        expected = prep.pseudobulk_cell_mean(real, "target", cell_mean_target_sum=ts, input_type="counts")
        np.testing.assert_allclose(out[CM][1], expected[1], rtol=1e-12)
    run._side_bulks(real, fp="same", store=store, norms=["bulk_lognorm"],
                    cfg=_cfg(expr_pseudobulk="group_sum"), side="real")
    assert "cell_mean_target_sum" not in seen[-1][1]
    assert [p["cell_mean_target_sum"] for _, p in seen[:-1]] == [1e4, 2.5e4]


def test_the_correction_reads_the_cell_mean_jackknife(synthetic_counts_pair):
    perts, means, mom = prep.pseudobulk_cell_mean_with_moments(
        synthetic_counts_pair[1], "target", cell_mean_target_sum=1e4, input_type="counts", per_gene_jk=True)
    np.testing.assert_array_equal(correction_for(mom, perts[::-1], means[::-1], comparator=CM), mom.jk[::-1])
    np.testing.assert_array_equal(correction_per_gene_for(mom, perts[::-1], comparator=CM, who="test"), mom.jk_gene[::-1])
    with pytest.raises(ValueError, match="jackknife"):
        correction_for(replace(mom, jk=None, jk_gene=None), perts, means, comparator=CM)


def test_the_metrics_refuse_anndata_input_under_cell_mean(synthetic_counts_pair):
    from cell_eval2.metrics.delta import mse_unbiased, mse_unbiased_capped, distance_unbiased
    data = synthetic_counts_pair[1]
    for fn in (mse_unbiased, mse_unbiased_capped, distance_unbiased):
        with pytest.raises(ValueError, match="precomputed bulks"):
            fn(pred=data, real=data, comparator=CM)


@pytest.mark.parametrize("input_type", ["counts", "lognorm"])
def test_precompute_cache_accepts_cell_mean_on_any_v2_side(input_type, tmp_path):
    a, b, _ = _mixed()
    cfg = _cfg(input_type=input_type, cache_real=str(tmp_path), metrics=["expr_mse_unbiased"])
    data = a if input_type == "counts" else b
    run.precompute_cache(data, side="real", config=cfg, comparator=CM)
    assert list(tmp_path.glob("pseudobulk_moments_cell_mean_lognorm*.npz"))
    assert partition_inmem._one_sided_comparator(cfg.metrics, CM, cfg=cfg, caller="test",
                                                fallback="lognorm", effective_input_type=input_type) == CM
    for mode in ("group_sum", "cell_mean"):
        v1 = replace(cfg, version="v1", expr_pseudobulk=mode, metrics=["delta_mse"])
        with pytest.raises(ValueError, match="requires version='v2'"):
            run.precompute_cache(data, side="real", config=v1, comparator=CM)
        with pytest.raises(ValueError, match="requires version='v2'"):
            partition_inmem._one_sided_comparator(cfg.metrics, CM, cfg=v1, caller="test", fallback="lognorm")
        assert partition_inmem._one_sided_comparator([], "lognorm", cfg=v1, caller="test", fallback="lognorm") == "lognorm"
    group = replace(cfg, expr_pseudobulk="group_sum")
    assert partition_inmem._one_sided_comparator([], "lognorm", cfg=group, caller="test", fallback="lognorm", effective_input_type="lognorm") == "lognorm"


def test_replay_refuses_a_cell_mean_document_without_its_target_sum(synthetic_counts_pair):
    # `metric_drift` is `internal:tools/metric_drift/`, on pytest's pythonpath here. `tools/**`
    # does not ship (PUBLISH_SET.txt), so in the public tree this test skips instead of breaking
    # collection.
    replay_config = pytest.importorskip("metric_drift.score_tree",
                                        exc_type=ModuleNotFoundError).replay_config
    _, facts = run._compute_metrics_with_facts(*synthetic_counts_pair, config=_cfg())
    settings = build_settings(facts)
    assert settings["expr_pseudobulk"] == "cell_mean" and settings["cell_mean_target_sum"] == 1e4
    settings.pop("cell_mean_target_sum")
    doc = {"schema_version": 1, "suite": {"name": "cell_eval2", "settings": settings}, "metrics": {}}
    with pytest.raises(ValueError, match="Missing setting: cell_mean_target_sum"):
        settings_to_config(doc)
    record = facts.config.to_dict()
    record.pop("metrics")
    record.pop("cell_mean_target_sum")
    with pytest.raises(SystemExit, match="Missing setting: cell_mean_target_sum"):
        replay_config(record, metrics=[])
    settings.pop("expr_pseudobulk")
    record.pop("expr_pseudobulk")
    assert settings_to_config(doc).expr_pseudobulk == "group_sum"
    assert replay_config(record, metrics=[]).expr_pseudobulk == "group_sum"
