from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sp

from cell_eval2.config import EvalConfig
from cell_eval2.gpu import resolve_device
from cell_eval2.gpu.bulk import GroupedMeanAccumulator
from cell_eval2.prep import pseudobulk_cell_mean, pseudobulk_cell_mean_with_moments
from cell_eval2.streaming_bulk import inmem_pseudobulk, _streaming_pseudobulk_cpu

CM = "cell_mean_lognorm"

def _score_via(driver, pred, real, *, cell_mean_target_sum, tmp_path, monkeypatch):
    from cell_eval2.config import EvalConfig

    cfg = EvalConfig(
        expr_pseudobulk="cell_mean", metrics=["delta_mse"], device="cuda" if driver == "gpu" else "cpu",
        cell_mean_target_sum=cell_mean_target_sum,
    )

    if driver in {"inmem_cpu", "gpu"}:
        from cell_eval2.run import compute_metrics

        scored = compute_metrics(pred, real, config=cfg)

    elif driver == "shard":
        pytest.importorskip("cellstream")
        from cellstream import write_sharded
        from cell_eval2.scale import score_streaming

        pred_path = tmp_path / "bulk-pred.shad"
        real_path = tmp_path / "bulk-real.shad"
        write_sharded(pred, pred_path, group_by="target", reference="non-targeting")
        write_sharded(real, real_path, group_by="target", reference="non-targeting")
        scored = score_streaming(pred_path, real_path, config=cfg)

    elif driver == "cell_layout":
        pytest.importorskip("cellstream")
        from cellstream.cell import write_cell_archive
        from cell_eval2.scale import score_streaming_cell

        pred_path = tmp_path / "bulk-pred-cell.shad"
        real_path = tmp_path / "bulk-real-cell.shad"
        pred_ref = (pred.obs["target"].astype(str) == "non-targeting").to_numpy()
        real_ref = (real.obs["target"].astype(str) == "non-targeting").to_numpy()
        write_cell_archive(
            pred, pred_path, group_by="target", reference=pred_ref, codec="zstd", overwrite=True,
        )
        write_cell_archive(
            real, real_path, group_by="target", reference=real_ref, codec="zstd", overwrite=True,
        )
        scored = score_streaming_cell(pred_path, real_path, config=cfg)

    elif driver == "partition":
        import polars as pl
        from cell_eval2 import partition_inmem
        from cell_eval2.partition_inmem import build_reference, score_piece

        # The partition API currently gates on gpudge and builds real DE even when no DE metric
        # is selected. Keep this comparator acceptance test about the partitioned pseudobulk and
        # dispatch paths, independent of host GPU availability.
        monkeypatch.setattr(partition_inmem, "_resolve_backend", lambda _name: "gpudge")
        monkeypatch.setattr(
            partition_inmem,
            "compute_de",
            lambda *args, **kwargs: pl.DataFrame(
                {"target": []}, schema={"target": pl.Utf8},
            ),
        )
        cache = str(tmp_path / "bulk-partition")
        build_reference(
            real,
            config=cfg,
            cache_dir=cache,
            control_format="h5ad",
            comparator=CM,
        )
        piece = pred[pred.obs["target"].astype(str) != cfg.control].copy()
        scored = score_piece(
            piece,
            cache,
            config=cfg,
            comparator=CM,
        )

    else:
        raise AssertionError(driver)

    metric_rows = scored.filter(scored["metric"] == "delta_mse")
    return dict(zip(metric_rows["perturbation"].to_list(), metric_rows["value"].to_list()))

def _counts_adata_fp64(*, seed: int, per_group: int, g: int):
    """Small fp64 counts panel for algebraic parity across public drivers."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    labels = np.array(["non-targeting", "A", "B", "C"])
    rates = rng.gamma(2.0, 3.0, size=(labels.size, g))
    X = np.vstack([
        rng.poisson(rates[i], size=(per_group, g))
        for i in range(labels.size)
    ]).astype(np.float64)
    obs = pd.DataFrame({"target": np.repeat(labels, per_group)})
    return ad.AnnData(X=sp.csr_matrix(X), obs=obs)

def _jk_by_driver(tmp_path, adata, *, device="cpu"):
    """Jackknife arrays aligned to sorted labels for every public non-partitioned entry."""
    # Archive coverage remains optional when cellstream is not installed.
    pytest.importorskip("cellstream")
    from cellstream import write_sharded
    from cellstream.cell import write_cell_archive

    from cell_eval2._cell_archive import open_cell_store
    from cell_eval2.cell_source import cell_pseudobulk
    from cell_eval2.config import EvalConfig
    from cell_eval2.run import _side_bulks
    from cell_eval2.streaming_bulk import streaming_pseudobulk

    got = {}
    # Use a non-default target on every driver.
    cfg = EvalConfig(
        expr_pseudobulk="cell_mean", version="v2", input_type="counts", device=device, pert_col="target",
        cell_mean_target_sum=2.5e4,
    )
    _, mom = _side_bulks(
        adata, fp=None, store=None, norms=[CM],
        moment_norms={CM}, cfg=cfg, side="real",
    )
    got["in_memory"] = mom

    spath = str(tmp_path / f"a_{device}.shad")
    write_sharded(adata, spath, group_by="target", reference="non-targeting")
    _, mom = streaming_pseudobulk(
        spath, pert_col="target", norms=[CM], target_sum=None,
        device=device, with_moments=True, per_gene_jk=True, cell_mean_target_sum=2.5e4,
    )
    got["shard_streaming"] = mom

    cpath = str(tmp_path / f"a_{device}.csad")
    # codec="zstd" and an explicit reference mask, exactly as tests/test_cell_source.py:42
    # and tests/test_cellstream.py:44 write theirs: the default pfordelta codec needs
    # pyfastpfor, which is not installed here, and the writer raises ImportError without it.
    write_cell_archive(adata, cpath, group_by="target",
                       reference=(adata.obs["target"] == "non-targeting").to_numpy(),
                       codec="zstd", overwrite=True)
    _, mom = cell_pseudobulk(
        open_cell_store(cpath), pert_col="target", norms=[CM],
        target_sum=None, device=device, with_moments=True, per_gene_jk=True, cell_mean_target_sum=2.5e4,
    )
    got["cell_streaming"] = mom

    out = {}
    for name, moments in got.items():
        gm = moments[CM]
        out[name] = gm
    return out


@pytest.mark.parametrize("driver", ["inmem_cpu", "shard", "cell_layout",
    pytest.param("gpu", marks=pytest.mark.skipif(resolve_device("auto") != "cuda", reason="no usable CUDA GPU")),
    "partition"])
def test_a_non_default_cell_mean_target_sum_reaches_every_driver(driver, synthetic_counts_pair, tmp_path, monkeypatch):
    from cell_eval2.metrics.delta import mse_delta
    pred, real = synthetic_counts_pair
    def oracle(ts):
        return mse_delta(
            pred_bulk=pseudobulk_cell_mean(pred, "target", cell_mean_target_sum=ts, input_type="counts"),
            real_bulk=pseudobulk_cell_mean(real, "target", cell_mean_target_sum=ts, input_type="counts"),
            control="non-targeting", control_source="real")
    expected = oracle(2.5e4)
    assert expected != pytest.approx(oracle(1e4)), "fixture must discriminate target sums"
    got = _score_via(driver, pred, real, cell_mean_target_sum=2.5e4, tmp_path=tmp_path, monkeypatch=monkeypatch)
    assert got == pytest.approx(expected, rel=1e-5 if driver == "gpu" else 1e-9)


def test_every_driver_agrees_on_the_cell_mean_jackknife(tmp_path):
    data = _counts_adata_fp64(seed=2, per_group=25, g=20)
    _, _, ref = pseudobulk_cell_mean_with_moments(data, "target", cell_mean_target_sum=2.5e4,
                                                input_type="counts", per_gene_jk=True)
    for driver, mom in _jk_by_driver(tmp_path, data).items():
        np.testing.assert_array_equal(mom.perts, ref.perts)
        np.testing.assert_allclose(mom.jk, ref.jk, rtol=1e-10, err_msg=driver)
        if driver != "in_memory":  # _side_bulks requests only the scalar correction
            np.testing.assert_allclose(mom.jk_gene, ref.jk_gene, rtol=1e-10, atol=1e-15, err_msg=driver)


def _blocks(data):
    perts, codes = np.unique(data.obs.target.astype(str), return_inverse=True)
    X = sp.csr_matrix(data.X)
    return perts, lambda: ((X[s:s+7], codes[s:s+7]) for s in range(0, X.shape[0], 7))


def _accumulate(data, *, norms=(CM,), device="cpu"):
    perts, factory = _blocks(data)
    acc = GroupedMeanAccumulator(len(perts), data.n_vars, normalizations=norms, target_sum=1e6,
                                  cell_mean_target_sum=2.5e4, device=device, with_moments=True)
    for X, codes in factory():
        acc.update(X, codes)
    return acc, factory


def test_the_accumulator_matches_the_resident_engine_on_cpu():
    data = _counts_adata_fp64(seed=2, per_group=10, g=20)
    data.X.data[:data.X.indptr[10]] = 0
    data.X.eliminate_zeros()  # nnz == 0 blocks still count their cells
    perts, means, ref = pseudobulk_cell_mean_with_moments(data, "target", cell_mean_target_sum=2.5e4,
                                                        input_type="counts", per_gene_jk=True)
    acc, factory = _accumulate(data)
    acc.jackknife(factory, per_gene=True)
    np.testing.assert_allclose(acc.finalize()[CM][1], means, rtol=1e-6)
    np.testing.assert_allclose(acc.jackknife_by_norm()[CM], ref.jk, rtol=1e-10)
    np.testing.assert_allclose(acc.jackknife_gene_by_norm()[CM], ref.jk_gene, rtol=1e-10, atol=1e-15)
    np.testing.assert_array_equal(acc.moments()[CM][0], ref.counts)


def test_inmem_pseudobulk_runs_the_cell_mean_second_pass():
    data = _counts_adata_fp64(seed=4, per_group=12, g=20)
    _, _, ref = pseudobulk_cell_mean_with_moments(data, "target", cell_mean_target_sum=2.5e4, input_type="counts")
    _, moms = inmem_pseudobulk(data, pert_col="target", norms=[CM], target_sum=None, device="cpu",
                               with_moments=True, cell_mean_target_sum=2.5e4)
    assert moms[CM].jk is not None
    np.testing.assert_allclose(moms[CM].jk, ref.jk, rtol=1e-10)


@pytest.mark.parametrize("budget", [200, 400])
def test_the_second_pass_respects_a_tiny_transfer_budget(monkeypatch, budget):
    import cell_eval2.gpu.bulk as bulk
    import cell_eval2.streaming_bulk as streaming_bulk
    data = _counts_adata_fp64(seed=4, per_group=12, g=20)
    data.X = data.X.astype(np.float32)  # transfer budgeting must use the fp64 fraction width
    # Interleave groups so chunks must carry the matching original row codes.
    data = data[np.arange(data.n_obs).reshape(4, 12).T.ravel()].copy()
    acc, factory = _accumulate(data)
    acc.jackknife(factory, per_gene=True)
    expected = acc.jackknife_by_norm()[CM].copy()
    expected_gene = acc.jackknife_gene_by_norm()[CM].copy()
    _, codes = np.unique(data.obs.target.astype(str), return_inverse=True)
    row_blocks = []
    original_row_block = streaming_bulk._csr_row_block
    def row_spy(X, start, stop):
        assert X is data.X, "chunk the original block, without a full-group temporary"
        row_blocks.append(stop - start)
        return original_row_block(X, start, stop)
    fraction_rows = []
    original_fractions = bulk.cell_fractions
    def fraction_spy(X):
        fraction_rows.append(X.shape[0])
        return original_fractions(X)
    transfers = []
    original = bulk._to_device
    def spy(xp, values):
        transfers.append(np.asarray(values).nbytes)
        return original(xp, values)
    monkeypatch.setattr(bulk, "_PINNED_H2D_BUDGET_BYTES", budget)
    monkeypatch.setattr(bulk, "_to_device", spy)
    monkeypatch.setattr(streaming_bulk, "_csr_row_block", row_spy)
    monkeypatch.setattr(bulk, "cell_fractions", fraction_spy)
    acc.jackknife(lambda: iter([(data.X, codes)]), chunk=2, per_gene=True)
    assert row_blocks == fraction_rows
    assert sum(row_blocks) == data.n_obs
    assert max(row_blocks) <= 2
    if budget == 400:
        assert 2 in row_blocks  # exercise mixed groups within a chunk
    assert len(transfers) > data.n_obs
    assert max(transfers) <= budget
    np.testing.assert_allclose(acc.jackknife_by_norm()[CM], expected, rtol=1e-12)
    np.testing.assert_allclose(acc.jackknife_gene_by_norm()[CM], expected_gene, rtol=1e-12)


def test_a_consumed_block_factory_is_refused():
    data = _counts_adata_fp64(seed=4, per_group=12, g=20)
    acc, factory = _accumulate(data)
    consumed = factory()
    list(consumed)
    with pytest.raises(ValueError, match="FRESH"):
        acc.jackknife(lambda: consumed)
    perts, fresh = _blocks(data)
    blocks = ((X, perts[codes]) for X, codes in fresh())
    with pytest.raises(ValueError, match="FRESH"):
        _streaming_pseudobulk_cpu(blocks, perts, len(perts), data.n_vars, [CM], None,
                                  with_moments=True, make_blocks=lambda: consumed)


def test_per_gene_jk_needs_a_pseudobulk_comparator():
    data = _counts_adata_fp64(seed=4, per_group=12, g=20)
    with pytest.raises(ValueError, match="per_gene"):
        inmem_pseudobulk(data, pert_col="target", norms=["lognorm"], target_sum=1e6,
                          with_moments=True, per_gene_jk=True)
    _, moms = inmem_pseudobulk(data, pert_col="target", norms=[CM], target_sum=None,
                               with_moments=True, per_gene_jk=True)
    assert moms[CM].jk_gene is not None


def test_both_pseudobulk_slots_run_their_own_second_pass():
    from cell_eval2.prep import pseudobulk_bulk_lognorm_with_moments
    data = _counts_adata_fp64(seed=5, per_group=12, g=20)
    acc, factory = _accumulate(data, norms=["bulk_lognorm", CM])
    acc.jackknife(factory, per_gene=True)
    _, _, bulk = pseudobulk_bulk_lognorm_with_moments(data, "target", bulk_target_sum=5e4, per_gene_jk=True)
    _, _, cell = pseudobulk_cell_mean_with_moments(data, "target", cell_mean_target_sum=2.5e4,
                                                 input_type="counts", per_gene_jk=True)
    for name, ref in [("bulk_lognorm", bulk), (CM, cell)]:
        np.testing.assert_allclose(acc.jackknife_by_norm()[name], ref.jk, rtol=1e-10)
        np.testing.assert_allclose(acc.jackknife_gene_by_norm()[name], ref.jk_gene, rtol=1e-10, atol=1e-15)


def test_score_streaming_refuses_a_lognorm_archive_under_cell_mean(tmp_path, synthetic_pair):
    pytest.importorskip("cellstream")
    from cellstream import write_sharded
    from cell_eval2.scale import score_streaming
    pred, real = synthetic_pair
    paths = [tmp_path / "pred.shad", tmp_path / "real.shad"]
    for data, path in zip((pred, real), paths):
        write_sharded(data, path, group_by="target", reference="non-targeting")
    cfg = EvalConfig(expr_pseudobulk="cell_mean", input_type="lognorm", metrics=["delta_mse"], device="cpu")
    with pytest.raises(ValueError, match="counts"):
        score_streaming(*paths, config=cfg)


def test_the_streaming_reference_cache_is_not_reused_across_cell_mean_target_sums(tmp_path, synthetic_counts_pair):
    pytest.importorskip("cellstream")
    from cellstream import write_sharded
    from cell_eval2.scale import score_streaming
    from cell_eval2.run import compute_metrics
    pred, real = synthetic_counts_pair
    paths = [tmp_path / "pred.shad", tmp_path / "real.shad"]
    for data, path in zip((pred, real), paths):
        write_sharded(data, path, group_by="target", reference="non-targeting")
    cfg = EvalConfig(expr_pseudobulk="cell_mean", metrics=["delta_mse"], device="cpu", cache_real=str(tmp_path / "cache"))
    warm = score_streaming(*paths, config=cfg).sort(["metric", "perturbation"])
    second_cfg = replace(cfg, cell_mean_target_sum=2.5e4)
    got = score_streaming(*paths, config=second_cfg).sort(["metric", "perturbation"])
    expected = compute_metrics(pred, real, config=replace(second_cfg, cache_real=None)).sort(["metric", "perturbation"])
    assert not np.allclose(warm["value"], expected["value"], rtol=1e-9)
    np.testing.assert_allclose(got["value"], expected["value"], rtol=1e-9)


@pytest.mark.skipif(resolve_device("auto") != "cuda", reason="no usable CUDA GPU")
def test_the_gpu_drivers_agree_on_the_cell_mean_jackknife(tmp_path):
    data = _counts_adata_fp64(seed=5, per_group=25, g=20)
    _, _, ref = pseudobulk_cell_mean_with_moments(data, "target", cell_mean_target_sum=2.5e4,
                                                input_type="counts", per_gene_jk=True)
    for driver, mom in _jk_by_driver(tmp_path, data, device="cuda").items():
        np.testing.assert_allclose(mom.jk, ref.jk, rtol=1e-5, err_msg=driver)
        if driver != "in_memory":
            np.testing.assert_allclose(mom.jk_gene, ref.jk_gene, rtol=1e-5, atol=1e-15, err_msg=driver)


def test_the_cpu_streaming_core_matches_resident_moments_without_archive_io():
    data = _counts_adata_fp64(seed=7, per_group=12, g=20)
    data.X.data[:data.X.indptr[12]] = 0
    data.X.eliminate_zeros()
    perts, factory = _blocks(data)
    _, means, ref = pseudobulk_cell_mean_with_moments(data, "target", cell_mean_target_sum=2.5e4,
                                                    input_type="counts", per_gene_jk=True)
    out, moms = _streaming_pseudobulk_cpu(
        ((X, perts[codes]) for X, codes in factory()), perts, len(perts), data.n_vars,
        [CM, "bulk_lognorm", "lognorm"], 1e6, with_moments=True, per_gene_jk=True,
        cell_mean_target_sum=2.5e4, make_blocks=factory)
    np.testing.assert_allclose(out[CM][1], means, rtol=1e-12)
    np.testing.assert_allclose(moms[CM].jk, ref.jk, rtol=1e-10)
    np.testing.assert_allclose(moms[CM].jk_gene, ref.jk_gene, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(moms[CM].sumsq, ref.sumsq, rtol=1e-12)
    assert moms["bulk_lognorm"].jk is not None and moms["lognorm"].jk is None


def test_empty_fraction_blocks_also_bound_transfer_metadata(monkeypatch):
    import cell_eval2.gpu.bulk as bulk
    data = _counts_adata_fp64(seed=4, per_group=40, g=20)
    data.X = sp.csr_matrix(data.X.shape, dtype=np.float32)
    perts, codes = np.unique(data.obs.target.astype(str), return_inverse=True)
    acc = GroupedMeanAccumulator(len(perts), data.n_vars, normalizations=[CM], target_sum=None,
                                  device="cpu", with_moments=True)
    acc.update(data.X, codes)
    transfers = []
    original = bulk._to_device
    def spy(xp, values):
        transfers.append(np.asarray(values).nbytes)
        return original(xp, values)
    monkeypatch.setattr(bulk, "_PINNED_H2D_BUDGET_BYTES", 200)
    monkeypatch.setattr(bulk, "_to_device", spy)
    acc.jackknife(lambda: iter([(data.X, codes)]))
    assert max(transfers) <= 200
    np.testing.assert_array_equal(acc.jackknife_by_norm()[CM], np.zeros(len(perts)))


@pytest.mark.parametrize("with_moments", [False, True])
def test_streaming_cache_target_identity_without_archive_io(tmp_path, synthetic_counts_pair, monkeypatch, with_moments):
    from cell_eval2 import scale
    from cell_eval2.prep import pseudobulk_bulk_lognorm, pseudobulk_bulk_lognorm_with_moments
    _, real = synthetic_counts_pair
    calls = []
    def stream(_path, *, norms, cell_mean_target_sum, bulk_target_sum, **kw):
        calls.append((tuple(norms), cell_mean_target_sum))
        out, moments = {}, {}
        for name in norms:
            if name == CM:
                fn = pseudobulk_cell_mean_with_moments if with_moments else pseudobulk_cell_mean
                value = fn(real, "target", cell_mean_target_sum=cell_mean_target_sum, input_type="counts")
            else:
                fn = pseudobulk_bulk_lognorm_with_moments if with_moments else pseudobulk_bulk_lognorm
                value = fn(real, "target", bulk_target_sum=bulk_target_sum)
            out[name] = value[:2]
            if with_moments:
                moments[name] = value[2]
        return (out, moments) if with_moments else out
    monkeypatch.setattr(scale, "streaming_pseudobulk", stream)
    cfg = EvalConfig(expr_pseudobulk="cell_mean", device="cpu", cache_real=str(tmp_path))
    for ts in (1e4, 2.5e4, 2.5e4):
        got = scale._real_reference("archive", cfg=replace(cfg, cell_mean_target_sum=ts),
                                    norms=[CM, "bulk_lognorm"], real_fp="fixed", with_moments=with_moments)
        bulks, moms = got if with_moments else (got, None)
        _, expected, ref = pseudobulk_cell_mean_with_moments(real, "target", cell_mean_target_sum=ts,
                                                           input_type="counts")
        np.testing.assert_array_equal(bulks[CM][1], expected)
        if with_moments:
            np.testing.assert_array_equal(moms[CM].jk, ref.jk)
    assert calls == [((CM, "bulk_lognorm"), 1e4), ((CM,), 2.5e4)]
