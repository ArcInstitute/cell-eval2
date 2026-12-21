"""Cell-mean artifact compatibility at the public producer/consumer boundaries."""
import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from cell_eval2 import partition_inmem as pi
from cell_eval2.anchor import anchor_semantic_params, semantic_identity
from cell_eval2.catalog import CATALOG, PROFILES, needs_moments_transitively
from cell_eval2.config import EvalConfig
from cell_eval2.partition import aggregate_partials
from cell_eval2.run import compute_metrics

CM = "cell_mean_lognorm"


@pytest.fixture(autouse=True)
def _partition_cpu(monkeypatch):
    monkeypatch.setattr(pi, "_resolve_backend", lambda _: "gpudge")
    monkeypatch.setattr(pi, "compute_de", lambda *a, **k: pl.DataFrame(
        {"target": []}, schema={"target": pl.Utf8}))


def _cfg(**kw):
    return EvalConfig(expr_pseudobulk="cell_mean", device="cpu", metrics=["delta_mse"], **kw)


def _build(real, path, cfg):
    return pi.build_reference(real, config=cfg, cache_dir=str(path), control_format="h5ad",
                              comparator=CM if cfg.expr_pseudobulk == "cell_mean" else "bulk_lognorm")


@pytest.mark.parametrize("lognorm", [False, True])
def test_partitioned_scores_equal_the_in_ram_scores_under_cell_mean(
        synthetic_counts_pair, tmp_path, lognorm):
    pred, real = synthetic_counts_pair
    cfg = replace(_cfg(), autodetect_input_type=lognorm, metrics=[
        n for n in PROFILES["full"] if CATALOG[n].kind == "anndata"
        and not needs_moments_transitively(n)])
    if lognorm:
        pred = pred.copy()
        X = pred.X.toarray() if hasattr(pred.X, "toarray") else pred.X
        pred.X = np.log1p(1e4 * X / X.sum(1)[:, None])
    _build(real, tmp_path, cfg)
    piece = pred[pred.obs["target"] != cfg.control].copy()
    got = pi.score_piece(piece, str(tmp_path), config=cfg, comparator=CM)
    want = compute_metrics(pred, real, config=cfg)
    keys = ["metric", "perturbation"]
    np.testing.assert_allclose(got.sort(keys)["value"], want.sort(keys)["value"],
                               rtol=1e-9, equal_nan=True)
    with pytest.raises(NotImplementedError, match="moments"):
        pi.score_piece(piece, str(tmp_path), comparator=CM,
                       config=replace(cfg, metrics=["expr_mse_unbiased_capped_norm"]))


def test_partials_at_two_cell_mean_target_sums_do_not_aggregate(synthetic_counts_pair, tmp_path):
    pred, real = synthetic_counts_pair
    hashes = []
    labels = sorted(set(pred.obs["target"]) - {"non-targeting"})
    for i, ts in enumerate([1e4, 2.5e4]):
        cfg = _cfg(cell_mean_target_sum=ts)
        cache = tmp_path / f"bundle{i}"
        _build(real, cache, cfg)
        pi.score_piece(pred[pred.obs["target"] == labels[i]].copy(), str(cache), config=cfg,
                       comparator=CM, partial_out=str(tmp_path / "partials"), piece_id=f"p{i}")
    for path in (tmp_path / "partials").glob("*.json"):
        hashes.append(json.loads(path.read_text())["config_hash"])
    assert len(set(hashes)) == 2
    with pytest.raises(ValueError, match="reference/config"):
        aggregate_partials(str(tmp_path / "partials"))


def test_a_cell_mean_bundle_records_its_target_sum_and_a_group_sum_bundle_does_not(
        synthetic_counts_pair, tmp_path):
    _, real = synthetic_counts_pair
    cfg = _cfg(cell_mean_target_sum=2.5e4)
    manifest = _build(real, tmp_path / "cm", cfg)
    assert manifest["cell_mean_target_sum"] == 25000.0
    assert type(manifest["cell_mean_target_sum"]) is float
    assert "cell_mean_target_sum" not in _build(
        real, tmp_path / "gs", replace(cfg, expr_pseudobulk="group_sum"))


def test_a_bundle_refuses_a_consumer_at_another_cell_mean_target_sum(
        synthetic_counts_pair, tmp_path):
    pred, real = synthetic_counts_pair
    cfg = _cfg()
    _build(real, tmp_path, cfg)
    piece = pred[pred.obs["target"] != cfg.control].copy()
    ctrl = pred[pred.obs["target"] == cfg.control].copy()
    ctrl.write_h5ad(tmp_path / "input_control.h5ad")
    def consume(c):
        pi.score_piece(piece, str(tmp_path), config=c, comparator=CM)
    def control(c):
        pi.build_pred_control_reference(str(tmp_path / "input_control.h5ad"),
                                        cache_dir=str(tmp_path), config=c, control=c.control,
                                        comparator=CM)
    for call in (consume, control):
        with pytest.raises(ValueError, match="cell_mean_target_sum") as exc:
            call(replace(cfg, cell_mean_target_sum=2.5e4))
        assert "10000" in str(exc.value) and "25000" in str(exc.value)
    path = tmp_path / "reference.json"
    manifest = json.loads(path.read_text())
    manifest.pop("cell_mean_target_sum", None)
    path.write_text(json.dumps(manifest))
    for call in (consume, control):
        with pytest.raises(ValueError, match="rebuild"):
            call(cfg)


def test_anchor_identity_follows_the_cell_mean_target_sum_only_when_active(synthetic_counts_pair):
    _, real = synthetic_counts_pair
    for mode in ("cell_mean", "group_sum"):
        a = replace(_cfg(), expr_pseudobulk=mode)
        b = replace(a, cell_mean_target_sum=2.5e4)
        assert (semantic_identity(a, real, a.metrics) == semantic_identity(b, real, b.metrics)) == (
            mode == "group_sum")
        params = anchor_semantic_params(a, real, a.metrics)
        assert ("cell_mean_target_sum" in params) == (mode == "cell_mean")


def test_a_cell_mean_config_is_not_the_competition_rule():
    from cell_eval2.competition import competition_payload, is_competition_rule, rule_config_hash
    cfg = EvalConfig.from_preset("vcc2026")
    changed = replace(cfg, expr_pseudobulk="cell_mean")
    assert rule_config_hash(cfg) == competition_payload()["config_hash"]
    assert rule_config_hash(changed) != competition_payload()["config_hash"]
    from cell_eval2 import competition
    payload = competition_payload()
    members = competition.competition_members()
    meta = {"base_seed": competition.BASE_SEED, "n_splits": competition.N_SPLITS,
            "seed_derivation": payload["seed_derivation"],
            "derived_seeds": list(competition.derived_seeds()),
            "bulk_target_sum": competition.BULK_TARGET_SUM,
            "control_source_effective": competition.CONTROL_SOURCE_ANCHOR}
    estimators = {m: payload["members"][m]["estimator"] for m in members}
    assert is_competition_rule(cfg, members=members, anchor_meta=meta, estimators=estimators) == []
    reasons = is_competition_rule(changed, members=members, anchor_meta=meta, estimators=estimators)
    assert any("config_hash differs" in r for r in reasons)
