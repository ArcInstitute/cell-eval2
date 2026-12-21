"""The v2 default changes; frozen group-sum and v1 identities do not."""
from dataclasses import replace

import numpy as np

from cell_eval2.baseline import baseline_config, config_digest
from cell_eval2.cache import config_hash
from cell_eval2.config import EvalConfig, omit_neutral
from cell_eval2.norm import resolve_comparator
from cell_eval2.run import _compute_metrics_with_facts
from cell_eval2.settings import build_settings


def _pin(cfg):
    return replace(cfg, device="cpu", de=replace(cfg.de, backend="pdex"))


def test_the_default_and_v2_are_cell_mean_at_1e4():
    for cfg in (EvalConfig(), EvalConfig.v2(), EvalConfig.from_preset("v2")):
        assert cfg.expr_pseudobulk == "cell_mean"
        assert cfg.cell_mean_target_sum == 10_000.0
    assert EvalConfig() == EvalConfig.v2()
    assert EvalConfig.from_preset("vcc2026").expr_pseudobulk == "group_sum"


def test_default_identity_carries_both_keys():
    cfg = EvalConfig()
    assert config_hash(cfg.to_dict()) != config_hash(replace(cfg, expr_pseudobulk="group_sum").to_dict())
    recorded = omit_neutral(cfg.to_dict())
    assert recorded["expr_pseudobulk"] == "cell_mean"
    assert recorded["cell_mean_target_sum"] == 10_000.0
    assert recorded["bulk_target_sum"] == 50_000.0


def test_v1_is_inert():
    cfg = EvalConfig.v1()
    assert cfg.expr_pseudobulk == "cell_mean"
    assert resolve_comparator(version=cfg.version, expr_pseudobulk=cfg.expr_pseudobulk,
                              pred_input_type="counts", real_input_type="counts") == "lognorm"
    pinned = [
        (_pin(cfg), "lognorm",
         "c62d6cd950216ddad2bcec0a15f0db257c88598e16e4ef65ca184750d3d84876",
         "3f52bfc6809550156279c91a8c98429e8e4bd12f39e17b7689aa027d25bada7a"),
        (_pin(EvalConfig.from_preset("vcc2026")), "bulk_lognorm",
         "dc264f8e7de4c22c67a1231f085d9a9522f942e358e87d689ee549c8253ce990",
         "23ea1f2e71afef1a3bd691e173bc9d3644f18f5367ec141777d4d548956ac33d"),
    ]
    for c, comparator, want_hash, want_digest in pinned:
        assert config_hash(c.to_dict()) == want_hash
        assert config_digest(c, comparator=comparator) == want_digest


def test_an_integer_model_and_a_fractional_baseline_record_identical_settings(synthetic_counts_pair):
    pred, real = synthetic_counts_pair
    cfg = EvalConfig(metrics=["delta_mse"], device="cpu")
    _, integer = _compute_metrics_with_facts(pred, real, config=cfg)
    fractional_pred = pred.copy()
    fractional_pred.X = pred.X.astype(np.float64) * 1.013
    _, fractional = _compute_metrics_with_facts(fractional_pred, real, config=baseline_config(cfg))
    settings = build_settings(integer)
    assert settings == build_settings(fractional)
    assert settings["expr_pseudobulk"] == "cell_mean"
    assert settings["cell_mean_target_sum"] == 10_000.0
    assert settings["comparator"] == "cell_mean_lognorm"
