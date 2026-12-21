import dataclasses
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from cell_eval2 import cli
from cell_eval2.baseline import config_digest
from cell_eval2.cache import config_hash
from cell_eval2.config import DEParams, EvalConfig, active_settings, load_config_yaml, omit_neutral
from cell_eval2.moments import DEFAULT_CELL_MEAN_TARGET_SUM
from cell_eval2.run import RunFacts
from cell_eval2.settings import build_settings, settings_to_config

def test_the_field_is_last_defaults_to_1e4_and_is_a_float():
    names = [f.name for f in dataclasses.fields(EvalConfig)]
    assert names[-2:] == ["expr_pseudobulk", "cell_mean_target_sum"]
    assert EvalConfig().cell_mean_target_sum == 10_000.0 == DEFAULT_CELL_MEAN_TARGET_SUM
    for cfg in (EvalConfig(cell_mean_target_sum=25000), EvalConfig(bulk_target_sum=25000),
                EvalConfig(cell_mean_target_sum=np.float32(25000.0))):
        assert type(cfg.cell_mean_target_sum) is float and type(cfg.bulk_target_sum) is float

@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True, "1e4", None])
def test_a_bad_cell_mean_target_sum_is_refused(bad):
    with pytest.raises(ValueError, match="cell_mean_target_sum"):
        EvalConfig(cell_mean_target_sum=bad)

def test_every_spelling_of_a_target_sum_is_one_identity(tmp_path):
    for field in ("bulk_target_sum", "cell_mean_target_sum"):
        want = config_hash(EvalConfig(expr_pseudobulk="group_sum", **{field: 25000.0}).to_dict())
        for spelling in ("2.5e4", "2.5E4", "25000", "25000.0", "2.5e+4"):
            cfg = cli._apply_set_overrides(EvalConfig(expr_pseudobulk="group_sum"),
                                           [f"{field}={spelling}"])
            assert getattr(cfg, field) == 25000.0
            assert type(getattr(cfg, field)) is float
            assert config_hash(cfg.to_dict()) == want
            path = tmp_path / f"{field}-{spelling}.yaml"
            path.write_text(f"expr_pseudobulk: group_sum\n{field}: {spelling}\n")
            loaded = EvalConfig.from_yaml(str(path))
            assert getattr(loaded, field) == 25000.0
            assert config_hash(loaded.to_dict()) == want
        cfg = cli._apply_set_overrides(EvalConfig(), [f"{field}=1e4"])
        assert getattr(cfg, field) == 10_000.0


def test_the_loader_reads_exponents_and_changes_nothing_else():
    assert load_config_yaml("a: 1e4\nb: 10000\nc: -3E-2\nd: abc\ne: 1e\nf: 0x10\n") == {
        "a": 1e4, "b": 10000, "c": -0.03, "d": "abc", "e": "1e", "f": 16}
    assert type(load_config_yaml("b: 10000")["b"]) is int
    assert yaml.safe_load("1e4") == "1e4"          # the global loader is untouched

def test_the_setting_is_inert_and_omitted_unless_v2_cell_mean():
    base = EvalConfig(expr_pseudobulk="group_sum").to_dict()
    for d in (base, {**base, "cell_mean_target_sum": 25000.0},
              {**EvalConfig.v1().to_dict(), "cell_mean_target_sum": 25000.0}):
        assert "cell_mean_target_sum" not in omit_neutral(d)
    active = {**base, "expr_pseudobulk": "cell_mean"}          # raw dict: not constructible yet
    assert omit_neutral(active)["cell_mean_target_sum"] == 10_000.0
    assert omit_neutral(active)["expr_pseudobulk"] == "cell_mean"
    v1 = {**EvalConfig.v1().to_dict(), "expr_pseudobulk": "cell_mean"}
    assert "expr_pseudobulk" not in omit_neutral(v1)
    assert active_settings(active, [("cell_mean_target_sum",)]) == [("cell_mean_target_sum",)]

# Computed on the base code (15525eb4) for these exact configs: the proof that no shipped
# identity moves, independent of how this tree builds the payload. Device and DE backend are
# PINNED (`_pin`): `config_digest` resolves "auto" by host, so an unpinned literal would differ
# between a CPU runner and the GPU gate.
def _pin(cfg):
    return replace(cfg, device="cpu", de=replace(cfg.de, backend="pdex"))

_PINNED_0_22 = {
    "v2_group_sum": ("dc264f8e7de4c22c67a1231f085d9a9522f942e358e87d689ee549c8253ce990",
                     "bulk_lognorm",
                     "0020c06a70a36e20c1f8a119f8d35ba73e57712e5b1a562b6f10c0049211279b"),
    "v1": ("c62d6cd950216ddad2bcec0a15f0db257c88598e16e4ef65ca184750d3d84876", "lognorm",
           "3f52bfc6809550156279c91a8c98429e8e4bd12f39e17b7689aa027d25bada7a"),
    "vcc2026": ("dc264f8e7de4c22c67a1231f085d9a9522f942e358e87d689ee549c8253ce990",
                "bulk_lognorm",
                "23ea1f2e71afef1a3bd691e173bc9d3644f18f5367ec141777d4d548956ac33d"),
}
_MAKE = {"v2_group_sum": lambda: _pin(EvalConfig(expr_pseudobulk="group_sum",
                                                     de=DEParams(lfc_nmae_clip=None))),
         "v1": lambda: _pin(EvalConfig.v1()),
         "vcc2026": lambda: _pin(EvalConfig.from_preset("vcc2026"))}

@pytest.mark.parametrize("name", sorted(_PINNED_0_22))
def test_no_shipped_digest_moves(name):
    cfg = _MAKE[name]()
    want_hash, comparator, want_digest = _PINNED_0_22[name]
    assert config_hash(cfg.to_dict()) == want_hash
    assert config_digest(cfg, comparator=comparator) == want_digest

def test_an_integer_spelled_target_sum_takes_the_float_identity():
    # the D40 b representation migration (spec §4.2): one identity, the float spelling's
    for field in ("bulk_target_sum", "cell_mean_target_sum"):
        a = EvalConfig(expr_pseudobulk="group_sum", **{field: 25000})
        b = EvalConfig(expr_pseudobulk="group_sum", **{field: 25000.0})
        assert config_hash(a.to_dict()) == config_hash(b.to_dict())

def test_every_preset_keeps_its_values():
    for path in Path("src/cell_eval2/configs").glob("*.yaml"):
        assert EvalConfig.from_preset(path.stem) == EvalConfig.from_dict(yaml.safe_load(path.read_text()))


def test_group_sum_settings_and_drift_records_replay_without_the_new_key():
    # `metric_drift` is `internal:tools/metric_drift/`, on pytest's pythonpath here. `tools/**`
    # does not ship (PUBLISH_SET.txt), so in the public tree this test skips instead of breaking
    # collection.
    replay_config = pytest.importorskip("metric_drift.score_tree",
                                        exc_type=ModuleNotFoundError).replay_config
    cfg = _pin(EvalConfig(expr_pseudobulk="group_sum"))
    facts = RunFacts(config=cfg, input_type_real="counts", input_type_pred="counts",
                     comparator="bulk_lognorm", device="cpu", de_backend="pdex",
                     de_backend_used=True, scoring_path="in_memory", labels=("A", "B"))
    settings = build_settings(facts)
    settings.pop("cell_mean_target_sum", None)
    doc = {"schema_version": 1, "suite": {"name": "cell_eval2", "settings": settings}, "metrics": {}}
    assert settings_to_config(doc).cell_mean_target_sum == 10_000.0
    recorded = cfg.to_dict()
    recorded.pop("cell_mean_target_sum")
    recorded.pop("metrics")
    assert replay_config(recorded, metrics=cfg.metrics).cell_mean_target_sum == 10_000.0
