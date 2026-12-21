import dataclasses

import pytest

import cell_eval2.config as config_module
import cell_eval2.settings as settings
from cell_eval2.baseline import config_digest
from cell_eval2.cache import config_hash
from cell_eval2.config import AddedSetting, EvalConfig, active_settings, omit_neutral
from cell_eval2.run import RunFacts
from cell_eval2.settings import build_settings
from _edge_fixtures import config


def _facts(cfg):
    return RunFacts(config=cfg, input_type_real="counts", input_type_pred="counts",
                    comparator="bulk_lognorm", device="cpu", de_backend="pdex",
                    de_backend_used=True, scoring_path="in_memory", labels=("A", "B"))


def test_omit_neutral_drops_only_neutral_values_and_never_mutates(monkeypatch):
    monkeypatch.setattr(config_module, "ADDED_SETTINGS", (*config_module.ADDED_SETTINGS,
        AddedSetting(("flag",), 1), AddedSetting(("de", "knob"), 0.5)))
    assert omit_neutral({"flag": 1, "x": 2}) == {"x": 2}
    assert omit_neutral({"flag": True}) == {"flag": True}          # a bool never equals 1
    assert omit_neutral({"flag": 2}) == {"flag": 2}
    nested = {"de": {"knob": 0.5, "y": 3}}
    assert omit_neutral(nested) == {"de": {"y": 3}}
    assert nested == {"de": {"knob": 0.5, "y": 3}}                 # input untouched
    assert omit_neutral({"de": None}) == {"de": None}               # non-mapping parent
    assert omit_neutral({"x": 1}) == {"x": 1}                       # missing path


def test_omit_when_replaces_the_neutral_value_test(monkeypatch):
    monkeypatch.setattr(config_module, "ADDED_SETTINGS", (*config_module.ADDED_SETTINGS,
        AddedSetting(("knob",), 0.5, omit_when=lambda d: d.get("mode") != "on"),))
    assert omit_neutral({"knob": 0.5, "mode": "on"}) == {"knob": 0.5, "mode": "on"}  # active at neutral
    assert omit_neutral({"knob": 9.0, "mode": "off"}) == {"mode": "off"}             # inert at any value
    assert active_settings({"knob": 9.0, "mode": "on"}, [("knob",)]) == [("knob",)]
    assert active_settings({"knob": 9.0, "mode": "off"}, [("knob",)]) == []


def test_config_hash_and_digest_drop_a_setting_at_its_neutral_value(monkeypatch):
    cfg = config("full")
    hashed, digested = config_hash(cfg.to_dict()), config_digest(cfg, comparator="bulk_lognorm")
    monkeypatch.setattr(config_module, "ADDED_SETTINGS",
                        (*config_module.ADDED_SETTINGS,
                         AddedSetting(("bulk_target_sum",), cfg.bulk_target_sum)))
    without = {k: v for k, v in cfg.to_dict().items() if k != "bulk_target_sum"}
    assert config_hash(cfg.to_dict()) == config_hash(without) != hashed
    assert config_digest(cfg, comparator="bulk_lognorm") != digested
    other = dataclasses.replace(cfg, bulk_target_sum=28_000.0)
    assert config_hash(other.to_dict()) != config_hash(cfg.to_dict())   # a non-neutral value stays


def test_build_settings_omits_only_keys_that_declare_their_neutral_value(monkeypatch):
    cfg = EvalConfig()
    keys = tuple(dataclasses.replace(k, neutral=cfg.bulk_target_sum)
                 if k.path == ("bulk_target_sum",) else k for k in settings.SETTINGS)
    monkeypatch.setattr(settings, "SETTINGS", keys)
    monkeypatch.setattr(config_module, "ADDED_SETTINGS",
                        (*config_module.ADDED_SETTINGS,
                         AddedSetting(("bulk_target_sum",), cfg.bulk_target_sum)))
    assert "bulk_target_sum" not in build_settings(_facts(cfg))
    other = dataclasses.replace(cfg, bulk_target_sum=28_000.0)
    assert build_settings(_facts(other))["bulk_target_sum"] == 28_000.0
    monkeypatch.setattr(settings, "SETTINGS", tuple(
        dataclasses.replace(k, neutral=settings.NO_NEUTRAL) if k.path == ("bulk_target_sum",)
        else k for k in keys))
    with pytest.raises(RuntimeError, match="bulk_target_sum"):
        build_settings(_facts(cfg))


def pinned(cfg):
    return dataclasses.replace(cfg, device="cpu", de=dataclasses.replace(cfg.de, backend="pdex"))


@pytest.mark.parametrize("make,comparator", [
    (lambda: config("full"), "bulk_lognorm"), (lambda: config("vcc2026"), "bulk_lognorm"),
    (lambda: pinned(EvalConfig.v2()), "bulk_lognorm"), (lambda: pinned(EvalConfig.v1()), "lognorm")])
def test_group_sum_expr_pseudobulk_enters_no_digest(make, comparator, monkeypatch):
    cfg = dataclasses.replace(make(), expr_pseudobulk="group_sum")
    without = {k: v for k, v in cfg.to_dict().items() if k != "expr_pseudobulk"}  # the 0.22.0 dict
    explicit = EvalConfig.from_dict({**cfg.to_dict(), "expr_pseudobulk": "group_sum"})
    assert config_hash(cfg.to_dict()) == config_hash(explicit.to_dict()) == config_hash(without)
    digest = config_digest(cfg, comparator=comparator)
    monkeypatch.setattr(EvalConfig, "to_dict", lambda self: {
        k: v for k, v in dataclasses.asdict(self).items() if k != "expr_pseudobulk"})
    assert config_digest(cfg, comparator=comparator) == digest
