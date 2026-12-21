import dataclasses
from dataclasses import replace

import numpy as np
import pytest

from cell_eval2 import cli
from cell_eval2.cache import config_hash
from cell_eval2.competition import competition_digest, rule_config_hash
from cell_eval2.config import (
    DEFAULT_LFC_NMAE_CLIP, DEParams, EvalConfig, check_lfc_nmae_clip,
    effective_lfc_nmae_clip, omit_neutral,
)
from cell_eval2.run import RunFacts
from cell_eval2.settings import build_settings, settings_to_config


def _clip(cfg, value):
    return replace(cfg, de=replace(cfg.de, lfc_nmae_clip=value))


def _settings(cfg):
    return build_settings(RunFacts(
        config=cfg, input_type_real="counts", input_type_pred="counts",
        comparator="bulk_lognorm", device="cpu", de_backend="pdex",
        de_backend_used=True, scoring_path="in_memory", labels=("A", "B")))


def test_the_field_is_last_defaults_to_5_and_is_a_float():
    assert [f.name for f in dataclasses.fields(DEParams)][-1] == "lfc_nmae_clip"
    assert DEParams().lfc_nmae_clip == 5.0 == DEFAULT_LFC_NMAE_CLIP
    assert EvalConfig().de.lfc_nmae_clip == 5.0
    assert type(DEParams(lfc_nmae_clip=8).lfc_nmae_clip) is float
    assert DEParams(lfc_nmae_clip=None).lfc_nmae_clip is None
    assert DEParams(lfc_nmae_clip=0.01).lfc_nmae_clip == 0.01


@pytest.mark.parametrize("bad", [0.0, 0.005, -1.0, float("nan"), float("inf"), True, "5",
                                 np.bool_(True), np.bool_(False)])
def test_a_bad_clip_is_refused(bad):
    with pytest.raises(ValueError, match="lfc_nmae_clip"):
        DEParams(lfc_nmae_clip=bad)
    with pytest.raises(ValueError, match="lfc_nmae_clip"):
        check_lfc_nmae_clip(bad)


@pytest.mark.parametrize("value", [np.float32(5.0), np.int64(5)])
def test_numpy_real_clips_are_stored_as_python_floats(value):
    for got in (check_lfc_nmae_clip(value), DEParams(lfc_nmae_clip=value).lfc_nmae_clip):
        assert got == 5.0
        assert type(got) is float


def test_the_floor_is_judged_on_the_stored_float():
    """np.float32(0.01) is 0.00999999977648 as a float: refused, so whatever is stored revalidates."""
    with pytest.raises(ValueError, match="lfc_nmae_clip"):
        check_lfc_nmae_clip(np.float32(0.01))
    for value in (0.01, np.float64(0.01), 5, np.float32(5.0), np.int64(5), 1e300):
        stored = check_lfc_nmae_clip(value)
        assert check_lfc_nmae_clip(stored) == stored
        assert DEParams(lfc_nmae_clip=stored).lfc_nmae_clip == stored


def test_v1_never_clips():
    assert effective_lfc_nmae_clip(EvalConfig.v1()) is None
    assert effective_lfc_nmae_clip(_clip(EvalConfig.v1(), 8.0)) is None
    assert effective_lfc_nmae_clip(EvalConfig()) == 5.0
    assert effective_lfc_nmae_clip(_clip(EvalConfig(), None)) is None


def test_every_spelling_of_the_clip_is_one_identity(tmp_path):
    for spelling in ("5", "5.0", "5e0", "null"):
        path = tmp_path / f"{spelling}.yaml"
        path.write_text(f"de:\n  lfc_nmae_clip: {spelling}\n")
        for cfg in (cli._apply_set_overrides(EvalConfig(), [f"de.lfc_nmae_clip={spelling}"]),
                    EvalConfig.from_yaml(str(path))):
            if spelling == "null":
                assert cfg.de.lfc_nmae_clip is None
            else:
                assert cfg.de.lfc_nmae_clip == 5.0
                assert type(cfg.de.lfc_nmae_clip) is float
                assert config_hash(cfg.to_dict()) == config_hash(EvalConfig().to_dict())


def test_the_frozen_identities_do_not_move():
    for cfg, want in (
        (EvalConfig.from_preset("vcc2026"), "a5519017556705abf9a6e553ebb4e517b9612e9546331ace7c5ec6c5c30a1a13"),
        (EvalConfig.v1(), "4b10e65de293d716c97bd0750eb59e4e8e6a09dfe4c6fe47846390a3df106413"),
        (_clip(EvalConfig.v1(), 8.0), "4b10e65de293d716c97bd0750eb59e4e8e6a09dfe4c6fe47846390a3df106413"),
        (EvalConfig.from_preset("cell-eval-0.7.6"), "e880b3c709f3dc820fe62c98a9cee3c6668512e1d097f1a7806a7266a1964465"),
    ):
        assert config_hash(cfg.to_dict()) == want
    old_default = "afc461d16bf4f7f03e0fabed913a2677ab2a87e37287f7553b22efc5fa187273"
    for cfg in (EvalConfig(), EvalConfig.from_preset("v2")):
        assert config_hash(_clip(cfg, None).to_dict()) == old_default
    assert config_hash(EvalConfig().to_dict()) != old_default
    assert competition_digest() == "fb5aa56b74368a7bc5befc8ccca8ca02a2cf4c8c7ad59b156ab86c3ae0859762"


def test_omit_neutral_drops_none_and_v1_and_keeps_5():
    for cfg in (_clip(EvalConfig(), None), EvalConfig.v1()):
        assert "lfc_nmae_clip" not in omit_neutral(cfg.to_dict())["de"]
    assert omit_neutral(EvalConfig().to_dict())["de"]["lfc_nmae_clip"] == 5.0


def test_a_clipped_vcc2026_config_is_not_the_competition():
    cfg = EvalConfig.from_preset("vcc2026")
    assert rule_config_hash(_clip(cfg, 5.0)) != rule_config_hash(cfg)


def test_suite_settings_record_the_clip_only_when_on():
    assert _settings(EvalConfig())["de"]["lfc_nmae_clip"] == 5.0
    assert "lfc_nmae_clip" not in _settings(EvalConfig.from_preset("vcc2026"))["de"]


def test_a_document_without_the_key_replays_to_none():
    for cfg in (EvalConfig(), EvalConfig.from_preset("vcc2026")):
        settings = _settings(cfg)
        settings["de"].pop("lfc_nmae_clip", None)
        doc = {"schema_version": 1, "suite": {"name": "cell_eval2", "settings": settings}, "metrics": {}}
        replayed = settings_to_config(doc)
        assert replayed.de.lfc_nmae_clip is None
        if cfg.metrics == "vcc2026":
            assert rule_config_hash(replayed) == rule_config_hash(cfg)
