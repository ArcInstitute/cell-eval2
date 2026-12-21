import hashlib
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from _edge_fixtures import CONTEXT_SCENARIOS, context_scenario, context_testset
from cell_eval2.config import DEParams
from cell_eval2.context import ContextParams, score_context


def _fingerprint(a):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a.X, dtype=np.float64).tobytes())
    h.update("\n".join(a.obs["target"].astype(str)).encode())
    h.update("\n".join(a.obs_names).encode())
    h.update("\n".join(a.var_names).encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("kwargs", [{}, {"contexts": ("A|1", "B,2", "C")}])
def test_context_testset_matches_pre_move_data(kwargs):
    data = context_testset(**kwargs)
    assert list(data) == list(kwargs.get("contexts", ("A", "B", "C")))
    assert [a.shape for pair in data.values() for a in pair] == [(210, 40)] * 6
    assert [_fingerprint(a) for pair in data.values() for a in pair] == [
        "34b1cfcf34aa2b3c", "07277b631209603d",
        "f563ce0dfd4f600f", "516a24503585f551",
        "927880518dd9e660", "adc575f26cd6f80e",
    ]


def test_fixture_returns_shared_generator(make_context_testset):
    assert make_context_testset is context_testset


def _assert_equal(a, b):
    np.testing.assert_array_equal(a.X, b.X)
    pd.testing.assert_frame_equal(a.obs, b.obs)
    pd.testing.assert_frame_equal(a.var, b.var)


def test_context_draws_equals_testset():
    actual = context_scenario("context_draws")
    expected = context_testset()
    assert list(actual) == list(expected)
    for context in expected:
        for a, b in zip(actual[context], expected[context], strict=True):
            _assert_equal(a, b)


def test_context_null_copies_real_controls():
    data = context_scenario("context_null")
    expected = context_testset()
    for context, (real, pred) in data.items():
        _assert_equal(real, expected[context][0])
        control = real[real.obs["target"] == "non-targeting"]
        assert pred.shape == real.shape
        assert pred.obs_names.is_unique
        assert set(pred.obs["target"]) == set(real.obs["target"])
        pd.testing.assert_frame_equal(pred.var, real.var)
        for target in real.obs["target"].unique():
            np.testing.assert_array_equal(pred[pred.obs["target"] == target].X, control.X)


def test_context_null_scores_at_floors():
    result = score_context(context_scenario("context_null"),
                           params=ContextParams(device="cpu", de=DEParams(backend="pdex")))
    values = dict(result.results.select("metric", "value").iter_rows())
    for name in ("context_slope", "context_rho", "context_amp",
                 "context_slope_snr", "context_rho_snr", "context_amp_snr"):
        assert values[name] == 0.0, name
    assert values["context_dda"] == 0.5


@pytest.mark.parametrize("name", CONTEXT_SCENARIOS)
def test_context_scenarios_return_fresh_objects(name):
    first, second = context_scenario(name), context_scenario(name)
    for context in first:
        real, pred = first[context]
        assert not np.shares_memory(real.X, pred.X)
        for a, b in zip(first[context], second[context], strict=True):
            assert a is not b
            assert not np.shares_memory(a.X, b.X)
            _assert_equal(a, b)
            a.X[:] = -1
            a.obs["target"] = "changed"
            assert (b.X >= 0).all()
            assert "changed" not in set(b.obs["target"])


def test_context_scenarios_names_and_unknown_name():
    assert CONTEXT_SCENARIOS == ("context_draws", "context_null")
    with pytest.raises(ValueError, match="Unknown context scenario"):
        context_scenario("unknown")


def test_edge_fixtures_load_standalone():
    namespace = runpy.run_path(Path(__file__).with_name("_edge_fixtures.py"))
    assert namespace["CONTEXT_SCENARIOS"] == CONTEXT_SCENARIOS
    assert list(namespace["context_scenario"]("context_draws")) == ["A", "B", "C"]
