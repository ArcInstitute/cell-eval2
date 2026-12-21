import math

import pytest

from _edge_fixtures import CONTEXT_SCENARIOS, context_scenario
from cell_eval2.catalog import CONTEXT_CATALOG
from cell_eval2.catalog_text import metric_text
from cell_eval2.config import DEParams
from cell_eval2.context import ContextParams, score_context


@pytest.fixture(scope="module")
def scored():
    return {
        name: score_context(context_scenario(name),
                            params=ContextParams(device="cpu", de=DEParams(backend="pdex")))
        for name in CONTEXT_SCENARIOS
    }


def test_every_context_value_and_replicate_obeys_declared_bounds(scored):
    for scenario, result in scored.items():
        for frame, columns in ((result.results, ("value", "replicate")),
                               (result.breakdown, ("value",))):
            for row in frame.iter_rows(named=True):
                text = metric_text(row["metric"])
                for column in columns:
                    value = row[column]
                    if value is None or math.isnan(value):
                        continue
                    where = (scenario, row["metric"], column, row.get("label"), row.get("label2"))
                    if text.min is not None:
                        assert value >= text.min, where
                    if text.max is not None:
                        assert value <= text.max, where


def test_every_context_bound_is_exercised(scored):
    bounded = {name for name in CONTEXT_CATALOG
               if metric_text(name).min is not None or metric_text(name).max is not None}
    seen = {name for result in scored.values()
            for name, value in result.results.select("metric", "value").iter_rows()
            if value is not None and not math.isnan(value)}
    assert bounded == {"context_amp", "context_amp_snr", "context_dda"}
    assert bounded <= seen
