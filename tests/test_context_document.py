import json
import math
from itertools import combinations
from pathlib import Path

import jsonschema
import polars as pl
import pytest

from _edge_fixtures import context_testset
from cell_eval2 import __version__, evaluation_results
from cell_eval2.catalog import CONTEXT_CATALOG
from cell_eval2.catalog_text import CONTEXT_AXES, CONTEXT_FACETS, CONTEXT_STATISTICS, metric_text
from cell_eval2.config import DEParams
from cell_eval2.context import ContextParams, score_context
from cell_eval2.evaluation_results import build_context_document, check_document


CONTEXTS = ("A|1", "B,2", "C")
SETTINGS = {"scoring_path": "context", "snr_eta": 0.9, "de": {"backend": "pdex"}}
SCHEMA = json.loads((Path(__file__).parent / "fixtures/arcbench/evaluation_results_v1.schema.json").read_text())


@pytest.fixture(scope="module")
def scored():
    return score_context(context_testset(contexts=CONTEXTS),
                         params=ContextParams(device="cpu", de=DEParams(backend="pdex")))


def _build(scored, *, results=None, breakdown=None, contexts=CONTEXTS, settings=SETTINGS):
    return build_context_document(
        scored.results if results is None else results,
        scored.breakdown if breakdown is None else breakdown,
        contexts=contexts, settings=settings,
    )


def _replace(frame, name, **changes):
    return frame.with_columns(
        pl.when(pl.col("metric") == name).then(pl.lit(value)).otherwise(pl.col(column)).alias(column)
        for column, value in changes.items()
    )


def _assert_value(actual, expected):
    if expected is None or math.isnan(expected):
        assert actual is None
    else:
        assert actual == expected


def test_document_schema_declarations_and_suite(scored, monkeypatch):
    commit = "a" * 40
    monkeypatch.setattr(evaluation_results, "suite_commit", lambda: commit)
    calls = []

    def check(doc):
        check_document(doc)
        calls.append(doc)

    monkeypatch.setattr(evaluation_results, "check_document", check)
    doc = _build(scored)
    assert calls == [doc]
    jsonschema.Draft202012Validator(SCHEMA).validate(doc)
    assert list(doc) == ["schema_version", "suite", "statistics", "axes", "facets", "metrics"]
    assert doc["schema_version"] == 1
    assert doc["suite"] == {"name": "cell_eval2", "version": __version__, "commit": commit,
                            "settings": SETTINGS}
    assert doc["suite"]["settings"] is SETTINGS
    assert doc["statistics"] == CONTEXT_STATISTICS
    assert doc["facets"] == CONTEXT_FACETS
    assert list(doc["axes"]) == list(CONTEXT_AXES)
    for axis, declaration in CONTEXT_AXES.items():
        assert {k: v for k, v in doc["axes"][axis].items() if k != "labels"} == declaration
    assert list(doc["metrics"]) == list(CONTEXT_CATALOG)


def test_every_number_and_metric_shape_matches_its_frame(scored):
    doc = _build(scored, results=scored.results.reverse(), breakdown=scored.breakdown.reverse())
    for row in scored.results.iter_rows(named=True):
        name = row["metric"]
        spec, text = CONTEXT_CATALOG[name], metric_text(name)
        entry = doc["metrics"][name]
        assert list(entry) == ["version", "headline", "display_name", "description", "facets",
                               "statistics", "axis", "values"]
        assert entry["version"] == spec.version == row["version"]
        assert entry["display_name"] == text.display_name
        assert entry["description"] == text.description
        assert entry["headline"] == {
            "statistic": "value", "direction": spec.direction,
            **{bound: getattr(text, bound) for bound in ("min", "max") if getattr(text, bound) is not None},
        }
        assert entry["axis"] == spec.axis
        assert list(entry["statistics"]) == (["value"] if spec.role == "reference"
                                             else ["value", "floor", "replicate"])
        for statistic, value in entry["statistics"].items():
            _assert_value(value, row[statistic])
        expected_facets = {"family": "context"}
        if entry["statistics"]["value"] is None:
            expected_facets["reason"] = row["reason"]
        assert entry["facets"] == expected_facets
        for label, value in zip(doc["axes"][spec.axis]["labels"], entry["values"], strict=True):
            matches = [b for b in scored.breakdown.iter_rows(named=True)
                       if b["metric"] == name and b["eta"] == row["eta"]
                       and (b["label"] == label if spec.axis == "context" else
                            sorted((b["label"], b["label2"])) == json.loads(label))]
            assert len(matches) == 1
            _assert_value(value, matches[0]["value"])


def test_labels_are_sorted_and_pairs_are_json_arrays_in_either_frame_order(scored):
    doc = _build(scored, contexts=tuple(reversed(CONTEXTS)))
    assert doc["axes"]["context"]["labels"] == sorted(CONTEXTS)
    labels = doc["axes"]["context_pair"]["labels"]
    assert [json.loads(label) for label in labels] == [list(pair) for pair in combinations(sorted(CONTEXTS), 2)]
    reversed_pairs = scored.breakdown.with_columns(
        pl.when(pl.col("axis") == "context_pair").then(pl.col("label2")).otherwise(pl.col("label")).alias("label"),
        pl.when(pl.col("axis") == "context_pair").then(pl.col("label")).otherwise(pl.col("label2")).alias("label2"),
    )
    assert _build(scored, breakdown=reversed_pairs) == doc


def test_pair_labels_preserve_unicode_and_json_characters(scored):
    names = dict(zip(CONTEXTS, ('A"α', 'B\\β', 'C\nγ'), strict=True))
    breakdown = scored.breakdown.with_columns(pl.col(c).replace(names) for c in ("label", "label2"))
    doc = _build(scored, breakdown=breakdown, contexts=list(names.values()))
    assert doc["axes"]["context_pair"]["labels"] == [
        json.dumps([x, y], ensure_ascii=False) for x, y in combinations(sorted(names.values()), 2)
    ]


@pytest.mark.parametrize("missing", [float("nan"), None])
def test_reason_is_verbatim_and_present_only_for_null_value(scored, missing):
    reason = "  no entries pass; scorer's text.  "
    results = _replace(scored.results, "context_slope", value=missing, reason=reason)
    results = _replace(results, "context_rho", replicate=missing, reason="unused",
                       replicate_reason="no replicate entries")
    breakdown = _replace(scored.breakdown, "context_amp", value=missing)
    doc = _build(scored, results=results, breakdown=breakdown)
    entry = doc["metrics"]["context_slope"]
    assert entry["statistics"]["value"] is None
    assert entry["facets"] == {"family": "context", "reason": reason}
    assert doc["metrics"]["context_rho"]["statistics"]["replicate"] is None
    assert doc["metrics"]["context_amp"]["values"] == [None] * len(CONTEXTS)
    assert all("reason" not in e["facets"] for n, e in doc["metrics"].items() if n != "context_slope")
    jsonschema.Draft202012Validator(SCHEMA).validate(doc)


def test_context_declarations_are_copied(scored):
    doc = _build(scored)
    doc["statistics"]["value"]["display_name"] = "Changed"
    doc["facets"]["family"]["display_name"] = "Changed"
    doc["axes"]["context"]["display_name"] = "Changed"
    fresh = _build(scored)
    assert fresh["statistics"]["value"]["display_name"] == "Value"
    assert fresh["facets"]["family"]["display_name"] == "Family"
    assert fresh["axes"]["context"]["display_name"] == "Context"


def test_refuses_two_thresholds(scored):
    second = scored.results.filter(pl.col("metric").str.ends_with("_snr")).with_columns(pl.lit(0.8).alias("eta"))
    with pytest.raises(ValueError, match="exactly one row"):
        _build(scored, results=pl.concat([scored.results, second]))


@pytest.mark.parametrize("eta", [0.8, None, float("nan")])
def test_refuses_inconsistent_or_null_threshold(scored, eta):
    with pytest.raises(ValueError, match="threshold"):
        _build(scored, results=_replace(scored.results, "context_slope_snr", eta=eta))


def test_refuses_all_null_thresholds(scored):
    with pytest.raises(ValueError, match="threshold"):
        _build(scored, results=scored.results.with_columns(pl.lit(None).alias("eta")))


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unknown"])
def test_refuses_incomplete_or_repeated_results(scored, kind):
    results = scored.results.slice(1) if kind == "missing" else (
        pl.concat([scored.results, scored.results.head(1)]) if kind == "duplicate" else
        _replace(scored.results, "context_slope", metric="unknown_metric"))
    with pytest.raises(ValueError, match="exactly one row"):
        _build(scored, results=results)


@pytest.mark.parametrize("name", ["context_slope", "context_slope_snr", "context_dda"])
@pytest.mark.parametrize("kind", ["missing", "duplicate"])
def test_refuses_missing_or_duplicate_breakdown(scored, name, kind):
    row = scored.breakdown.filter(pl.col("metric") == name).head(1)
    breakdown = (scored.breakdown.filter(~((pl.col("metric") == name) & (pl.col("label") == row["label"][0])))
                 if kind == "missing" else pl.concat([scored.breakdown, row]))
    with pytest.raises(ValueError, match=kind):
        _build(scored, breakdown=breakdown)


def test_refuses_duplicate_pair_even_when_reversed(scored):
    row = scored.breakdown.filter(pl.col("metric") == "context_dda").head(1)
    row = row.with_columns(pl.col("label2").alias("label"), pl.col("label").alias("label2"))
    with pytest.raises(ValueError, match="duplicate"):
        _build(scored, breakdown=pl.concat([scored.breakdown, row]))


def test_snr_breakdown_uses_only_the_results_threshold(scored):
    other = scored.breakdown.filter(pl.col("metric").str.ends_with("_snr")).with_columns(
        pl.lit(0.8).alias("eta"), pl.lit(123.0).alias("value"))
    assert _build(scored, breakdown=pl.concat([other, scored.breakdown])) == _build(scored)
    wrong = _replace(scored.breakdown, "context_slope_snr", eta=0.8)
    with pytest.raises(ValueError, match="missing"):
        _build(scored, breakdown=wrong)


@pytest.mark.parametrize("reason", [None, ""])
def test_refuses_null_value_without_reason(scored, reason):
    with pytest.raises(ValueError, match="reason"):
        _build(scored, results=_replace(scored.results, "context_slope", value=float("nan"), reason=reason))


@pytest.mark.parametrize("name,floor", [("context_slope", 0.5), ("context_dda", 0.0),
                                       ("context_amp", None), ("context_share", 0.0)])
def test_refuses_floor_mismatch(scored, name, floor):
    with pytest.raises(ValueError, match="floor"):
        _build(scored, results=_replace(scored.results, name, floor=floor))


@pytest.mark.parametrize("value", [float("inf"), -float("inf")])
@pytest.mark.parametrize("where", ["value", "replicate", "breakdown"])
def test_refuses_infinities(scored, value, where):
    changes = ({"breakdown": _replace(scored.breakdown, "context_slope", value=value)} if where == "breakdown"
               else {"results": _replace(scored.results, "context_slope", **{where: value})})
    with pytest.raises(ValueError, match="finite"):
        _build(scored, **changes)


def test_builder_checks_given_settings_before_returning(scored):
    with pytest.raises(ValueError, match="suite.settings"):
        _build(scored, settings={"snr_eta": float("nan")})
