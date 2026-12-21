from dataclasses import FrozenInstanceError, astuple, replace
import subprocess
import sys

import pytest

from cell_eval2.catalog import (CATALOG, CONTEXT_CATALOG, CONTEXT_HEADLINE, PROFILES,
                                resolve_metrics)
from cell_eval2.metrics.context import CONTEXT_METRICS, CONTEXT_METRICS_VERSION, ContextMetric


EXPECTED = [
    ("context_slope", "score", "higher", 0., "context", "continuous", 1),
    ("context_rho", "diagnostic", "higher", 0., "context", "continuous", 1),
    ("context_amp", "diagnostic", None, 0., "context", "continuous", 1),
    ("context_slope_snr", "score", "higher", 0., "context", "continuous", 1),
    ("context_rho_snr", "diagnostic", "higher", 0., "context", "continuous", 1),
    ("context_amp_snr", "diagnostic", None, 0., "context", "continuous", 1),
    ("context_dda", "score", "higher", .5, "context_pair", "exact", 1),
    ("context_share", "reference", None, None, "context", "continuous", 1),
    ("context_xcos", "reference", None, None, "context_pair", "continuous", 1),
]


def test_context_catalog_table():
    assert CONTEXT_HEADLINE == "value"
    assert list(CONTEXT_CATALOG) == [row[0] for row in EXPECTED]
    assert [astuple(spec) for spec in CONTEXT_CATALOG.values()] == EXPECTED
    assert all(spec.name == name for name, spec in CONTEXT_CATALOG.items())


def test_context_registry_matches_original_values():
    descriptions = [
        "Reproduced share of the real interaction.",
        "Cosine with the noise-corrected interaction.",
        "Predicted interaction amplitude relative to truth.",
        "Interaction slope on high-SNR entries.",
        "Interaction cosine on high-SNR entries.",
        "Interaction amplitude on high-SNR entries.",
        "Direction accuracy on discordant real DE entries.",
        "Context-specific share of target-specific signal.",
        "Cross-context target-response cosine.",
    ]
    assert CONTEXT_METRICS_VERSION == 1
    assert list(CONTEXT_METRICS) == [row[0] for row in EXPECTED]
    assert list(CONTEXT_METRICS.values()) == [
        ContextMetric(name, version, role, direction or "none", floor, description)
        for (name, role, direction, floor, _, _, version), description
        in zip(EXPECTED, descriptions, strict=True)
    ]


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.0, "1", None])
def test_context_version_refusals(bad):
    with pytest.raises(ValueError, match="version"):
        replace(CONTEXT_CATALOG["context_slope"], version=bad)


@pytest.mark.parametrize("field,bad", [
    ("role", "unknown"), ("role", None),
    ("direction", "lower"), ("direction", "none"),
    ("axis", "perturbation"), ("axis", None),
    ("tolerance", "loose"), ("tolerance", None),
])
def test_context_identity_field_refusals(field, bad):
    with pytest.raises(ValueError, match=field):
        replace(CONTEXT_CATALOG["context_slope"], **{field: bad})


@pytest.mark.parametrize("name,floor", [
    ("context_share", 0.), ("context_slope", None), ("context_rho", None),
])
def test_context_floor_refusals(name, floor):
    with pytest.raises(ValueError, match="floor"):
        replace(CONTEXT_CATALOG[name], floor=floor)


def test_context_specs_are_frozen():
    with pytest.raises(FrozenInstanceError):
        CONTEXT_CATALOG["context_slope"].version = 2


def test_context_metrics_stay_out_of_the_per_context_catalog():
    assert set(CONTEXT_CATALOG).isdisjoint(CATALOG)
    assert all(set(CONTEXT_CATALOG).isdisjoint(members) for members in PROFILES.values())
    for name in CONTEXT_CATALOG:
        with pytest.raises(ValueError, match="unknown metric name"):
            resolve_metrics([name])


@pytest.mark.parametrize("module", ["cell_eval2.metrics.context", "cell_eval2.catalog", "cell_eval2"])
def test_fresh_imports(module):
    subprocess.run([sys.executable, "-c", f"import {module}"], check=True,
                   capture_output=True, text=True)
