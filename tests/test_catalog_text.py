import pytest

from cell_eval2.catalog import CATALOG, CONTEXT_CATALOG
from cell_eval2.catalog_text import (AXES, FACETS, FAMILIES, METRIC_TEXT, STATISTICS,
                                     CONTEXT_AXES, CONTEXT_FACETS, CONTEXT_STATISTICS,
                                     de_method, metric_text, text_key)

_K = (50, 100, 200, 500)
FAMILY_MEMBERS = {   # design §7, verbatim
    "expr": {"expr_mae", "expr_mse", "expr_mse_unbiased", "expr_mse_unbiased_capped",
             "expr_distance_unbiased", "expr_real_mass_ratio", "expr_mse_unbiased_capped_norm"},
    "delta": {"delta_mae", "delta_mse", "delta_pearson", "delta_pearson_degs"},
    "pds": {"pds_l1", "pds_l2", "pds_cosine"},
    "overlap": {"overlap", "precision", *(f"overlap_top{k}" for k in _K),
                *(f"precision_top{k}" for k in _K)},
    "significance": {"nsig_counts_real", "nsig_counts_pred", "nsig_spearman", "sig_recall",
                     "sig_jaccard", "pr_auc", "roc_auc"},
    "lfc": {"lfc_spearman", "lfc_spearman_pos", "lfc_spearman_neg", "lfc_nmae"},
    "direction": {"model_direction_match", "direction_match", "direction_precision",
                  "direction_sensitivity", "direction_sensitivity_universe",
                  "direction_fidelity", "direction_fidelity_raw", "direction_coverage",
                  "direction_yield", "direction_yield_raw", "direction_fidelity_yield",
                  "direction_fidelity_yield_raw", "direction_reach", "direction_reach_raw",
                  "direction_reach_unbounded", "direction_reach_unbounded_raw"},
    "agreement": {"overlap_adjusted", "precision_adjusted", "sig_recall_adjusted", "sig_mcc"},
    "covariance": {"cell_cov_corr", "cell_cov_eig_ratio", "cell_cov_ccc"},
    "context": {"context_slope", "context_rho", "context_amp", "context_slope_snr",
                "context_rho_snr", "context_amp_snr", "context_dda", "context_share",
                "context_xcos"},
}


def test_generated_tables_match_draft_and_emit_round_trip():
    from cell_eval2 import catalog_text

    # `catalog_text_sync` is `internal:tools/catalog_text_sync.py`, on pytest's pythonpath here.
    # `tools/**` does not ship (PUBLISH_SET.txt), so in the public tree this test skips instead
    # of breaking collection.
    sync = pytest.importorskip("catalog_text_sync", exc_type=ModuleNotFoundError)
    tables = sync.parse_draft(sync.DRAFT.read_text())
    emitted = {"MetricText": catalog_text.MetricText}
    exec(sync.emit(tables), emitted)
    for name, table in tables.items():
        assert sync.differences(table, getattr(catalog_text, name), name) == []
        assert sync.differences(table, emitted[name], name) == []


@pytest.mark.parametrize("replacement", [
    "| `value` | Value | Missing combine. |",
    "| `value` | Value | Empty combine. |  |",
    "| `value` | Value | Missing terminator. | `mean`",
    "| `value` | Value | Duplicate key. | `mean` |\n| `value` | Value | Again. | `mean` |",
])
def test_context_declarations_reject_malformed_rows(replacement):
    # `catalog_text_sync` is `internal:tools/catalog_text_sync.py`, on pytest's pythonpath here.
    # `tools/**` does not ship (PUBLISH_SET.txt), so in the public tree this test skips instead
    # of breaking collection.
    sync = pytest.importorskip("catalog_text_sync", exc_type=ModuleNotFoundError)
    before, context = sync.DRAFT.read_text().split("## Context declarations\n", 1)
    row = next(line for line in context.splitlines() if line.startswith("| `value` |"))
    with pytest.raises(ValueError):
        sync.parse_draft(before + "## Context declarations\n" + context.replace(row, replacement))


def test_every_catalog_entry_has_one_row_and_every_row_an_entry():
    assert {text_key(n) for n in CATALOG.keys() | CONTEXT_CATALOG.keys()} == set(METRIC_TEXT)
    assert len(METRIC_TEXT) == 67


def test_both_de_families_share_their_row():
    for n in CATALOG:
        if n.startswith("de_wilcoxon_"):
            assert metric_text(n) is metric_text(n.replace("de_wilcoxon_", "de_deseq2_", 1))


def test_families_are_the_design_table():
    got = {f: {k for k, t in METRIC_TEXT.items() if t.family == f} for f in FAMILIES}
    assert got == FAMILY_MEMBERS
    assert FAMILIES[-1] == "context"


def test_text_is_one_plain_sentence_and_non_empty():
    for key, t in METRIC_TEXT.items():
        assert t.display_name and t.display_name == t.display_name.strip(), key
        assert t.description.endswith(".") and ". " not in t.description[:-1], key
        assert "`" not in t.display_name + t.description, key


def test_bounds_follow_the_draft():
    def b(k):
        return METRIC_TEXT[k].min, METRIC_TEXT[k].max
    assert b("pr_auc") == (0.0, 1.0) and b("sig_mcc") == (-1.0, 1.0)
    assert b("direction_fidelity") == b("direction_fidelity_yield") == (-20.0, 1.0)
    assert b("lfc_nmae") == b("cell_cov_eig_ratio") == (0.0, None)
    assert b("direction_yield") == b("expr_mse_unbiased_capped_norm") == (None, None)
    assert {name: b(name) for name in CONTEXT_CATALOG} == {
        name: ((0.0, 1.0) if name == "context_dda" else
               (0.0, None) if name in ("context_amp", "context_amp_snr") else (None, None))
        for name in FAMILY_MEMBERS["context"]
    }
    for key, t in METRIC_TEXT.items():
        if t.min is not None and t.max is not None:
            assert t.min < t.max, key


def test_de_method_only_on_de_metrics():
    for n, spec in CATALOG.items():
        assert (de_method(n) is None) == (spec.kind != "de"), n
    assert de_method("de_wilcoxon_overlap") == "wilcoxon"
    assert de_method("de_deseq2_overlap") == "deseq2"


def test_declarations():
    assert {s: d["combine"] for s, d in STATISTICS.items()} == {
        "count": "sum", "null_count": "sum", "mean": "mean", "std": "none", "min": "none",
        "max": "none", "median": "none", "value": "mean", "ratio_of_sums": "mean"}
    assert list(AXES) == ["perturbation"] and list(FACETS) == ["family", "kind", "de_method"]
    for d in (*STATISTICS.values(), *AXES.values(), *FACETS.values(),
              *CONTEXT_STATISTICS.values(), *CONTEXT_AXES.values(), *CONTEXT_FACETS.values()):
        assert d["display_name"] and d["description"].endswith(".")
        assert "`" not in d["display_name"] + d["description"]


def test_per_context_declarations_are_unchanged():
    assert STATISTICS == {
        'count': {
            'display_name': 'Count',
            'description': "Number of the metric's values along its axis, null values included.",
            'combine': 'sum',
        },
        'null_count': {
            'display_name': 'Null count',
            'description': "Number of null values along the metric's axis.",
            'combine': 'sum',
        },
        'mean': {
            'display_name': 'Mean',
            'description': "Arithmetic mean of the metric's values along its axis, excluding null values.",
            'combine': 'mean',
        },
        'std': {
            'display_name': 'Standard deviation',
            'description': "Sample standard deviation of the metric's values along its axis, excluding null values; null when fewer than 2 values remain.",
            'combine': 'none',
        },
        'min': {
            'display_name': 'Minimum',
            'description': "Smallest of the metric's values along its axis, excluding null values.",
            'combine': 'none',
        },
        'max': {
            'display_name': 'Maximum',
            'description': "Largest of the metric's values along its axis, excluding null values.",
            'combine': 'none',
        },
        'median': {
            'display_name': 'Median',
            'description': "Median of the metric's values along its axis, excluding null values.",
            'combine': 'none',
        },
        'value': {
            'display_name': 'Value',
            'description': "The metric's single value for the scoring call, computed over the whole context.",
            'combine': 'mean',
        },
        'ratio_of_sums': {
            'display_name': 'Ratio of sums',
            'description': "Sum of the metric's numerator over the scored perturbations divided by the sum of its denominator, over the perturbations where both are finite.",
            'combine': 'mean',
        },
    }
    assert AXES == {
        'perturbation': {
            'display_name': 'Perturbation',
            'description': 'One perturbation of the scored context, labeled as in the input data.',
        },
    }
    assert FACETS == {
        'family': {
            'display_name': 'Family',
            'description': 'The topic group of the metric.',
        },
        'kind': {
            'display_name': 'Input',
            'description': 'What the metric reads: a differential-expression table (de), pseudobulk expression profiles (anndata), or single cells (cell).',
        },
        'de_method': {
            'display_name': 'DE method',
            'description': 'The differential-expression test that produced the DE tables.',
        },
    }


def test_context_declarations_match_approved_text():
    assert CONTEXT_STATISTICS == {
        'value': {
            'display_name': 'Value',
            'description': "The metric's value over the whole test set of the scoring call: all its contexts, or all its context pairs.",
            'combine': 'mean',
        },
        'floor': {
            'display_name': 'Floor',
            'description': "The metric's value for a prediction without skill, from its definition: 0, or 0.5 for the direction accuracy.",
            'combine': 'mean',
        },
        'replicate': {
            'display_name': 'Split-half replicate',
            'description': "The mean of the metric's two values when one half of each context's real cells is scored as the prediction against the other half and the other way round: a half-depth reference value of the real data, not a ceiling.",
            'combine': 'mean',
        },
    }
    assert CONTEXT_AXES == {
        'context': {
            'display_name': 'Context',
            'description': 'One context (cell line) of the test set, named as in the scoring call.',
        },
        'context_pair': {
            'display_name': 'Context pair',
            'description': 'One pair of contexts of the test set, written as a JSON array of the two context names in sorted order.',
        },
    }
    assert CONTEXT_FACETS == {
        'family': {
            'display_name': 'Family',
            'description': 'The topic group of the metric.',
        },
        'reason': {
            'display_name': 'Missing-value reason',
            'description': "Why the metric's value is null, as the scorer reports it.",
        },
    }
