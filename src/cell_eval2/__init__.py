"""cell_eval2 — clean reimplementation of cell-eval metrics."""

from importlib.metadata import PackageNotFoundError, version as _version

from .ceiling import compute_ceiling
from .lfc_nmae_ref import compute_lfc_nmae_reference
from .cellstream import cell_archive_input_type, effective_input_type_cell, score_cellstream
from .config import DiscriminationParams, EvalConfig, FilterParams
from .run import aggregate_metrics, aggregate_metrics_wide, compute_metrics, precompute_cache
from .baseline import BaselineResult, build_generic_baseline
from .prep import normalized_group_means
from .score import score_metrics
from .settings import facts_checker, settings_to_config
from .h5ad_manifest import MemBudget, ScoreResult, score_h5ad_manifest
from .rowstore import read_rowstore_plan, score_rowstore
from .ground_truth_cache import fingerprint_ground_truth_cell_archive

try:
    # Single source of truth: the version is declared only in pyproject.toml, and read here
    # from the INSTALLED package metadata rather than parsed out of the file.
    # ⚠️ That means it cannot drift from the metadata -- NOT that it cannot drift from
    # pyproject.toml. An editable install freezes this at install time and goes on reporting
    # the frozen value as the checkout moves, which is exactly how a build can stamp artifacts
    # with the PREVIOUS release's identity. Reinstall after a version bump, before building
    # anything whose provenance matters.
    __version__ = _version("cell-eval2")
except PackageNotFoundError:  # imported from a source tree without an install
    __version__ = "0.0.0+unknown"
__all__ = [
    "BaselineResult",
    "DiscriminationParams",
    "EvalConfig",
    "FilterParams",
    "MemBudget",
    "ScoreResult",
    "compute_metrics",
    "aggregate_metrics",
    "compute_ceiling",
    "compute_lfc_nmae_reference",
    "aggregate_metrics_wide",
    "build_generic_baseline",
    "cell_archive_input_type",
    "effective_input_type_cell",
    "facts_checker",
    "fingerprint_ground_truth_cell_archive",
    "normalized_group_means",
    "precompute_cache",
    "score_metrics",
    "score_cellstream",
    "score_h5ad_manifest",
    "read_rowstore_plan",
    "score_rowstore",
    "settings_to_config",
]
