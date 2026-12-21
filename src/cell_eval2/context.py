"""Whole-test-set context metrics in the v2 ``cell_mean`` space, on the shared ``moments`` kernel."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping
from functools import partial
from itertools import combinations
from pathlib import Path
from time import perf_counter
from dataclasses import asdict, dataclass, field
from typing import Literal

from anndata import AnnData
import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse

from cell_eval2 import __version__, baseline, cache, ceiling, distances, evaluation_results, io, run
from cell_eval2.metrics import context as metrics
from cell_eval2.config import DEParams, EvalConfig, FilterParams
from cell_eval2.moments import (
    DEFAULT_CELL_MEAN_TARGET_SUM, cell_mean_jackknife, cell_mean_means, group_fraction_sums,
)


def _cell_mean_moments(
    X, group_codes: np.ndarray, n_groups: int, *, target_sum: float, jackknife: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Cell-normalized log means and per-gene delete-one jackknife variances, [P, G] float64.

    The shared ``moments`` cell_mean kernel (the v2 expression metrics' own; spec §5.4) behind
    the family's guards: a jackknifed group needs >= 2 cells and any group >= 1, where the
    kernel would return zeros silently; and the per-gene variances are clipped at 0, since the
    kernel's per-gene sums leave rounding residue of either sign. Zero-library cells contribute
    zeros and remain in the group size.
    """
    codes = np.asarray(group_codes)
    if codes.shape != (X.shape[0],) or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("group_codes must contain one integer per cell")
    if np.any((codes < -1) | (codes >= n_groups)):
        raise ValueError("group_codes must be -1 or in [0, n_groups)")
    codes = codes.astype(np.intp, copy=False)  # NumPy 1.26's bincount refuses uint64
    need = 2 if jackknife else 1
    short = np.bincount(codes[codes >= 0], minlength=n_groups) < need
    if short.any():
        raise ValueError(f"group {int(np.argmax(short))} needs >= {need} cells")
    if sparse.issparse(X) and X.format != "csr":
        X = X.tocsr()  # once: the kernel reads the matrix twice and would convert it per pass
    sums, counts, _ = group_fraction_sums(X, codes, n_groups)
    means = cell_mean_means(sums, counts, target_sum)
    if not jackknife:
        return means, None
    _, q = cell_mean_jackknife(X, codes, n_groups, sums, counts, target_sum, per_gene=True)
    return means, np.maximum(q, 0, out=q)


MIN_CELLS = 4


@dataclass(frozen=True)
class ContextParams:
    pert_col: str = "target"
    control: str = "non-targeting"
    target_gene_map: dict[str, str | None] | None = None
    cell_mean_target_sum: float = DEFAULT_CELL_MEAN_TARGET_SUM
    snr_eta: tuple[float, ...] = (0.9,)
    snr_cpm: float = 5.0
    de: DEParams = field(default_factory=DEParams)
    seed: int = 0
    allow_fractional_counts: bool = False
    device: str = "auto"
    num_threads: int = -1

    def __post_init__(self):
        eta = (float(self.snr_eta),) if np.isscalar(self.snr_eta) else tuple(float(e) for e in self.snr_eta)
        if not eta or any(not np.isfinite(e) or not 0 <= e < 1 for e in eta) or len(set(eta)) != len(eta):
            raise ValueError("snr_eta must contain distinct finite values in [0, 1)")
        object.__setattr__(self, "snr_eta", eta)
        object.__setattr__(self, "snr_cpm", float(self.snr_cpm))
        object.__setattr__(self, "cell_mean_target_sum", float(self.cell_mean_target_sum))
        if not np.isfinite(self.snr_cpm) or self.snr_cpm < 0:
            raise ValueError("snr_cpm must be finite and non-negative")
        if not np.isfinite(self.cell_mean_target_sum) or self.cell_mean_target_sum <= 0:
            raise ValueError("cell_mean_target_sum must be finite and positive")
        try:
            seed = int(self.seed)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("seed must be an integer") from exc
        if seed != self.seed:
            raise ValueError("seed must be an integer")
        object.__setattr__(self, "seed", seed)
        # Integers only: a bool or a fractional count must not be coerced (int(-1.5) == -1 would
        # silently select every core), matching EvalConfig's own refusal.
        if isinstance(self.num_threads, (bool, np.bool_)) or not isinstance(self.num_threads, (int, np.integer)):
            raise ValueError(f"num_threads must be an integer, got {self.num_threads!r}")
        object.__setattr__(self, "num_threads", int(self.num_threads))
        if not isinstance(self.allow_fractional_counts, (bool, np.bool_)):
            raise ValueError(f"allow_fractional_counts must be a bool, got {self.allow_fractional_counts!r}")
        object.__setattr__(self, "allow_fractional_counts", bool(self.allow_fractional_counts))
        if self.target_gene_map is not None:
            if not isinstance(self.target_gene_map, Mapping) or any(
                not isinstance(k, str) or (v is not None and not isinstance(v, str))
                for k, v in self.target_gene_map.items()
            ):
                raise ValueError("target_gene_map must map string keys to strings or None")
            object.__setattr__(self, "target_gene_map",
                               {str(k): None if v is None else str(v) for k, v in self.target_gene_map.items()})
        if self.de.mean_calc != "arithmetic" or self.de.backend == "deseq2":
            raise ValueError("context requires arithmetic rank-backend DE to preserve the pseudobulk-delta / DE-LFC sign identity")


# DE inputs are constants of this family's definition: a per-context default change
# must not reach a context value. Changing a pin requires a metric version bump.
_DE_INPUTS = {
    "target_sum": 1e6,
    "filter": partial(FilterParams, filter_gene_min_cpm_cell=5.0),
    "version": "v2",
    "input_type": "counts",
    "autodetect_input_type": False,
    "allow_discrete": False,
    "validate_input": True,
    "max_counts_per_cell": 1e6,
}


def _eval_config(params) -> EvalConfig:
    return EvalConfig(pert_col=params.pert_col, control=params.control, de=params.de,
                      device=params.device, num_threads=params.num_threads,
                      allow_fractional_counts=params.allow_fractional_counts,
                      target_gene_map=params.target_gene_map,
                      cell_mean_target_sum=params.cell_mean_target_sum,
                      **{key: value() if callable(value) else value for key, value in _DE_INPUTS.items()})


def resolve_targets(label_counts: Mapping[str, Mapping[str, int]], *, control: str,
                    min_cells: int = MIN_CELLS) -> tuple[list[str], dict[str, list[str]]]:
    """Intersect eligible real targets and report present labels outside the intersection."""
    eligible = []
    for context, counts in label_counts.items():
        if counts.get(control, 0) < min_cells:
            raise ValueError(f"context {context!r} control {control!r} needs >= {min_cells} cells")
        eligible.append({label for label, n in counts.items() if label != control and n >= min_cells})
    targets = set.intersection(*eligible) if eligible else set()
    if not targets:
        raise ValueError("no targets have enough real cells in every context")
    return sorted(targets), {c: sorted(set(counts) - targets - {control}) for c, counts in label_counts.items()}


def _validate_side(adata, *, side: Literal["real", "pred"], params, cfg,
                   genes_ref: np.ndarray | None) -> np.ndarray:
    if params.pert_col not in adata.obs.columns:
        raise ValueError(f"perturbation column {params.pert_col!r} missing from {side}.obs")
    io.require_pert_labels(adata.obs[params.pert_col], params.pert_col, side=side)
    genes = np.asarray(adata.var_names, dtype=str)
    if genes_ref is not None:
        io.validate_gene_axis(genes, genes_ref)
    run._validate_input_once(adata, "counts", allow_fractional=side == "pred" and params.allow_fractional_counts)
    run._check_scale_limit_once(adata, "counts", cfg.max_counts_per_cell)
    return genes


def _check_pred_covers(pred_labels: np.ndarray, targets: list[str], context: str) -> None:
    missing = sorted(set(targets) - set(pred_labels))
    if missing:
        raise ValueError(f"context {context!r} prediction missing {len(missing)} targets: {missing[:20]}")


logger = logging.getLogger(__name__)
_NO_GENES = "no genes left after removing the panel's target genes"
_DE_COLUMNS = ["target", "feature", "p_adj", "log2_fold_change"]


@dataclass(frozen=True)
class ContextResult:
    results: pl.DataFrame
    breakdown: pl.DataFrame
    meta: dict
    document: dict | None = None


@dataclass(frozen=True)
class _Moments:
    means: np.ndarray
    q: np.ndarray
    de: pl.DataFrame


@dataclass(frozen=True)
class _RealSide:
    labels: list[str]
    label_counts: dict[str, int]
    full: _Moments
    h1: _Moments
    h2: _Moments


def _codes(adata, labels, pert_col):
    index = {label: i for i, label in enumerate(labels)}
    return np.array([index.get(label, -1) for label in adata.obs[pert_col].astype(str)], dtype=np.int64)


def _minimal_adata(adata, pert_col):
    """Share counts, retaining only plain-string labels and axis names."""
    return AnnData(X=adata.X,
                   obs=pd.DataFrame({pert_col: np.asarray(adata.obs[pert_col], dtype=str)},
                                    index=adata.obs_names, dtype=object),
                   var=pd.DataFrame(index=adata.var_names))


def _real_side(adata, *, params, cfg, genes_ref) -> _RealSide:
    _validate_side(adata, side="real", params=params, cfg=cfg, genes_ref=genes_ref)
    counts = {str(label): int(n) for label, n in adata.obs[params.pert_col].astype(str).value_counts().items()}
    if counts.get(params.control, 0) < MIN_CELLS:
        raise ValueError(f"control {params.control!r} needs >= {MIN_CELLS} cells")
    labels = sorted(label for label, n in counts.items() if label != params.control and n >= MIN_CELLS)
    if not labels:
        raise ValueError("no targets have enough real cells in this context")
    labels.append(params.control)

    def moments(data):
        codes = _codes(data, labels, params.pert_col)
        means, q = _cell_mean_moments(data.X, codes, len(labels), target_sum=params.cell_mean_target_sum)
        cohort = _minimal_adata(data if np.all(codes >= 0) else data[codes >= 0], params.pert_col)
        de = run._compute_de_side(cohort, cfg=cfg, fp=None, store=None, side="real")
        return _Moments(means, q, de.select(_DE_COLUMNS))

    full = moments(adata)
    # The whole-file split consumes RNG draws for labels outside the cohort too.
    split_data = _minimal_adata(adata, params.pert_col)
    h1, h2 = ceiling._disjoint_halves(split_data, params.pert_col, params.control, params.seed)
    del split_data
    h1_moments = moments(h1)
    del h1
    h2_moments = moments(h2)
    del h2
    return _RealSide(labels, counts, full, h1_moments, h2_moments)


def _restrict(side: _RealSide, targets: list[str]) -> dict[str, _Moments]:
    positions = {label: i for i, label in enumerate(side.labels)}
    take = [positions[t] for t in targets] + [len(side.labels) - 1]
    return {name: _Moments(m.means[take], m.q[take], m.de.filter(pl.col("target").is_in(targets)))
            for name in ("full", "h1", "h2") for m in [getattr(side, name)]}


def _pred_means(adata, targets, params) -> np.ndarray:
    means, _ = _cell_mean_moments(adata.X, _codes(adata, targets, params.pert_col), len(targets),
                                  target_sum=params.cell_mean_target_sum, jackknife=False)
    return means


@dataclass(frozen=True)
class _FamilyValues:
    interaction: metrics.InteractionScores
    snr: dict[float, metrics.InteractionScores]
    dda: metrics.DdaScores
    gates: dict[tuple[str, str], metrics.DdaGate]
    snr_counts: dict[str, dict]


def _truth_arrays(truth, panel_cols):
    delta = {c: distances.panel_reduced(m.means[:-1] - m.means[-1], panel_cols) for c, m in truth.items()}
    q = {c: distances.panel_reduced(m.q[:-1], panel_cols) for c, m in truth.items()}
    a, gamma = metrics.decompose(delta)
    var_a, var_gamma = metrics.noise_variances(q)
    return a, gamma, var_a, var_gamma


def _score_family(truth: Mapping[str, _Moments], pred_delta: Mapping[str, np.ndarray], *,
                  targets, genes, panel_cols, own_gene, params) -> _FamilyValues:
    gates = {(x, y): metrics.dda_gate(truth[x].de, truth[y].de, targets=targets, genes=genes,
                                     own_gene=own_gene, p_adj_threshold=params.de.p_adj_threshold,
                                     min_abs_log2fc=params.de.min_abs_log2fc)
             for x, y in combinations(truth, 2)}
    dda = metrics.dda_score(pred_delta, gates)
    snr, counts = {}, {}
    if len(panel_cols) == len(genes):
        interaction = metrics.undefined_interaction(truth, _NO_GENES)
        for eta in params.snr_eta:
            snr[eta] = interaction
            counts[str(eta)] = {"n_entries": 0, "genes_per_target_median": 0., "genes_per_target_p10": 0.}
    else:
        _, gamma, _, var_gamma = _truth_arrays(truth, panel_cols)
        reduced_pred = {c: distances.panel_reduced(d, panel_cols) for c, d in pred_delta.items()}
        _, gamma_hat = metrics.decompose(reduced_pred)
        interaction = metrics.interaction_scores(gamma_hat, gamma, var_gamma, delta_hat=reduced_pred)
        means, q = {c: m.means for c, m in truth.items()}, {c: m.q for c, m in truth.items()}
        for eta in params.snr_eta:
            mask = metrics.high_snr_mask(means, q, eta=eta, cpm=params.snr_cpm,
                                         target_sum=params.cell_mean_target_sum, panel_cols=panel_cols)
            snr[eta] = metrics.interaction_scores(gamma_hat, gamma, var_gamma, delta_hat=reduced_pred, mask=mask)
            per_target = mask.sum(axis=1)
            counts[str(eta)] = {"n_entries": int(mask.sum()), "genes_per_target_median": float(np.median(per_target)),
                                "genes_per_target_p10": float(np.percentile(per_target, 10))}
    return _FamilyValues(interaction, snr, dda, gates, counts)


def _replicate(h1: Mapping[str, _Moments], h2: Mapping[str, _Moments],
               score_family: Callable) -> list[_FamilyValues]:
    return [score_family(truth=truth, pred_delta={c: m.means[:-1] - m.means[-1] for c, m in pred.items()})
            for pred, truth in ((h1, h2), (h2, h1))]


def _family_rows(family):
    """Key each predictive value and its breakdown for direction-wise averaging."""
    rows = {}
    for eta, scores in [(None, family.interaction), *family.snr.items()]:
        for field_name in ("slope", "rho", "amp"):
            name = f"context_{field_name}" + ("_snr" if eta is not None else "")
            value = metrics.Value(getattr(scores.pooled, field_name), scores.pooled.reason)
            breakdown = {("context", c, None): (metrics.Value(getattr(v, field_name), v.reason), scores.n_entries)
                         for c, v in scores.by_context.items()}
            rows[name, eta] = value, scores.n_entries, breakdown
    rows["context_dda", None] = (family.dda.dda, family.dda.n_pairs,
                                 {("context_pair", x, y): item for (x, y), item in family.dda.by_pair.items()})
    return rows


def _mean_values(left, right):
    for value in (left, right):
        if np.isnan(value.value):
            return metrics.Value(np.nan, value.reason)
    return metrics.Value((left.value + right.value) / 2)


def _tables(actual, replicate, reference, *, n_contexts, n_targets, params):
    values = _family_rows(actual)
    directions = [_family_rows(v) for v in replicate]
    values["context_share", None] = (reference.share, reference.n_entries,
                                     {("context", c, None): (v, reference.n_entries) for c, v in reference.share_by_context.items()})
    values["context_xcos", None] = (reference.xcos, reference.n_entries,
                                    {("context_pair", x, y): (v, reference.n_entries) for (x, y), v in reference.xcos_by_pair.items()})
    result_rows, breakdown_rows = [], []
    for name, entry in metrics.CONTEXT_METRICS.items():
        for eta in params.snr_eta if name.endswith("_snr") else (None,):
            key = name, eta
            value, count, breakdown = values[key]
            rep = None if entry.kind == "reference" else _mean_values(directions[0][key][0], directions[1][key][0])
            result_rows.append((name, eta, value.value, entry.floor, rep.value if rep else None, entry.kind,
                                n_contexts, n_targets, count, entry.version, value.reason, rep.reason if rep else None))
            for (axis, label, label2), (bvalue, bcount) in breakdown.items():
                bkey = axis, label, label2
                brep = None if entry.kind == "reference" else _mean_values(directions[0][key][2][bkey][0], directions[1][key][2][bkey][0])
                breakdown_rows.append((name, eta, axis, label, label2, bvalue.value, brep.value if brep else None,
                                       bcount, bvalue.reason, brep.reason if brep else None))
    result_schema = {"metric": pl.String, "eta": pl.Float64, "value": pl.Float64, "floor": pl.Float64,
                     "replicate": pl.Float64, "kind": pl.String, "n_contexts": pl.Int64, "n_targets": pl.Int64,
                     "n_entries": pl.Int64, "version": pl.Int64, "reason": pl.String, "replicate_reason": pl.String}
    breakdown_schema = {"metric": pl.String, "eta": pl.Float64, "axis": pl.String, "label": pl.String,
                        "label2": pl.String, "value": pl.Float64, "replicate": pl.Float64, "n_entries": pl.Int64,
                        "reason": pl.String, "replicate_reason": pl.String}
    return (pl.DataFrame(result_rows, schema=result_schema, orient="row"),
            pl.DataFrame(breakdown_rows, schema=breakdown_schema, orient="row"))


def _input_record(adata, params):
    labels = set(adata.obs[params.pert_col].astype(str))
    return {"n_cells": adata.n_obs, "n_targets": len(labels - {params.control}),
            "fingerprint": cache.fingerprint_adata(adata, pert_col=params.pert_col, strict=True)}


def _json_scalar(value):
    """JSON fallback for NumPy scalars that reach the metadata, e.g. a ``DEParams`` field given as
    ``np.float32``; anything else is still refused, so a real serialization bug stays loud."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _load(source):
    data = io.load_anndata(source)
    return data.to_memory() if data.isbacked else data


def _document_settings(params, cfg, backend):
    from cell_eval2.settings import engine_record

    raw = {"scoring_path": "context", "pert_col": params.pert_col, "control": params.control,
           "target_gene_map": params.target_gene_map,
           "cell_mean_target_sum": params.cell_mean_target_sum, "snr_eta": params.snr_eta[0],
           "snr_cpm": params.snr_cpm, "seed": params.seed, "device": run._cache_device(cfg),
           "de": {**asdict(params.de), "backend": backend, "engine": engine_record(backend)}}
    raw["de"].pop("lfc_nmae_clip")  # The context family computes no lfc_nmae.
    return json.loads(json.dumps(raw, allow_nan=False, default=_json_scalar))


def score_context(
    contexts: Mapping[str, tuple[str | os.PathLike | AnnData, str | os.PathLike | AnnData]], *,
    params: ContextParams | None = None, outdir: str | os.PathLike | None = None,
) -> ContextResult:
    """Score a whole multi-context count test set, with floors and split-half replicates.

    Real cells are processed one context at a time. Only grouped moments and DE
    tables survive each pass; predictions require grouped means only.
    """
    started = perf_counter()
    if len(contexts) < 2:
        raise ValueError("context scoring requires at least two contexts")
    if any(not isinstance(name, str) or not name for name in contexts):
        raise ValueError("context names must be nonempty strings")
    if len(set(contexts)) != len(contexts):
        raise ValueError("context names must be unique")
    params = ContextParams() if params is None else params
    cfg = _eval_config(params)
    if outdir is not None:
        evaluation_results.remove_stale_document(outdir)
    sides, records, genes = {}, {}, None
    for c, (source, _) in contexts.items():
        adata = _load(source)
        sides[c] = _real_side(adata, params=params, cfg=cfg, genes_ref=genes)
        if genes is None:
            genes = np.asarray(adata.var_names, dtype=str)
        records[c] = {"real": _input_record(adata, params)}
        del adata
    targets, dropped = resolve_targets({c: s.label_counts for c, s in sides.items()}, control=params.control)
    for c, labels in dropped.items():
        if labels:
            logger.warning("Context %s: dropped real targets %s", c, labels)
    panel_labels = sorted(set().union(*(set(s.label_counts) for s in sides.values())) - {params.control})
    panel_cols = distances.resolve_panel_columns(panel_labels, genes, target_gene_map=params.target_gene_map)
    own_gene = distances.resolve_exclusion_columns(targets, genes, target_gene_map=params.target_gene_map,
                                                   gate_labels=panel_labels)
    restricted = {c: _restrict(side, targets) for c, side in sides.items()}
    del sides
    truth = {c: m["full"] for c, m in restricted.items()}
    h1 = {c: m["h1"] for c, m in restricted.items()}
    h2 = {c: m["h2"] for c, m in restricted.items()}
    real_done = perf_counter()
    pred_delta, ignored = {}, {}
    for c, (_, source) in contexts.items():
        adata = _load(source)
        _validate_side(adata, side="pred", params=params, cfg=cfg, genes_ref=genes)
        labels = np.asarray(adata.obs[params.pert_col].astype(str))
        _check_pred_covers(labels, targets, c)
        # Predictions normally carry control cells; both sides' deltas use the real control, so
        # the prediction's control is ignored silently (CS-D21) and only other labels are reported.
        extra = sorted(set(labels) - set(targets) - {params.control})
        ignored[c] = len(extra)
        if extra:
            logger.warning("Context %s: ignoring prediction labels %s", c, extra)
        records[c]["pred"] = _input_record(adata, params)
        pred_delta[c] = _pred_means(adata, targets, params) - truth[c].means[-1]
        del adata
    pred_done = perf_counter()
    scorer = partial(_score_family, targets=targets, genes=genes, panel_cols=panel_cols, own_gene=own_gene, params=params)
    actual = scorer(truth=truth, pred_delta=pred_delta)
    replicate = _replicate(h1, h2, scorer)
    reference = (metrics.undefined_reference(truth, _NO_GENES) if len(panel_cols) == len(genes)
                 else metrics.reference_scores(*_truth_arrays(truth, panel_cols)))
    results, breakdown = _tables(actual, replicate, reference, n_contexts=len(contexts), n_targets=len(targets), params=params)
    backend = run._cache_backend(cfg)
    if len(params.snr_eta) == 1:
        document = evaluation_results.build_context_document(
            results, breakdown, contexts=list(contexts), settings=_document_settings(params, cfg, backend))
    else:
        document = None
        logger.warning("evaluation_results.json holds one SNR threshold; not written for snr_eta=%s", params.snr_eta)
    gates = []
    for x, y in combinations(contexts, 2):
        record = {"x": x, "y": y}
        # _replicate returns truth-H2 first, truth-H1 second.
        for name, family in (("full", actual), ("h1", replicate[1]), ("h2", replicate[0])):
            gate = family.gates[x, y]
            record[name] = {"pairs": len(gate.t), "targets": gate.n_targets}
        gates.append(record)
    meta = {"family": "context", "family_version": metrics.CONTEXT_METRICS_VERSION,
            "metric_versions": {name: m.version for name, m in metrics.CONTEXT_METRICS.items()},
            "cell_eval2_version": __version__, "params": asdict(params), "de_backend": backend,
            "environment": baseline._environment_record(backend), "contexts": records,
            "n_targets": len(targets), "targets_dropped": dropped, "pred_labels_ignored": ignored,
            "snr": actual.snr_counts, "dda_gates": gates,
            "timings_s": {"real": real_done - started, "pred": pred_done - real_done,
                          "metrics": perf_counter() - pred_done, "total": perf_counter() - started}}
    if outdir is not None:
        metadata_json = json.dumps(meta, indent=2, allow_nan=False, default=_json_scalar) + "\n"
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        results.write_csv(out / "context_results.csv")
        breakdown.write_csv(out / "context_breakdown.csv")
        (out / "context_meta.json").write_text(metadata_json, encoding="utf-8")
        if document is not None:
            evaluation_results.write_document(document, out / evaluation_results.FILENAME)
    return ContextResult(results, breakdown, meta, document)
