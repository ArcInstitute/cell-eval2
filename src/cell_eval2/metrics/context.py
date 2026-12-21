"""Array math and the catalog-backed registry for the context family."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import polars as pl

from cell_eval2.catalog import CONTEXT_CATALOG
from cell_eval2.de import apply_lfc_floor, normalize_de_schema

from cell_eval2.distances import panel_reduced
from cell_eval2.moments import signal_fraction_mask


@dataclass(frozen=True)
class Value:
    value: float
    reason: str | None = None


@dataclass(frozen=True)
class Trio:
    slope: float
    rho: float
    amp: float
    reason: str | None = None


@dataclass(frozen=True)
class InteractionScores:
    pooled: Trio
    by_context: dict[str, Trio]
    n_entries: int


@dataclass(frozen=True)
class ReferenceScores:
    share: Value
    share_by_context: dict[str, Value]
    xcos: Value
    xcos_by_pair: dict[tuple[str, str], Value]
    n_entries: int


def decompose(deltas) -> tuple[dict, dict]:
    """Remove each context's generic response, then the shared target response."""
    a = {c: d - d.mean(axis=0) for c, d in deltas.items()}
    shared = sum(a.values()) / len(a)
    return a, {c: v - shared for c, v in a.items()}


def noise_variances(q) -> tuple[dict, dict]:
    """Propagate independent target-mean jackknife variances through centering."""
    n = next(iter(q.values())).shape[0]
    k = len(q)
    var_a = {c: v * (1 - 2 / n) + v.sum(0) / n**2 for c, v in q.items()}
    var_gamma = {c: (1 - 1 / k)**2 * v + sum(w for o, w in var_a.items() if o != c) / k**2
                 for c, v in var_a.items()}
    return var_a, var_gamma


def undefined_interaction(contexts, reason) -> InteractionScores:
    trio = Trio(np.nan, np.nan, np.nan, reason)
    return InteractionScores(trio, {c: trio for c in contexts}, 0)


def undefined_reference(contexts, reason) -> ReferenceScores:
    value = Value(np.nan, reason)
    return ReferenceScores(value, {c: value for c in contexts}, value,
                           {pair: value for pair in combinations(contexts, 2)}, 0)


def interaction_scores(gamma_hat, gamma, var_gamma, *, delta_hat,
                       mask: np.ndarray | None = None) -> InteractionScores:
    """Noise-corrected slope, cosine and amplitude on a shared entry mask.

    The cancellation guard always reads ALL predicted delta entries, including
    entries outside the scoring mask. Undefined denominators precede the guard.
    """
    if mask is None:
        mask = np.ones_like(next(iter(gamma.values())), dtype=bool)
    n_entries = int(mask.sum())
    if not n_entries:
        return undefined_interaction(gamma, "empty entry mask")
    energy_ref = sum(float(np.square(d).sum()) for d in delta_hat.values())
    terms = {c: (float((gamma_hat[c][mask] * g[mask]).sum()),
                 float((g[mask] ** 2 - var_gamma[c][mask]).sum()),
                 float((gamma_hat[c][mask] ** 2).sum())) for c, g in gamma.items()}

    def score(dot, energy, pred_energy):
        if not np.isfinite(energy) or energy <= 0:
            return Trio(np.nan, np.nan, np.nan, "non-positive corrected interaction energy")
        if not np.isfinite(dot) or not np.isfinite(pred_energy):
            return Trio(np.nan, np.nan, np.nan, "non-finite predicted interaction")
        if pred_energy <= 1e-20 * energy_ref:
            return Trio(0., 0., 0.)
        return Trio(dot / energy, dot / np.sqrt(pred_energy * energy), np.sqrt(pred_energy / energy))

    return InteractionScores(score(*np.sum(list(terms.values()), axis=0)),
                             {c: score(*v) for c, v in terms.items()}, n_entries)


def reference_scores(a, gamma, var_a, var_gamma) -> ReferenceScores:
    """Corrected interaction share and cross-context target-response cosine."""
    ea = {c: float((v * v - var_a[c]).sum()) for c, v in a.items()}
    eg = {c: float((v * v - var_gamma[c]).sum()) for c, v in gamma.items()}

    def share(num, den):
        if not np.isfinite(den) or den <= 0:
            return Value(np.nan, "non-positive corrected target energy")
        return Value(num / den)

    pairs = {}
    for x, y in combinations(a, 2):
        if not (ea[x] > 0 and ea[y] > 0):
            pairs[x, y] = Value(np.nan, f"non-positive corrected target energy for {x} or {y}")
        else:
            pairs[x, y] = Value(float((a[x] * a[y]).sum()) / np.sqrt(ea[x] * ea[y]))
    reason = next((v.reason for v in pairs.values() if v.reason), None)
    xcos = Value(np.nan, reason) if reason else Value(float(np.mean([v.value for v in pairs.values()])))
    return ReferenceScores(share(sum(eg.values()), sum(ea.values())),
                           {c: share(eg[c], ea[c]) for c in a}, xcos, pairs,
                           next(iter(a.values())).size)


def high_snr_mask(means, q, *, eta: float, cpm: float, target_sum: float,
                  panel_cols: np.ndarray) -> np.ndarray:
    """Union of real signal-fraction and strict control-CPM gates, panel reduced.

    ``target_sum`` is the one the cell_mean ``means`` were built with; it converts the
    control's log mean back to CPM.
    """
    masks = []
    for c, m in means.items():
        n = len(m) - 1
        signal = signal_fraction_mask(m, q[c], control_row=n, eta=eta)[:n]
        masks.append(signal & (1e6 / target_sum * np.expm1(m[n]) > cpm))
    return panel_reduced(np.logical_or.reduce(masks), panel_cols)


@dataclass(frozen=True)
class ContextMetric:
    name: str
    version: int
    kind: str
    direction: str
    floor: float | None
    description: str


CONTEXT_METRICS_VERSION = 1
_DESCRIPTIONS = {
    "context_slope": "Reproduced share of the real interaction.",
    "context_rho": "Cosine with the noise-corrected interaction.",
    "context_amp": "Predicted interaction amplitude relative to truth.",
    "context_slope_snr": "Interaction slope on high-SNR entries.",
    "context_rho_snr": "Interaction cosine on high-SNR entries.",
    "context_amp_snr": "Interaction amplitude on high-SNR entries.",
    "context_dda": "Direction accuracy on discordant real DE entries.",
    "context_share": "Context-specific share of target-specific signal.",
    "context_xcos": "Cross-context target-response cosine.",
}
CONTEXT_METRICS: dict[str, ContextMetric] = {
    name: ContextMetric(name, spec.version, spec.role, spec.direction or "none", spec.floor,
                        _DESCRIPTIONS[name])
    for name, spec in CONTEXT_CATALOG.items()
}


@dataclass(frozen=True)
class DdaGate:
    t: np.ndarray
    g: np.ndarray
    sign_x: np.ndarray
    sign_y: np.ndarray
    n_sig_both: int
    n_targets: int


def dda_gate(de_x, de_y, *, targets: Sequence[str], genes: Sequence[str],
             own_gene: Mapping[int, int], p_adj_threshold: float,
             min_abs_log2fc: float) -> DdaGate:
    """Join significant real DE entries, then select finite discordant directions.

    n_sig_both counts the intersection before direction and own-gene exclusions.
    """
    tables = []
    for name, df in (("x", de_x), ("y", de_y)):
        df = normalize_de_schema(df, name=name)
        df = apply_lfc_floor(df, name=name, min_abs_log2fc=min_abs_log2fc)
        tables.append(df.filter(pl.col("target").is_in(list(targets)) &
                                pl.col("feature").is_in(list(genes)) &
                                (pl.col("p_adj") < p_adj_threshold))
                      .select("target", "feature", pl.col("log2_fold_change").alias(name)))
    both = tables[0].join(tables[1], on=["target", "feature"], how="inner")
    discordant = both.filter(pl.col("x").is_finite() & pl.col("y").is_finite() &
                             (pl.col("x").sign() * pl.col("y").sign() < 0))
    target_index = {t: i for i, t in enumerate(targets)}
    gene_index = {g: i for i, g in enumerate(genes)}
    rows = [(target_index[t], gene_index[g], np.sign(x), np.sign(y))
            for t, g, x, y in discordant.iter_rows()
            if own_gene.get(target_index[t]) != gene_index[g]]
    rows.sort(key=lambda row: (row[0], row[1]))
    t = np.array([r[0] for r in rows], dtype=np.int64)
    g = np.array([r[1] for r in rows], dtype=np.int64)
    return DdaGate(t, g, np.array([r[2] for r in rows], dtype=np.float64),
                   np.array([r[3] for r in rows], dtype=np.float64), both.height, len(np.unique(t)))


@dataclass(frozen=True)
class DdaScores:
    dda: Value
    n_pairs: int
    by_pair: dict[tuple[str, str], tuple[Value, int]]


def dda_score(pred_delta, gates: Mapping[tuple[str, str], DdaGate]) -> DdaScores:
    """Pool direction accuracy by gated item count, with half credit for zero."""
    by_pair = {}
    total, count = 0., 0
    for (x, y), gate in gates.items():
        n = len(gate.t)
        if not n:
            by_pair[x, y] = (Value(np.nan, "no gated pairs"), 0)
            continue
        sx = np.sign(pred_delta[x][gate.t, gate.g])
        sy = np.sign(pred_delta[y][gate.t, gate.g])
        credit = ((sx == gate.sign_x) + .5 * (sx == 0) +
                  (sy == gate.sign_y) + .5 * (sy == 0)) / 2
        value = Value(float(credit.mean()))
        by_pair[x, y] = (value, n)
        total += float(credit.sum())
        count += n
    return DdaScores(Value(total / count) if count else Value(np.nan, "no gated pairs"), count, by_pair)
