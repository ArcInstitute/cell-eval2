"""Per-group second moments and the primitives built on them.

The sufficient statistic for the sampling-bias correction in issue #198 is one fp64 scalar
per group, ``sumsq[p] = Σᵢ ‖xᵢ‖²``, alongside the per-group cell count every pseudobulk
driver already accumulates. From those two::

    tr Σ̂_p = ( sumsq[p] − counts[p]·‖means[p]‖² ) / ( counts[p] − 1 )

Only the TRACE is ever needed, never the covariance matrix, so memory is O(P), not O(P·G).

⚠️ THAT IS THE ``lognorm`` HALF. Issue #264's ``bulk_lognorm`` comparator is a function of
the group SUM, whose sampling variance no single-pass sufficient statistic can express, so
it carries a **second** per-group scalar — ``jk``, the delete-1 jackknife of
:func:`jackknife_correction`, which costs a dense second pass. On that path ``sumsq``/
``counts`` are still accumulated but stay in **raw counts** space rather than the
comparator's, so they are NOT interchangeable with the bulk means and ``tr Σ̂`` over them is
not a correction for anything. :func:`correction_for` is the only supported way to ask for
"the correction": it dispatches on the comparator and refuses each artifact in the other's
slot rather than falling back. The artifact stays O(P) either way.

This module lives at the top level rather than under ``metrics/`` because ``prep``,
``streaming_bulk``, ``gpu.bulk`` and ``cache`` all need :class:`GroupMoments` and none of
them may import from ``metrics/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, issparse

from .gpu.ordered import ordered_add_at

#: The shipped `bulk_target_sum` (#268). ONE definition: `EvalConfig.bulk_target_sum` and every
#: low-level bulk entry point that takes the argument read it from here, so a future move
#: cannot leave some signatures on the old value -- which is exactly what #268's review found
#: after the first pass changed only `EvalConfig` (six signatures were still defaulting to the
#: retired 1e6, so a DIRECT caller silently got the old normalization while every production
#: driver got the new one).
#:
#: This module owns it because `jackknife_correction` below owns the measurement that sets it:
#: the bias sweep is the reason the value is 5e4 and not something else. `moments` imports
#: nothing from the package, so anything may import this without a cycle.
DEFAULT_BULK_TARGET_SUM: float = 50_000.0
# D39 (Alex 2026-11-27): the D38 sweep's 1e4 row (CP10K).
DEFAULT_CELL_MEAN_TARGET_SUM: float = 10_000.0


@dataclass(frozen=True)
class GroupMoments:
    """Per-group cell counts, Σ‖x‖², and (on the group-sum path) the jackknife.

    ⚠️ NOT all in one space: under ``lognorm`` ``sumsq`` is in the comparator's own space
    and IS the correction's sufficient statistic; under ``bulk_lognorm`` it stays in raw
    counts, the correction is ``jk``, and mixing the two is what ``correction_for``
    refuses in both directions.

    ``perts`` carries the labels so alignment against a pseudobulk is CHECKABLE rather than
    assumed. Moments span ALL groups, including the control, and must never be restricted to
    a chosen perturbation subset: the control's trace is needed after the control row has
    been dropped from the bulk (see the spec's §4.6 invariant).
    """

    perts: np.ndarray   # [P] labels, same order as the bulk this was produced with
    counts: np.ndarray  # [P] fp64, cells per group
    sumsq: np.ndarray   # [P] fp64, Σᵢ ‖xᵢ‖² -- in the per-cell normalization's space under
                        # `lognorm`, and in RAW COUNTS space on the `bulk_lognorm` path,
                        # where the correction is `jk` and this is carried for diagnostics
    jk: np.ndarray | None = None   # [P] fp64 delete-1 jackknife C_p, bulk_lognorm only; None elsewhere
    #: [P, G] fp64 -- the PER-GENE terms whose sum is `jk` (`jackknife_per_gene`). Carried only
    #: when a signal-fraction floor is configured, because that is the one thing that needs a
    #: correction restricted to a gene SUBSET; `None` is the pre-floor artifact and every
    #: whole-panel consumer keeps reading the scalar `jk`.
    #:
    #: ⚠️ `O(P*G)` RESIDENT -- 44 MB at the competition's 300 x 18,533, but 3 GB at the
    #: 20,000-perturbation panels this package's scale notes size against. That is why it is
    #: gated on the floor rather than always built.
    jk_gene: np.ndarray | None = None

    def __post_init__(self) -> None:
        perts = np.asarray(self.perts)
        counts = np.asarray(self.counts, dtype=np.float64)
        sumsq = np.asarray(self.sumsq, dtype=np.float64)
        if perts.ndim != 1 or counts.ndim != 1 or sumsq.ndim != 1:
            raise ValueError(
                f"GroupMoments fields must be 1-D; got perts {perts.shape}, "
                f"counts {counts.shape}, sumsq {sumsq.shape}"
            )
        if not (perts.shape[0] == counts.shape[0] == sumsq.shape[0]):
            raise ValueError(
                f"GroupMoments fields must have the same length; got perts {perts.shape[0]}, "
                f"counts {counts.shape[0]}, sumsq {sumsq.shape[0]}"
            )
        object.__setattr__(self, "perts", perts)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "sumsq", sumsq)
        if self.jk is not None:
            jk = np.asarray(self.jk, dtype=np.float64)
            if jk.ndim != 1 or jk.shape[0] != perts.shape[0]:
                raise ValueError(
                    f"GroupMoments fields must have the same length; got jk {jk.shape}, "
                    f"perts {perts.shape}"
                )
            object.__setattr__(self, "jk", jk)
        if self.jk_gene is not None:
            if self.jk is None:
                raise ValueError(
                    "GroupMoments.jk_gene without jk: the per-gene terms are the scalar "
                    "correction's decomposition, so a reader cannot audit one without the "
                    "other. Carry both or neither."
                )
            jg = np.asarray(self.jk_gene, dtype=np.float64)
            if jg.ndim != 2 or jg.shape[0] != perts.shape[0]:
                raise ValueError(
                    f"GroupMoments.jk_gene must be [P, G] with P = {perts.shape[0]}; "
                    f"got {jg.shape}"
                )
            object.__setattr__(self, "jk_gene", jg)


def _loo_bulk(P, Y_block, r, bulk_target_sum, *, xp=np):
    """``v_ig - b_g`` for a block of cells: the leave-one-out bulk's DEVIATION from the
    full-sample bulk ``b_g = log1p(TS * P_g / S_p)``, with the ONE shared edge policy.

    ``r_i == 0`` means cell i holds every count in the group; the leave-one-out remainder is
    all zero, and the existing all-zero-bulk contract (``prep.bulk_lognorm_means``) maps that
    to a zero bulk rather than a NaN. Negative ``r_i`` is impossible for counts and is a
    corrupt input, not a case to smooth over. Note the masking happens BEFORE the shift, so an
    ``r_i == 0`` row contributes ``0 - b_g``: its ``v`` really is zero, and the variance is
    taken over the actual values.

    WARNING -- returns the DEVIATION, not ``v`` itself, and that is load-bearing. Every caller
    feeds this straight into a variance, and variance is invariant under ``v -> v - b``, so the
    shift is exact. It is not cosmetic: without it the ``s2 - s1**2/n`` reduction cancels
    roughly ``log10(n**2 * v_bar**2 / var)`` digits -- MEASURED at 4.4 digits at n=10 rising to
    9.7 at n=4000, costing six significant digits there and making the answer depend on the
    block size.

    Folding it in HERE rather than at each call site is deliberate. The resident kernel
    (:func:`jackknife_correction`), the shard/cell-streaming kernel
    (``streaming_bulk._streaming_jackknife``) and the GPU kernel
    (``gpu.bulk.GroupedMeanAccumulator.jackknife``) each reduce their own ``s1``/``s2``, so a
    shift applied at only some of them is a silent per-driver divergence -- measured at
    **1.539e-06** between the unshifted streaming kernel and the resident one at n=4000, a
    divergence that still passes the 1e-8 cross-kernel assertion those tests use.

    ``xp`` is the array module: pass ``self._xp`` (from ``gpu.xp_for(device)``) on the GPU path
    so ``V`` stays on device. Defaults to numpy for every host caller.
    """
    if bool(xp.any(r < 0)):
        raise ValueError("negative leave-one-out remainder; input is not counts")
    safe = xp.where(r > 0, r, 1.0)[:, None]
    V = xp.log1p(bulk_target_sum * (P[None, :] - Y_block) / safe)
    # S == 0 means the whole group is empty: P is all zeros, so b is 0 and the masked V is 0.
    # The xp.where avoids a 0/0 -> NaN that would poison an all-zero group. The resident kernel
    # skips those with an explicit `tot <= 0` continue; the two streaming kernels do not, so
    # the guard has to live here.
    S = P.sum()
    b = xp.log1p(bulk_target_sum * P / xp.where(S > 0, S, 1.0))
    return xp.where((r > 0)[:, None], V, 0.0) - b[None, :]


def jackknife_correction(X, group_codes, n_groups: int,
                         bulk_target_sum: float, *, chunk: int = 512,
                         gene_mask: np.ndarray | None = None) -> np.ndarray:
    """Delete-1 jackknife ``C_p`` for the ``bulk_lognorm`` comparator (issue #264 §3.6).

    ``gene_mask`` is an optional ``[n_groups, G]`` boolean: where given, group ``p``'s sum runs
    over ``gene_mask[p]`` only, which is the restricted correction the signal-fraction floor
    needs (:func:`signal_fraction_mask`). The per-gene decomposition is exact -- ``C_p`` is
    ``sum_g q_pg`` and was verified additive to 2e-16 -- so restricting the sum is
    the same operation as scoring fewer genes, not an approximation. The clamp at zero moves
    with it: a *restricted* correction is still a variance, so it is the RESTRICTED sum that is
    clamped, never the whole-panel one.

        r_i  = S_p - lib_i          S_p = Σ_g P_p,g,  lib_i = Σ_g y_ig
        v_ig = log1p( TS * (P_p,g - y_ig) / r_i )
        C_p  = (n-1)/n * Σ_g Σ_i ( v_ig - v̄_g )²

    SUMMED OVER GENES, interchangeable with ``trace_over_n_for``'s return.

    ``O(n·G)`` DENSE, not ``O(nnz)``: dropping cell ``i`` moves ``S_p``, so a gene where that
    cell has no counts still changes. Cells are visited in ``chunk``-row blocks, so the working
    set scales as ``chunk × G`` -- but the CONSTANT is not 1. :func:`_loo_bulk` holds several
    ``chunk × G`` fp64 temporaries live at once (the dense block, the numerator, the ``log1p``,
    the masked ``where``, the shift), and MEASURED at 500 cells × 18,533 genes, ~20k UMI/cell,
    the peak Python allocation is **349 MiB at the default ``chunk=512``** against a naive
    ``chunk × G × 8B`` of 72 MiB -- **4.8×**. Budget from the measured figure, not the bound.

    That peak is the knob to turn if memory is tight, and it is free to turn: the shifted
    reduction is chunk-invariant to ~1 ULP (see below), so the block size is a cost knob and
    not an answer knob. Measured on that same group -- 349 MiB / 375 ms at ``chunk=512``, 157 MiB / 161 ms
    at 128, **89 MiB / 116 ms at 32**. Smaller blocks are both smaller and faster here because
    one temporary at ``chunk=32`` is 4.7 MB and stays in cache while ``chunk=512``'s is 76 MB
    and does not. The default is left at 512 pending a measurement on a second box.

    Two different benchmarks, so do not read them as one run: spec §4.1 measured **~222 ms per
    group / ~67 s per 300-construct archive** on the real panel, and the memory figures above
    come from a synthetic panel of the same shape on a different host (which timed the same
    default block at 375 ms). Either way the correction roughly doubles an expression-only
    scoring run and is negligible next to DE.

    ``n < 2`` returns 0.0, mirroring ``trace_over_n_for``'s policy of subtracting nothing
    rather than returning NaN. The reduction is ``s2 - s1²/n`` over :func:`_loo_bulk`'s
    return, which is ALREADY the deviation from the full-sample bulk -- see its docstring for
    why that shift is exact and why it lives there rather than at each kernel. Shifted, this
    lands at machine epsilon and is chunk-invariant to **~1 ULP** -- MEASURED bit-identical
    across ``chunk`` 7…1024 at (n=500, G=113) and (n=300, G=997), and 2.6e-16 relative at
    (n=400, G=251), which is three orders inside the ``rtol=1e-13`` that
    ``test_the_chunk_size_does_not_change_the_answer`` asserts. Block summation reassociates,
    so exact equality is a common outcome and not a guarantee; the UNSHIFTED form was 5.551e-11
    off at n=40 and 1.539e-06 at n=4000, which is what that test exists to catch. The result is
    still clamped at zero because a correction is a variance and a negative one would be
    subtracted as a bonus.

    ⚠️ **``C`` IS BIASED UPWARD, and how much depends on ``bulk_target_sum`` (issue #268).**
    The delete-1 jackknife carries the usual Efron-Stein upward bias, and ``TS`` sets where
    ``log1p``'s linear→log knee sits relative to expression: the larger ``TS`` is against the
    panel's own depth, the more near-empty genes are treated as log-fold-changes, and those are
    exactly where the bias lives. MEASURED on a 6-line, 400-cell/construct, ~20k-UMI,
    18,533-gene panel by the split-half identity ``E‖b_A − b_B‖² = C_A + C_B`` (uncapped -- the
    #247 ``min`` hides two thirds of it, reading +0.75% where the uncapped form reads +2.06%):

        TS      2e3    5e3    1e4    2e4    5e4    1e5    3e5    1e6
        bias   0.19%  0.23%  0.24%  0.26%  0.32%  0.42%  0.81%  2.06%

    Those readouts include a +0.25% inflation from the halves being complementary subsets of
    one group, so subtract it for the estimator's own bias.

    **The shipped default is ``TS = 5e4`` (#268, 2026-08-11).** It reads 0.32% here, i.e.
    ~0.07% once the +0.25% artifact is removed, which meets spec §2's "``C`` right to ~0.1%".
    ``TS = 1e6`` was the shipped value until then and is **the one value on this sweep where
    the metric breaks**: 2.06% (~1.81% net), the split-half ceiling negative on 6 of 6 lines,
    and the "predict the control" anchor at 1.073 where it must read 1.0 -- against a
    ``scales.py`` base that ships as a hard 1.0. Only ~25% of the denominator survives its own
    correction there, which amplifies every error ~4x. 1e6 did not win on the axis spec §3.2
    chose it for either: effective gene count peaks at 3e5 and is lower at 1e6 (8,485) than at
    1e5 (8,856).

    ``X`` may be sparse OR a dense ndarray, like every other ``prep`` grouped helper: a dense
    ``adata.X`` is legal input and reaches here through ``_side_bulks``. Duplicate coordinates
    need NO ``sum_duplicates()`` -- both reductions used here (``.sum``, ``.toarray``) collapse
    them, unlike ``_grouped_sumsq``, which squares them separately and therefore must.
    """
    X = X.tocsr() if issparse(X) else csr_matrix(X)
    codes = np.asarray(group_codes, dtype=np.intp)
    if codes.size != X.shape[0]:
        raise ValueError(
            f"group_codes has {codes.size} entries for {X.shape[0]} rows")
    if gene_mask is not None:
        gene_mask = np.asarray(gene_mask)
        if gene_mask.dtype != bool or gene_mask.shape != (n_groups, X.shape[1]):
            raise ValueError(
                f"gene_mask must be a boolean array of shape ({n_groups}, {X.shape[1]}); got "
                f"dtype {gene_mask.dtype} shape {gene_mask.shape}. A non-boolean mask is read "
                "as positional indices, which would silently sum the wrong genes."
            )
    out = np.zeros(n_groups, dtype=np.float64)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_groups + 1))
    for p in range(n_groups):
        rows = order[bounds[p]:bounds[p + 1]]
        n = rows.size
        if n < 2:
            continue
        Xp = X[rows]
        Xd = Xp.__class__((Xp.data.astype(np.float64), Xp.indices, Xp.indptr), shape=Xp.shape)
        P = np.asarray(Xd.sum(axis=0), dtype=np.float64).ravel()
        lib = np.asarray(Xd.sum(axis=1), dtype=np.float64).ravel()
        tot = float(P.sum())
        if tot <= 0.0:
            continue
        G = Xd.shape[1]
        s1 = np.zeros(G, dtype=np.float64)
        s2 = np.zeros(G, dtype=np.float64)
        for s in range(0, n, chunk):
            V = _loo_bulk(P, Xd[s:s + chunk].toarray(), tot - lib[s:s + chunk],
                          bulk_target_sum)
            s1 += V.sum(axis=0)
            s2 += np.einsum("ij,ij->j", V, V)   # no V*V temporary
        q = s2 - s1 ** 2 / n
        if gene_mask is not None:
            # Boolean, checked: `q[integer_array]` is positional FANCY INDEXING, so a 0/1
            # integer matrix would silently read gene 0 and gene 1 repeatedly instead of
            # masking (codex review).
            q = q[gene_mask[p]]
        out[p] = max(((n - 1) / n) * float(q.sum()), 0.0)
    return out


def jackknife_per_gene(X, group_codes, n_groups: int, bulk_target_sum: float, *,
                       chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """``([n_groups, G], [n_groups])``: the per-gene terms ``q_pg = ((n-1)/n) * (s2 - s1^2/n)_g``
    AND the scalar ``C_p`` that :func:`jackknife_correction` returns.

    ⚠️ The scalar is returned rather than left to the caller to sum, and it is computed with the
    SAME expression as the scalar kernel -- ``max(((n-1)/n) * (s2 - s1^2/n).sum(), 0.0)``, the
    factor applied once to the summed deviations. ``sum(((n-1)/n) * q_g)`` is not bit-identical
    to it (floating multiplication does not distribute exactly over summation), so summing the
    per-gene terms would move the whole-panel ``expr_mse_unbiased`` diagnostic on a floored run
    and break the claim that turning the floor on changes nothing else (codex review).

    This exists for ONE caller -- building the signal-fraction gene set at reference-prep time
    (:func:`signal_fraction_mask`) -- and it is deliberately not the primitive the scalar kernel
    is built on, because it is ``O(P*G)`` RESIDENT where that one is ``O(G)``: 300 x 18,533 fp64
    is 44 MB, which is fine for a competition panel and is 3 GB at the 20,000-perturbation
    panels ``_drop_on_target`` sizes its own notes against. Compute it, derive the mask, drop it.

    NOT clamped per gene. ``q_pg`` is an unbiased-ish per-coordinate variance term and individual
    coordinates may come out slightly negative at machine precision; clamping here would bias
    every restricted sum upward. The clamp belongs on the sum, which is where
    :func:`jackknife_correction` puts it.
    """
    X = X.tocsr() if issparse(X) else csr_matrix(X)
    codes = np.asarray(group_codes, dtype=np.intp)
    if codes.size != X.shape[0]:
        raise ValueError(f"group_codes has {codes.size} entries for {X.shape[0]} rows")
    out = np.zeros((n_groups, X.shape[1]), dtype=np.float64)
    scalar = np.zeros(n_groups, dtype=np.float64)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_groups + 1))
    for p in range(n_groups):
        rows = order[bounds[p]:bounds[p + 1]]
        n = rows.size
        if n < 2:
            continue
        Xp = X[rows]
        Xd = Xp.__class__((Xp.data.astype(np.float64), Xp.indices, Xp.indptr), shape=Xp.shape)
        P = np.asarray(Xd.sum(axis=0), dtype=np.float64).ravel()
        lib = np.asarray(Xd.sum(axis=1), dtype=np.float64).ravel()
        tot = float(P.sum())
        if tot <= 0.0:
            continue
        G = Xd.shape[1]
        s1 = np.zeros(G, dtype=np.float64)
        s2 = np.zeros(G, dtype=np.float64)
        for s in range(0, n, chunk):
            V = _loo_bulk(P, Xd[s:s + chunk].toarray(), tot - lib[s:s + chunk], bulk_target_sum)
            s1 += V.sum(axis=0)
            s2 += np.einsum("ij,ij->j", V, V)
        dev = s2 - s1 ** 2 / n
        out[p] = ((n - 1) / n) * dev
        # BIT-IDENTICAL to `jackknife_correction`'s line, deliberately -- same expression, same
        # order, same clamp. Do not rewrite either without rewriting both.
        scalar[p] = max(((n - 1) / n) * float(dev.sum()), 0.0)
    return out, scalar


# Cell-mean pseudobulk (§4.1): log1p(TS * mean_c(y_c / L_c)).
# Every zero entry of a gene shares log1p(a*S_g) in the leave-one-out bulk,
# so only stored values need deviations: O(nnz), with O(G) resident group reductions.
# sumsq is a fraction-space diagnostic; no correction reads it.
PSEUDOBULK_COMPARATORS: tuple[str, ...] = ("bulk_lognorm", "cell_mean_lognorm")


def cell_fractions(X, *, input_type="counts") -> csr_matrix:
    """Canonical fp64 fractions on our own copy; zero-library cells remain zero."""
    if input_type not in ("counts", "lognorm"):
        raise ValueError(f"unknown input_type: {input_type!r}")
    F = csr_matrix(X, dtype=np.float64, copy=True)
    F.sum_duplicates()
    if input_type == "lognorm":
        np.expm1(F.data, out=F.data)
    libs = np.asarray(F.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(F.shape[0]), np.diff(F.indptr))
    np.divide(F.data, libs[rows], out=F.data, where=libs[rows] > 0)
    return F


def _fraction_groups(X, group_codes, n_groups):
    # Dense input stays dense: each sliced group is converted by `cell_fractions`, never the whole
    # matrix (a fully nonzero 50,000 x 20,000 float32 panel would need ~8 GB of CSR copy; Copilot, #439).
    X = X.tocsr() if issparse(X) else X
    codes = np.asarray(group_codes, dtype=np.intp)
    if codes.shape != (X.shape[0],) or np.any((codes < -1) | (codes >= n_groups)):
        raise ValueError("group_codes must name one group in [-1, n_groups) per row")
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_groups + 1))
    for p in range(n_groups):
        yield p, X[order[bounds[p]:bounds[p + 1]]]


def group_fraction_sums(X, group_codes, n_groups, *, input_type="counts"):
    sums = np.zeros((n_groups, X.shape[1]), dtype=np.float64)
    counts = np.zeros(n_groups, dtype=np.float64)
    sumsq = np.zeros(n_groups, dtype=np.float64)
    for p, block in _fraction_groups(X, group_codes, n_groups):
        F = cell_fractions(block, input_type=input_type)
        sums[p] = np.bincount(F.indices, weights=F.data, minlength=X.shape[1])
        counts[p] = F.shape[0]
        sumsq[p] = np.dot(F.data, F.data)
    return sums, counts, sumsq


def cell_mean_means(frac_sums, counts, target_sum, *, xp=np):
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("target_sum must be positive and finite")
    n = xp.asarray(counts)
    return xp.where((n > 0)[:, None],
                    xp.log1p(target_sum * frac_sums / xp.where(n > 0, n, 1)[:, None]), 0.0)


def _cell_mean_loo_dev(S, f, a, *, xp=np):
    """Deviation from the common zero-entry LOO value; one shared edge policy."""
    return xp.log1p(a * xp.maximum(S - f, 0)) - xp.log1p(a * S)


def cell_mean_jackknife(X, group_codes, n_groups, frac_sums, counts, target_sum, *,
                        input_type="counts", per_gene=False):
    scalar = np.zeros(n_groups, dtype=np.float64)
    q = np.zeros_like(frac_sums, dtype=np.float64) if per_gene else None
    for p, block in _fraction_groups(X, group_codes, n_groups):
        n = counts[p]
        if n < 2:
            continue
        F = cell_fractions(block, input_type=input_type)
        d = _cell_mean_loo_dev(frac_sums[p, F.indices], F.data, target_sum / (n - 1))
        s1 = np.bincount(F.indices, weights=d, minlength=X.shape[1])
        s2 = np.bincount(F.indices, weights=d * d, minlength=X.shape[1])
        dev = s2 - s1 ** 2 / n
        scalar[p] = max(((n - 1) / n) * float(dev.sum()), 0.0)
        if per_gene:
            q[p] = ((n - 1) / n) * dev
    return (scalar, q) if per_gene else scalar


def cell_mean_jackknife_update(s1, s2, F_block, codes, frac_sums, counts, target_sum, *, xp=np):
    codes = xp.asarray(codes)
    rows = xp.repeat(xp.arange(F_block.shape[0]), xp.diff(F_block.indptr))
    groups = codes[rows]
    n = counts[groups]
    valid = n >= 2
    cols = F_block.indices[valid]
    groups = groups[valid]
    d = _cell_mean_loo_dev(frac_sums[groups, cols], F_block.data[valid],
                           target_sum / (n[valid] - 1), xp=xp)
    # np.add.at's order on either backend (D41 a): cupy's atomic add.at let s1/s2 vary from run
    # to run and with the block split.
    ordered_add_at((groups, cols), (s1, d), (s2, d * d))
    return F_block.shape[0]


def cell_mean_jackknife_finalize(s1, s2, counts, *, per_gene=False, xp=np):
    n = xp.asarray(counts)
    safe = xp.where(n >= 2, n, 1)
    dev = s2 - s1 ** 2 / safe[:, None]
    factor = xp.where(n >= 2, (n - 1) / safe, 0)
    scalar = xp.maximum(factor * dev.sum(axis=1), 0.0)
    return (scalar, factor[:, None] * dev) if per_gene else scalar


def cell_mean_moments(X, group_codes, n_groups, *, target_sum, input_type="counts"):
    sums, counts, _ = group_fraction_sums(X, group_codes, n_groups, input_type=input_type)
    means = cell_mean_means(sums, counts, target_sum)
    _, q = cell_mean_jackknife(X, group_codes, n_groups, sums, counts, target_sum,
                               input_type=input_type, per_gene=True)
    return means, q


def signal_fraction_mask(means: np.ndarray, jk_gene: np.ndarray, control_row: int,
                         eta: float) -> np.ndarray:
    """``[P, G]`` bool: the genes whose real change clears the signal-fraction floor ``eta``.

        EF_pg = (mu_p,g - mu_ctrl,g)^2                  apparent squared change, scored space
        s_pg  = (EF_pg - q_pg - q_ctrl,g) / EF_pg        the share of it that is not noise
        keep  <=>  s_pg >= eta   <=>   (1 - eta) * EF_pg >= q_pg + q_ctrl,g

    The right-hand form is what is evaluated: it needs no division, so ``EF_pg == 0`` cannot
    produce ``0/0``. What actually decides that gene is the separate ``ef > 0`` guard below,
    which drops it UNCONDITIONALLY -- including the zero-noise case the inequality alone would
    have kept. A gene has to have moved to be scored; see the guard's own comment for why.

    ⚠️ REAL SIDE ONLY, and that is the whole point. ``means`` and ``jk_gene`` are the
    reference's, so the scored gene set is a property of the panel that no submission can move
    -- the same shape as #351's reference-only DE gene gate. A submission-dependent gene set
    would hand back exactly the freedom the floor exists to remove.

    Why a FLOOR and not a top-k: on a set S the layout exploit is worth
    ``sum(C) / sum(EF - C - cc)``, so if every retained gene clears ``eta`` the exploit is
    bounded by ``(1 - eta) / eta`` -- a design guarantee rather than a tuned constant. MEASURED
    on official val A: eta=0 gives 0.2845 of the member's span (bound n/a) keeping 88.4% of the
    panel's effect mass, eta=0.95 gives 0.0153 against a bound of 0.053 keeping 18.1%, against
    0.9121 unrestricted. Ranking by the same quantity instead of thresholding it is DEGENERATE
    (it selects genes where change and noise are both ~0: top-500 by ``EF/q`` keeps 0.1% of the
    effect mass and collapses the per-gene denominator 400x), which is why this is a threshold.

    The control's own term ``q_ctrl,g`` is included because it is in the denominator this floor
    is protecting (``expr_distance_unbiased`` subtracts ``C_p`` AND ``C_ctrl``), so leaving it
    out would let a gene qualify on a signal the scored quantity does not credit it for.
    """
    means = np.asarray(means, dtype=np.float64)
    jk_gene = np.asarray(jk_gene, dtype=np.float64)
    # The contract is `[P, G]`, and it has to be CHECKED rather than documented: matching 3-D
    # inputs used to sail through the shape test and return a 3-D mask, and matching 1-D inputs
    # failed later inside the indexing with a message about neither argument.
    if means.ndim != 2:
        raise ValueError(
            f"signal_fraction_mask: means/jk_gene must be 2-D [P, G]; got {means.ndim}-D "
            f"{means.shape}. One row per group -- the control's row included -- and one column "
            "per gene."
        )
    if means.shape != jk_gene.shape:
        raise ValueError(
            f"signal_fraction_mask: means {means.shape} and jk_gene {jk_gene.shape} must be "
            "the same [P, G]; they are the same panel's group means and per-gene jackknife."
        )
    # An integral row, not merely one that compares in range: a float index passed the range
    # test and then failed inside the indexing, which read as a shape bug rather than a bad arg.
    # ⚠️ `bool` SUBCLASSES `int`, so `isinstance(True, int)` is True and the obvious check lets
    # a boolean through -- whereupon `means[True]` is BOOLEAN INDEXING, which adds an axis instead
    # of selecting row 1. Reject it explicitly, before the integer test.
    if isinstance(control_row, (bool, np.bool_)):
        raise TypeError(
            f"signal_fraction_mask: control_row must be an integer row index, got the boolean "
            f"{control_row!r}. numpy would read that as a MASK, not as row "
            f"{int(control_row)}."
        )
    if not isinstance(control_row, (int, np.integer)):
        raise TypeError(
            f"signal_fraction_mask: control_row must be an integer row index, got "
            f"{type(control_row).__name__} ({control_row!r})."
        )
    if not (0 <= control_row < means.shape[0]):
        raise ValueError(
            f"signal_fraction_mask: control_row {control_row} is outside the {means.shape[0]} "
            "group(s) supplied. The control's own row is needed for both the change and its "
            "noise term."
        )
    # `eta` is a SHARE, so it lives in [0, 1). "Floor off" is `None` at the config, which means
    # this function is not called at all -- deliberately, rather than being spelled here as an
    # infinite sentinel: `(1 - (-inf)) * 0.0` is NaN, so an "off" sentinel would silently drop
    # every gene whose change is exactly zero instead of keeping the whole panel.
    eta = float(eta)
    if not np.isfinite(eta) or not (0.0 <= eta < 1.0):
        raise ValueError(
            f"signal_fraction_mask: eta = {eta} is not a share in [0, 1). At 1.0 a gene would "
            "have to carry a nonzero effect with EXACTLY zero sampling noise on both sides -- "
            "admissible on paper, and measured 0 of 5,559,600 live pairs on val A -- so the "
            "endpoint is excluded as policy rather than as an impossibility. The way to switch "
            "the floor off is to not apply one."
        )
    ef = (means - means[control_row][None, :]) ** 2
    noise = jk_gene + jk_gene[control_row][None, :]
    # `ef > 0` is not implied by the inequality: a gene that is identically zero across the
    # whole panel has `ef == noise == 0` and would pass `0 >= 0`. It carries no signal to
    # protect and only inflates `|S_p|`, which is the per-row divisor BOTH legs of the derived
    # metric divide by -- and `|S_p|` varies per row, so the inflation does not cancel in the
    # ratio of sums. A gene has to have moved to be scored.
    return (ef > 0.0) & ((1.0 - eta) * ef >= noise)


def trace_sigma(counts: np.ndarray, sumsq: np.ndarray, means: np.ndarray) -> np.ndarray:
    """``tr Σ̂_p`` per group, for arrays already aligned row-for-row.

    NaN where ``counts < 2`` (the sample covariance is undefined) rather than an inf or a
    divide-by-zero warning; real panels do contain single-cell perturbations.

    MIXED PRECISION, measured and accepted. ``sumsq`` is always fp64, but ``means`` may be
    fp32: ``gpu.bulk.GroupedMeanAccumulator.finalize`` casts to fp32, so the accumulator
    paths (``inmem_pseudobulk`` on either device, and the GPU streaming path) feed an
    fp32-rounded mean into ``sumsq - n‖μ‖²``, which is a near-cancellation. The ``prep`` and
    CPU-streaming paths feed fp64 means and are unaffected.

    Measured in ``log1p(CPM)`` on Poisson panels (6 groups, G=2000). The adverse axis is
    SMALL ``n`` -- the deviation scales roughly as ``1/(n-1)`` -- not how close pred and real
    are, which is worst-conditioned for the distance rather than for the trace::

        n            2         50        300
        |Δtr|/(nG)   3.3e-07   1.2e-09   1.1e-10     <- what reaches the metric, per side
        tr/(nG)      2.37      0.094     0.016       <- the correction term being subtracted

    So the fp32 mean perturbs the subtracted correction by at most ~1.5e-07 of its own size,
    and contributes at most ~3e-07 in absolute metric units at n=2 (far less at realistic n),
    against per-perturbation values that run 1e-03..1e-02 on those panels. It cannot move a
    conclusion drawn from this diagnostic.
    ``tests/test_moments.py::test_fp32_means_perturb_the_trace_only_negligibly`` pins both
    bounds as a regression tripwire. Exactness would need :class:`GroupMoments` to carry its
    own fp64 ``‖μ‖²`` rather than recomputing it from the bulk -- a dataclass AND
    cache-artifact change, worth folding into #202 if that family ever needs it.
    """
    counts = np.asarray(counts, dtype=np.float64)
    sumsq = np.asarray(sumsq, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] != counts.shape[0]:
        raise ValueError(
            f"means must be [P, G] aligned to counts [P]; got means {means.shape}, "
            f"counts {counts.shape}"
        )
    out = np.full(counts.shape, np.nan, dtype=np.float64)
    ok = counts >= 2
    if ok.any():
        sq_norm = np.einsum("ij,ij->i", means[ok], means[ok])
        out[ok] = (sumsq[ok] - counts[ok] * sq_norm) / (counts[ok] - 1.0)
    return out


def _require_cell_counts(counts: np.ndarray, perts) -> None:
    """Raise unless every aligned count is a finite, positive whole number of cells (#227).

    ``n == 1`` PASSES -- that is the #219 case, and :func:`trace_over_n_for` answers it with a
    zero correction. What this rejects is everything the ``counts < 2`` branch used to absorb
    alongside it: ``0`` (no cells, hence no sample mean either), negative, fractional and
    non-finite. Those are not states a cell count can be in, so they mean the moments disagree
    with the pseudobulk they were produced with, and the old behaviour turned that disagreement
    into a plausible finite number.

    Checked on the ALIGNED counts, so the error names the perturbation the caller asked for
    rather than a row of a moments artifact it never sees. The sample is capped at 5: a
    CCL-scale panel would otherwise build a full-length list to slice off the front.

    BLAST RADIUS, checked rather than assumed. Every producer in the tree emits whole counts >= 1:
    ``prep`` uses ``np.diff(bounds)`` over observed labels, ``streaming_bulk`` an int64
    ``np.add.at`` bincount, ``gpu.bulk`` an ``xp.bincount``. The full suite surfaced exactly ONE
    caller that did not -- ``tests/test_expr_mse_unbiased_ratio.py``'s pre-#247 characterization
    fixture, which built ``pred_counts`` as ``real_counts * uniform(0.05, 3.0)`` with a literal
    ``0.0``. Both were incidental to what that test characterizes and the fixture was corrected;
    it is recorded here because "no producer emits these" is the claim this validation rests on,
    and it was worth one counterexample to find out.

    Reached only under the ``lognorm`` comparator: ``correction_for`` returns ``moments.jk``
    under ``bulk_lognorm`` and never calls :func:`trace_over_n_for`, so the competition path does
    not pass through here at all.
    """
    # Comparing and rounding the NON-finite entries here is safe, and masking them out first was
    # proposed and REFUTED (Gemini review of PR #302, which expected a `FloatingPointError` under
    # `np.errstate(all="raise")`). Measured on numpy 2.4.6: `isfinite`, `>= 1.0`, `rint` and
    # `== rint` all run clean on NaN/+-inf under that errstate, because numpy's comparisons use
    # non-signaling predicates and `rint` of NaN/inf is exact. Pinned in test_moments.py.
    bad = ~(np.isfinite(counts) & (counts >= 1.0) & (counts == np.rint(counts)))
    if not bad.any():
        return
    labels = np.asarray(perts)
    idx = np.flatnonzero(bad)
    # Both `str(...)` and `float(...)` are load-bearing, though each reads redundant (Gemini review
    # of PR #302 proposed dropping the `str`). These are NumPy scalars, and under NumPy 2 a scalar
    # reprs as its constructor call: `repr(np.str_("P0"))` is `np.str_('P0')` and
    # `repr(np.float64(0.0))` is `np.float64(0.0)`. Without both casts the sample reads
    # `np.str_('P0'): np.float64(0.0)` instead of `'P0': 0.0`. The count side was leaking exactly
    # that until this round. Pinned in test_moments.py by asserting the delimiter CONTEXT
    # (`">= 1: 'P0':"`), which no scalar repr can satisfy -- a bare `"'P0'" in msg` cannot, being
    # a substring of `np.str_('P0')` too.
    sample = ", ".join(f"{str(labels[i])!r}: {float(counts[i])!r}" for i in idx[:5])
    raise ValueError(
        f"{idx.size} of {counts.size} perturbations carry a cell count that is not a finite "
        f"whole number >= 1: {sample}"
        f"{', ...' if idx.size > 5 else ''}. A count of 0 means the group has no cells and so "
        "no sample mean either; negative, fractional and non-finite counts cannot occur at "
        "all. Either way these moments disagree with the pseudobulk they were produced with -- "
        "a corrupt cache, a malformed stream, or a hand-built GroupMoments. Returning a zero "
        "correction here would turn that disagreement into a plausible finite number (issue "
        "#227). n == 1 is legal and subtracts nothing (issue #219)."
    )


def trace_over_n_for(moments: GroupMoments, perts, means: np.ndarray) -> np.ndarray:
    """``tr Σ̂_p / n_p`` for each label in ``perts``, looked up in ``moments`` by label.

    ``moments`` may span MORE groups than ``perts`` -- it always carries the control and is
    never restricted -- but every label in ``perts`` must be present in it. A missing label
    means some driver restricted the moments, which is the invariant this raises on.

    **``counts < 2`` yields 0.0, not NaN (issue #219).** ``trace_sigma`` is right to call the
    covariance UNDEFINED there; this function returns the CORRECTION TO SUBTRACT, and when
    there is no estimate available it deliberately subtracts ZERO. That is a fallback, not the
    estimator's answer: the true expected term at n=1 is ``tr Σ``, so subtracting nothing
    leaves this SUMMED primitive upward-biased by ``tr Σ`` and the metric, which carries the
    ``1/G``, upward-biased by ``tr Σ / G``. The distinction is the whole fix, which is why the
    policy lives here and the primitive stays honest.

    **Everything OTHER than ``n >= 1`` now RAISES (issue #227).** ``counts == 0`` is not the
    #219 case and never was: a group with no cells has no sample mean either, so its bulk row
    is meaningless and a zero correction would be a fallback for a state that cannot occur
    rather than a modelled quantity. Negative, fractional and non-finite counts are not states
    that can occur at all -- each one means the moments disagree with the pseudobulk they were
    produced with. Until #227 all four took the ``counts < 2`` branch alongside ``n == 1`` and
    became a plausible finite number, silently; they are now rejected in the same spirit as the
    missing-label check a few lines above, which already treats a moments/pseudobulk mismatch as
    an invariant violation rather than something to paper over.

    None of them arises from ``prep.pseudobulk_with_moments`` (groups come from observed labels,
    so ``counts = np.diff(bounds) >= 1``); they arrive from a corrupt cache, a malformed stream,
    or a directly constructed :class:`GroupMoments`. ``trace_sigma``'s NaN-at-``n < 2`` contract
    is UNCHANGED -- it is right to call the covariance undefined, and the validation lives here
    for the same reason the ``n < 2`` policy does: the primitive stays honest and the consumer
    decides what it is allowed to accept.

    ⚠️ EVERY NUMBER IN THE REST OF THIS DOCSTRING IS PRE-#247, in squared-expression
    units and measured before the cap. That metric is restored as ``expr_mse_unbiased``.
    The behaviour these numbers justify -- subtract zero rather than NaN at ``n < 2`` -- is
    unchanged and still right, and the magnitudes once more describe that restored metric.

    Returning NaN made the perturbation vanish: ``expr_mse_unbiased`` carries
    ``worst_value=None``, so ``run.py``'s no-drop fill skips it and ``aggregate_metrics``
    drops NaN before the mean. Since ``n_pred`` is chosen by the SUBMITTER -- predicted group
    sizes need not match the reference, only the perturbation set does -- a submission could
    emit a single cell for exactly the perturbations it predicted worst and have them leave
    its own aggregate. Measured on the old behaviour: thinning one badly-predicted group to
    one cell moved the aggregate 0.49733 -> 0.00012, a ~4000x improvement for DEGRADING the
    submission, while ``expr_mse`` correctly worsened 0.50060 -> 0.75930.

    Subtracting zero instead makes that a PENALTY IN EXPECTATION rather than a reward, and a
    self-calibrating one: with a single cell the estimator keeps the full sampling inflation
    ``E‖x̄ − μ‖² = tr Σ / n = tr Σ`` instead of removing it. Measured at ``SD = 0.7``,
    ``G = 2000``: the honest n=300 mean METRIC VALUE is 0.9978 and the thinned n=1 value is
    1.4863 -- a +0.488 expected penalty against a predicted ``SD² = 0.490``. (Values, not
    scores; ``clamp_high=1.0`` makes a score of 1.4863 impossible.) No invented constant, and
    no policy call about whether thin groups are legitimate: they are, they just cannot claim a
    correction they did not earn. A lucky single draw can still land near the reference -- the
    penalty holds on average, not per realization.

    SCOPE -- this closes the ``n < 2`` door, not the metric. The estimator stays UNBIASED for
    every ``n >= 2`` (its mean is flat at 0.996-0.998 from n=2 to n=300), so nothing
    bias-based replaces the dropped-perturbation route at that door. It does NOT make
    ``expr_mse_unbiased`` robust in general: ``tr Σ̂_pred/n_pred`` is still computed from the
    cells the submission emits, so reporting the same predicted mean through a more dispersed
    set of cells lowers the metric for free. That channel is separate from this one, and it is
    BOUNDED under input validation -- ``validate_input_type`` requires non-negative values (and
    ``EvalConfig.validate_input=False`` skips it, in which case the bound does not hold).
    NON-NEGATIVITY ALONE caps the per-gene correction at m² for every n >= 2 at a fixed
    per-gene mean m; at n < 2 it is the zero fallback above, not m². Putting all mass on one
    cell attains that ceiling, though that construction must still clear the rest of
    validation (``check_scale_limit`` may reject it); the ceiling holds either way. This
    function
    returns the SUMMED quantity, so the bound here is ``G*mean(m²)``; dividing by G puts it at
    ``mean(m²)``, which is the restored metric's scale. ``metrics.delta.mse_unbiased`` applies
    that 1/G at the call site once more. Measured at a fixed predicted mean (G=2000,
    gamma panel, mean(m²)=0.4593): the correction goes 0.0015 -> 0.4593 and u only 24.9985 ->
    24.5407, where an unvalidated 2 cells at ±100 would give -9975. Generally
    ``u >= expr_mse - mean(m²) - C_real`` -- a LOWER BOUND, not an equality, since attaining it
    also needs the extremizer to clear ``check_scale_limit``. A large error is safe only
    RELATIVE to ``mean(m²)``. See ``docs/metrics.md`` §2.3.

    ⚠️ **That paragraph describes the world before issue #247, and this primitive is still that
    world.** The dispersion channel is now bounded at the CALL SITE, not here:
    ``metrics.delta.mse_unbiased_capped`` caps the prediction's term at
    ``PRED_TRACE_CAP_K * tr Σ̂_real/n_real`` (k=1), so the reachable subtraction is
    ``2 * C_real`` rather than ``mean(m²)``. The policy lives there for the same reason the
    ``n < 2`` policy lives in *this* function rather than in ``trace_sigma``: the primitive
    returns the honest quantity and the metric decides what it is allowed to claim. Anything
    calling ``trace_over_n_for`` directly gets the UNCAPPED term and inherits the old bound.
    Unbiasedness still assumes an honest iid emission; cell_eval2 does not verify it, and no
    longer relies on it for this channel.

    A weak lottery also remains at small n, since the VARIANCE grows as n shrinks --
    best-of-400 draws improves 0.9929 at n=300 to 0.9216 at n=2, ~7% -- and it costs 400
    resamples against a reference the submitter cannot see. A minimum-n gate on the REAL side
    (the ``de_lfc_nmae`` pattern) would NOT close it: it keeps omission submission-independent
    but leaves ``n_pred``, which drives the lottery, unconstrained.
    """
    index = {str(p): i for i, p in enumerate(np.asarray(moments.perts))}
    rows = np.empty(len(perts), dtype=np.intp)
    for k, p in enumerate(perts):
        try:
            rows[k] = index[str(p)]
        except KeyError:
            raise ValueError(
                f"perturbation {str(p)!r} is present in the pseudobulk but absent from its "
                "moments; moments must span all groups and must never be restricted"
            ) from None
    counts = np.asarray(moments.counts, dtype=np.float64)[rows]
    sumsq = np.asarray(moments.sumsq, dtype=np.float64)[rows]
    _require_cell_counts(counts, perts)
    tr = trace_sigma(counts, sumsq, means)
    # Divide only where the trace is defined; elsewhere subtract NOTHING (#219, above).
    # The fill is 0.0 rather than NaN: thinness alone no longer makes a group vanish -- it
    # forfeits the correction and is penalized in expectation (not on every draw).
    # After #227 the only row that can take the zero branch is `counts == 1`; every other
    # sub-2 value raised above.
    out = np.zeros(tr.shape, dtype=np.float64)
    ok = counts >= 2
    out[ok] = tr[ok] / counts[ok]
    return out


def correction_for(moments: GroupMoments, perts, means: np.ndarray, *,
                   comparator: str) -> np.ndarray:
    """The sampling correction to subtract, in whichever space this run is scoring.

    ``comparator`` is REQUIRED and never defaulted. Both mismatches raise: a ``bulk_lognorm``
    run over jk-less moments would silently get ``tr Σ̂/n``, which is not the variance of a
    group-sum statistic; and a ``lognorm`` run over jk-bearing moments is reading an artifact
    built in the wrong space. Neither is a number worth producing.
    """
    if comparator not in ("lognorm", *PSEUDOBULK_COMPARATORS):
        raise ValueError(
            f"unknown comparator {comparator!r}")
    if comparator == "lognorm":
        if moments.jk is not None:
            raise ValueError(
                "comparator is 'lognorm' but these GroupMoments carry a jackknife, so they "
                "were built in the bulk_lognorm space; their counts/sumsq do not describe "
                "this comparator."
            )
        return trace_over_n_for(moments, perts, means)
    if moments.jk is None:
        raise ValueError(
            f"comparator is {comparator!r} but these GroupMoments carry no jackknife (jk is "
            "None). The driver that produced them did not run the second pass; it must, or "
            "the metric must not be requested on it. This never falls back to tr Sigma/n."
        )
    index = {str(p): i for i, p in enumerate(moments.perts)}
    try:
        rows = np.asarray([index[str(p)] for p in perts], dtype=np.intp)
    except KeyError as exc:
        raise ValueError(
            f"label {exc.args[0]!r} is absent from these GroupMoments; some driver restricted "
            "them. Moments span ALL groups including the control."
        ) from None
    return moments.jk[rows]


def correction_per_gene_for(moments: GroupMoments, perts, *, comparator: str,
                            who: str) -> np.ndarray:
    """``[len(perts), G]`` of ``jk_gene``, aligned to ``perts`` exactly as
    :func:`correction_for` aligns the scalar ``jk``.

    Same index-by-label route and the same "moments span ALL groups" contract, so a caller can
    restrict a correction to a gene subset without re-deriving the alignment. Raises rather than
    falling back: a signal-fraction floor scores a gene SUBSET, so a whole-panel correction
    against a subset distance is not a degraded answer, it is a wrong one -- the numerator would
    subtract a correction earned on 18,533 genes from a distance measured on a few hundred.
    """
    if comparator not in PSEUDOBULK_COMPARATORS:
        raise ValueError(
            f"{who}: per-gene jackknife terms exist only on the pseudobulk (jackknife) comparators {PSEUDOBULK_COMPARATORS}; "
            f"this run's comparator is {comparator!r}."
        )
    if moments is None or moments.jk_gene is None:
        raise ValueError(
            f"{who}: these GroupMoments carry no per-gene jackknife (jk_gene is None). Building "
            "it is gated on `per_gene_jk=True` at whichever reader produced them, so either they "
            "came from a producer that was not asked for it -- rebuild them -- or from a driver "
            "that cannot supply it at all. The in-memory, shard-streaming and cell-streaming "
            "readers can; the PARTITIONED one cannot, and no rebuild will change that."
        )
    labels = [str(pp) for pp in moments.perts]
    index = {lab: i for i, lab in enumerate(labels)}
    # A dict keeps the LAST row for a repeated stringified label, so a duplicate -- or a
    # `1` next to a `"1"` -- would align the per-gene correction to a different row than the
    # scalar `correction_for` and the means use, and the numerator and denominator legs could
    # then score the same row against different corrections. Refused here, once, because this
    # is the one function both legs go through (codex review).
    if len(index) != len(labels):
        seen, dupes = set(), []
        for lab in labels:
            if lab in seen and lab not in dupes:
                dupes.append(lab)
            seen.add(lab)
        raise ValueError(
            f"{who}: these GroupMoments carry {len(labels)} groups but only {len(index)} "
            f"distinct stringified labels (e.g. {dupes[:3]}). A signal-fraction floor aligns a "
            "per-gene correction by label, so a duplicate would silently pair a row with "
            "another row's noise."
        )
    # The REQUESTED labels have to be distinct too, not just the moments' own. With duplicates
    # in a precomputed `real_bulk`, `_row_labels_from_index` raises on the collapsed index (the
    # numerator) while this function happily hands the same correction row to both (the
    # denominator) -- the numerator-raises/denominator-continues asymmetry again, one level out.
    # Repository preprocessing emits unique canonical labels, so this rejects no legal panel
    # (codex review round 2).
    req = [str(pp) for pp in perts]
    if len(set(req)) != len(req):
        # Counter, not `req.count(lab)` per element: the comprehension form is O(n^2) purely to
        # format a message, and `req` is one row per perturbation -- 20,000 on a full archive.
        from collections import Counter
        dupes = sorted(lab for lab, k in Counter(req).items() if k > 1)
        raise ValueError(
            f"{who}: the requested labels are not distinct once stringified (e.g. "
            f"{dupes[:3]}). A signal-fraction floor aligns a per-gene correction by label, so a "
            "duplicate would hand one row's noise to another row."
        )
    try:
        # From `req`, not `perts`: `perts` may be a one-shot iterable and the duplicate check
        # above has already consumed it (codex review round 3).
        rows = np.asarray([index[lab] for lab in req], dtype=np.intp)
    except KeyError as exc:
        raise ValueError(
            f"{who}: label {exc.args[0]!r} is absent from these GroupMoments; some driver "
            "restricted them. Moments span ALL groups including the control."
        ) from None
    return moments.jk_gene[rows]


def unbiased_sq_dist(pred_means, real_means, pred_trace_over_n, real_trace_over_n):
    """Unbiased ``‖μ_pred − μ_real‖²``, SUMMED over genes, per aligned row.

    The plug-in squared distance minus both sides' ``tr Σ̂/n`` terms. Summed, not
    gene-averaged, because #202's magnitude ``m_p`` is defined summed over genes.

    ⚠️ The metric call sites apply ``1/G`` to this SUMMED primitive.
    :func:`metrics.delta.mse_unbiased` and :func:`metrics.delta.mse_unbiased_capped` thereby
    return the historical gene-averaged squared-expression scale.

    All four arguments must be row-aligned: ``pred_means``/``real_means`` are [n, G] and the
    two trace terms are [n]. NaN in either trace term still propagates, but ``n < 2`` is no
    longer such a case: :func:`trace_over_n_for` returns 0.0 there rather than NaN (issue
    #219), so a thin group now reaches the metric with an uncorrected -- hence upward-biased --
    finite value instead of vanishing from the aggregate.
    """
    pred_means = np.asarray(pred_means, dtype=np.float64)
    real_means = np.asarray(real_means, dtype=np.float64)
    if pred_means.shape != real_means.shape:
        raise ValueError(
            f"pred_means {pred_means.shape} and real_means {real_means.shape} must match"
        )
    d = pred_means - real_means
    return (np.einsum("ij,ij->i", d, d)
            - np.asarray(pred_trace_over_n, dtype=np.float64)
            - np.asarray(real_trace_over_n, dtype=np.float64))
