# Context metrics

The `context` family scores how a perturbation's response differs across two or
more contexts. One call scores the entire test set, with headline metrics
`context_slope` and `context_dda`, diagnostics, reference values, exact floors,
and a split-half replicate. It has its own versioned registry outside the
per-context metric catalog and profiles. All context metrics and the family
start at version 1.

## Usage and inputs

```bash
cell-eval2 context \
  --context A A.real.h5ad A.pred.h5ad \
  --context B B.real.h5ad B.pred.h5ad \
  --context C C.real.h5ad C.pred.h5ad \
  -o context-output --set de.backend=scanpy --snr-eta 0.9 0.8
```

```python
from cell_eval2.config import DEParams
from cell_eval2.context import ContextParams, score_context

result = score_context(
    {"A": (real_A, pred_A), "B": (real_B, pred_B)},
    params=ContextParams(de=DEParams(backend="scanpy"), snr_eta=(0.9,)),
    outdir="context-output",
)
print(result.results)
```

Each input is an AnnData or a path to `.h5ad` or a cell-layout `.csad` archive.
Inputs are counts, with identical gene names and order. The default label column
is `target`, and the control is `non-targeting`; override them with `--pert-col`
and `--control`. The scored targets are the intersection of real targets having
at least four cells in every context. Every real control also needs four cells.
Dropped real labels are reported. Predictions must cover the scored targets;
other labels are ignored and reported, except the control: predictions normally
carry control cells, and they are ignored silently because both sides' deltas
use the real control. Fractional
prediction counts require `--allow-fractional-counts` (Python parameter of the
same name). Real counts remain strict; log-normalized inputs are unsupported.

Context names are used verbatim in the breakdown. `--target-gene-map FILE` reads
a YAML or JSON mapping from labels to genes or null. For example,
`{"construct_1": "g0", "construct_2": "g1"}` resolves construct labels.
`--no-target-genes` declares `{"*": null}` and excludes nothing; these flags are
mutually exclusive. `--set` accepts only `de.KEY=VALUE` overrides. Set
`de.backend=scanpy` explicitly for CPU DE; `--device cpu` alone does not control
DE backend auto-selection. Geometric-mean DE and DESeq2 are refused because they
can break the identity between pseudobulk-delta and DE-LFC signs.

## Space, decomposition and noise

For each target and control group, the cell_mean pseudobulk is
`M(t,g) = log1p(ts * mean_cells(count(c,g) / L(c)))`, with `L(c)` the cell's
count sum over **all** genes and `ts = 10,000`: the v2 expression metrics'
`cell_mean` space, from their kernel (`cell_eval2.moments`), with per-gene
delete-one jackknife variances `Q(t,g)`. All-zero cells contribute zeros and
remain in the group size. A delta is `ln((CPM_t + 10^6/ts) / (CPM_c + 10^6/ts))`,
so `ts` only sets the pseudocount (100 CPM). `ContextParams(cell_mean_target_sum=...)`
changes it (Python only); every metric moves with it except `context_dda`, whose
signs and DE gate do not depend on it.

Real and predicted deltas subtract the context's real control:
`D_c(t) = M_c(t) - M_c(control)` and
`Dhat_c(t) = Mhat_c(t) - M_c(control)`. For the interaction and reference metrics,
remove the target genes of the whole real panel, including targets outside the
scored intersection. Then center over targets and contexts:

```text
a_c = D_c - mean_targets(D_c)
gamma_c = a_c - mean_contexts(a_c)
var_a_c = Q_c * (1 - 2/n) + sum_targets(Q_c) / n²
var_gamma_c = (1 - 1/K)² * var_a_c + sum_other_contexts(var_a) / K²
```

Here `n` is the scored target count and `K` the context count. The control
cancels in target centering, so only target variances enter these noise terms.
Apply the same centering to the prediction. Prediction noise is not corrected.

## Metrics and floors

Let `E = sum(gamma² - var_gamma)`, `P = sum(gamma_hat²)`, and
`C = sum(gamma_hat * gamma)`, summing over all contexts and scored entries.
The per-context breakdown uses the same formulas within each context.

| Metric | Definition | Role | Floor |
|---|---|---|---|
| `context_slope` | `C / E` | headline: reproduced interaction | 0 |
| `context_rho` | `C / sqrt(P * E)` | cosine diagnostic; higher is better | 0 |
| `context_amp` | `sqrt(P / E)` | amplitude diagnostic; 1 is the correct amplitude | 0 |
| `context_slope_snr` | slope on the high-SNR mask | headline companion | 0 |
| `context_rho_snr` | rho on the high-SNR mask | diagnostic | 0 |
| `context_amp_snr` | amp on the high-SNR mask | diagnostic | 0 |
| `context_dda` | direction accuracy on discordant DE entries | headline | 0.5 |
| `context_share` | `sum(gamma² - var_gamma) / sum(a² - var_a)` | real-data reference | — |
| `context_xcos` | mean pairwise corrected cosine of `a` | real-data reference | — |

`slope = rho * amp`. Inflating a prediction's interaction inflates slope; inspect
amp alongside it. Scores are raw, with no clipping or scaling to the replicate.
A non-positive corrected denominator produces NaN with a reason. Empty high-SNR
masks do too. Removing all genes makes the interaction and reference metrics
undefined; DDA is still evaluated in the full gene space.

Context-agnostic predictions (one response per target plus any context offset)
and predictions that only express context means have exactly zero interaction.
To suppress floating-point cancellation residue, the trio is exactly zero if
`P <= 1e-20 * sum(Dhat²)`. The right side uses **all** panel-reduced entries even
when scoring a mask; each per-context guard uses the same reference energy.
Undefined denominators and empty masks take precedence over this guard.

For `context_xcos(A,B)`, the numerator is `sum(a_A * a_B)` and the denominator is
the square root of the product of the two corrected target energies. Both
energies must individually be positive; an undefined pair makes the headline
undefined with that pair's reason. Reference metrics have no replicate or floor.

For DDA, each context pair gates on real DE entries with `p_adj < 0.05` in both
contexts, finite and opposite LFC signs, and no own target gene. Other panel
target genes remain. The thresholds follow `de.p_adj_threshold` and
`de.min_abs_log2fc`; the latter is off at zero and excludes absolute LFC strictly
below its threshold. Each gated item receives the average of the two context
credits: 1 for matching sign, 0 for opposite sign, and 0.5 for a zero predicted
delta. The headline pools all gated items across context pairs. Empty pairs are
NaN with a reason and contribute no items. Identical predicted deltas in all
contexts score exactly 0.5.

## Replicate and high-SNR selection

Every real group is split into disjoint halves of `floor(n_cells / 2)` cells,
using `seed=0` by default (`--seed` to change it). The split visits labels in
lexical order, independent of categorical ordering or in-memory versus path
inputs. Labels outside the scored cohort also consume random draws.
Each half predicts the other,
subtracting its **own** control. Each direction uses its truth half's jackknife,
DE gate and high-SNR mask. Report the arithmetic mean of the two directional
values, including for DDA; do not pool DDA items between directions. A NaN in
either direction propagates with its reason.

This is a **half-depth replicate**. Its rho is lower than a full-depth replicate
would be. Its high-SNR selection bias is also larger than for the full-depth
truth used to score submitted predictions.

High-SNR entries pass the real signal-fraction threshold `eta` in at least one
context, together with control expression **strictly greater than** `snr_cpm`
(default 5 CPM). The signal fraction gate is inclusive at eta and requires a
nonzero effect; equivalently, `abs(delta) / jackknife_SD >= 1/sqrt(1-eta)`.
Union the per-context masks, then remove the panel genes. `snr_eta` defaults to
`(0.9,)`; multiple distinct values in `[0,1)` add rows keyed by `eta`. Unfiltered
metrics are always reported too.

The following measured A/B/C example (`ts = 10,000`, split seed 0) illustrates
the tradeoff; it is not a calibration target for arbitrary test sets.

| Filter | z cut | Entries kept | Genes/target median (p10) | Per-context median A / B / C | Replicate slope | rho | amp |
|---|---|---|---|---|---|---|---|
| all genes | — | 100% | 18,233 | — | 1.00 | 0.55 | 1.81 |
| eta 0.8 | 2.24 | 10.9% | 1,488 (1,003) | 518 / 464 / 495 | 0.64 | 0.68 | 0.94 |
| eta 0.9 | 3.16 | 3.7% | 310 (143) | 101 / 92 / 91 | 0.79 | 0.84 | 0.94 |
| eta 0.95 | 4.47 | 1.3% | 62 (19) | 23 / 17 / 15 | 0.89 | 0.93 | 0.96 |

**Selection bias:** the same real cells select high-SNR entries and supply the
truth. Selected entries carry noise that won selection; correcting average
noise leaves an inflated truth denominator, so filtered values read low,
including the replicate. The measured bias grows as eta falls. Selecting on all
cells for the replicate would include the predicting half and be optimistic.
Cross-fitting is not implemented in version 1.

## Outputs

The returned `ContextResult` contains Polars `results` and `breakdown` tables,
a `meta` dictionary, and `document`: the evaluation document when `snr_eta` has
one threshold, or `None` with several thresholds. With `outdir`, the call writes:

- `context_results.csv`: `metric, eta, value, floor, replicate, kind, n_contexts,
  n_targets, n_entries, version, reason, replicate_reason`. Registry order,
  then requested eta order; eta is empty for unfiltered metrics. Reference
  floors and replicates are empty. `n_entries` counts (target, gene) entries,
  or gated context-pair items for DDA.
- `context_breakdown.csv`: `metric, eta, axis, label, label2, value, replicate,
  n_entries, reason, replicate_reason`. The trio, its SNR variants and share
  use axis `context`; DDA and xcos use `context_pair`. A pair has two separate
  label columns, preserving context names verbatim.
- `context_meta.json`: family and metric versions, package version, resolved
  parameters and DE backend, engine and numeric-stack provenance, strict input
  content fingerprints and cell/target counts, scored-target count, dropped
  labels, counts of ignored prediction labels (the control is never counted),
  per-eta entry and gene-count
  summaries, full/H1/H2 gate sizes and target counts per context pair, and
  timings. Input file paths are never recorded.
- `evaluation_results.json`: the schema v1 evaluation document, written only
  for one SNR threshold (the default). It contains the same values as the tables
  and is also available as `ContextResult.document` without `outdir`.

The document's `context` labels are the context names verbatim, in sorted order.
Each `context_pair` label is a JSON array of two names in sorted order, for
example `["A", "B"]`; pairs are also ordered by their sorted names. Its
statistics are `value` (the whole-test-set headline), `floor` and `replicate`;
reference metrics have only `value`. Missing numbers are JSON null. The
`reason` facet contains the CSV's reason text exactly when the headline is
null; a missing replicate's reason stays in the CSV's `replicate_reason`.

The document's `suite.settings` records `scoring_path="context"`, `pert_col`,
`control`, `target_gene_map` (the mapping or null; `--no-target-genes` records
`{"*": null}`), `cell_mean_target_sum`, `snr_eta` (one number), `snr_cpm`,
`seed`, the resolved `device`, and `de`. The `de` object contains all `DEParams`
fields, with the resolved `backend` and an added `engine` distribution name.
NumPy scalars become JSON numbers. `num_threads` and `allow_fractional_counts`
are not recorded as settings.

After its argument checks, a call with `outdir` first removes an earlier
`evaluation_results.json`, before loading any input. A later failure or a call
with several thresholds therefore leaves no stale document. Refused arguments,
including invalid context names and the CLI's own checks, touch no output file.
The document is built and checked before any output file is written, then written
last, after the two CSVs and metadata.

After its two metric summary lines, the CLI prints `wrote evaluation_results.json`
for one threshold. With several thresholds it writes the three other files and
prints `evaluation_results.json not written: one SNR threshold per document (got N)`.
The scorer also logs one warning naming those thresholds.

Real moments, DE and replicate references are recomputed per call, processing
one context at a time. There is no saved-reference artifact in this version.
