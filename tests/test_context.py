from dataclasses import asdict

import numpy as np
import pytest

from cell_eval2.config import DEParams, EvalConfig
from cell_eval2.context import (
    MIN_CELLS, ContextParams, _check_pred_covers, _eval_config, _validate_side, resolve_targets,
)


def test_params_defaults_match_spec():
    assert asdict(ContextParams()) == dict(
        pert_col='target', control='non-targeting', target_gene_map=None, cell_mean_target_sum=1e4,
        snr_eta=(.9,), snr_cpm=5., de=asdict(DEParams()), seed=0,
        allow_fractional_counts=False, device='auto', num_threads=-1)
    # CS-D25: the family scores in the v2 expression metrics' cell_mean space.
    assert ContextParams().cell_mean_target_sum == EvalConfig().cell_mean_target_sum
    assert ContextParams(snr_eta=.8).snr_eta == (.8,)
    assert MIN_CELLS == 4
    p = ContextParams(de=DEParams(backend='scanpy'), target_gene_map={'*': None}, num_threads=2,
                      cell_mean_target_sum=2.5e4)
    cfg = _eval_config(p)
    for name in ('pert_col', 'control', 'de', 'target_gene_map', 'cell_mean_target_sum',
                 'device', 'num_threads', 'allow_fractional_counts'):
        assert getattr(cfg, name) == getattr(p, name)


@pytest.mark.parametrize('eta', [(), (1.,), (-.1,), (.9, .9), (float('nan'),)])
def test_params_refuse_bad_eta(eta):
    with pytest.raises(ValueError, match='snr_eta'):
        ContextParams(snr_eta=eta)


@pytest.mark.parametrize('kwargs', [dict(snr_cpm=-1), dict(snr_cpm=float('inf')),
                                   dict(cell_mean_target_sum=0), dict(cell_mean_target_sum=float('nan'))])
def test_params_refuse_bad_scale(kwargs):
    with pytest.raises(ValueError):
        ContextParams(**kwargs)


@pytest.mark.parametrize('de', [DEParams(mean_calc='geometric'), DEParams(backend='deseq2')])
def test_params_refuse_sign_breaking_de(de):
    with pytest.raises(ValueError, match='sign identity'):
        ContextParams(de=de)


@pytest.mark.parametrize('ts', [None, 2.5e4])
def test_real_and_pred_means_use_the_params_target_sum(make_context_testset, ts):
    # Both sides' group means are log1p(ts * mean_c(y_c / L_c)), ts = 1e4 unless set; the
    # expectation is formed from the counts directly.
    from cell_eval2 import context as ctx

    real, pred = make_context_testset()['A']
    params = ContextParams(de=DEParams(backend='scanpy'),
                           **({} if ts is None else {'cell_mean_target_sum': ts}))
    ts = 1e4 if ts is None else ts

    def expected(adata, labels):
        X = np.asarray(adata.X, dtype=np.float64)
        F = X / X.sum(1, keepdims=True)
        obs = adata.obs['target'].astype(str).to_numpy()
        return np.array([np.log1p(ts * F[obs == label].mean(0)) for label in labels])

    side = ctx._real_side(real, params=params, cfg=_eval_config(params), genes_ref=None)
    np.testing.assert_allclose(side.full.means, expected(real, side.labels), rtol=1e-12)
    targets = side.labels[:-1]
    np.testing.assert_allclose(ctx._pred_means(pred, targets, params), expected(pred, targets), rtol=1e-12)


def test_snr_gate_reads_control_cpm_at_the_params_target_sum():
    # Controls at 6 and 4 CPM as log means at a non-default target sum, and large noise-free
    # changes: only the strict 5 CPM gate decides, and the scorer must hand it the target sum the
    # means were built with (at 5e4 the 6 CPM control would read 3; at 1e4 the 4 CPM one, 10).
    import polars as pl
    from cell_eval2 import context as ctx

    ts = 2.5e4
    ctrl = np.log1p(ts * np.array([6e-6, 4e-6, 6e-6, 4e-6]))
    no_de = pl.DataFrame(schema={'target': pl.String, 'feature': pl.String,
                                 'p_adj': pl.Float64, 'log2_fold_change': pl.Float64})
    truth = {'A': np.vstack([ctrl + 3, ctrl + 2, ctrl]), 'B': np.vstack([ctrl + 2, ctrl + 3, ctrl])}
    truth = {c: ctx._Moments(m, np.zeros_like(m), no_de) for c, m in truth.items()}
    family = ctx._score_family(truth, {c: m.means[:-1] - m.means[-1] for c, m in truth.items()},
                               targets=['t0', 't1'], genes=['g0', 'g1', 'g2', 'g3'],
                               panel_cols=np.array([], dtype=np.int64), own_gene={},
                               params=ContextParams(cell_mean_target_sum=ts))
    assert family.snr_counts['0.9']['n_entries'] == 4  # both targets x (g0, g2)


def test_resolve_targets_intersection_and_min_cells():
    counts = {'A': {'g0': 9, 'g1': 9, 'g2': 9, 'non-targeting': 4},
              'B': {'g0': 9, 'g1': 3, 'non-targeting': 4}}
    assert resolve_targets(counts, control='non-targeting') == (['g0'], {'A': ['g1', 'g2'], 'B': ['g1']})


def test_resolve_targets_refuses_small_control():
    with pytest.raises(ValueError, match='control'):
        resolve_targets({'A': {'g0': 4, 'non-targeting': 3}}, control='non-targeting')


def test_resolve_targets_refuses_empty_target_set():
    with pytest.raises(ValueError, match='target'):
        resolve_targets({'A': {'g0': 4, 'non-targeting': 4}, 'B': {'g1': 4, 'non-targeting': 4}}, control='non-targeting')


def _validate(adata, side='real', genes_ref=None, **kwargs):
    params = ContextParams(de=DEParams(backend='scanpy'), **kwargs)
    return _validate_side(adata, side=side, params=params, cfg=_eval_config(params), genes_ref=genes_ref)


def test_validate_side_refuses_missing_pert_col_and_null_labels(make_context_testset):
    real = make_context_testset()['A'][0]
    missing = real.copy()
    del missing.obs['target']
    with pytest.raises(ValueError, match='target'):
        _validate(missing)
    real.obs.loc[real.obs.index[0], 'target'] = None
    with pytest.raises(ValueError, match='null'):
        _validate(real)


def test_validate_side_refuses_gene_order_mismatch(make_context_testset):
    real = make_context_testset()['A'][0]
    with pytest.raises(ValueError, match='order'):
        _validate(real, genes_ref=real.var_names.to_numpy()[::-1])


def test_validate_side_refuses_lognorm_input(make_context_testset):
    real = make_context_testset()['A'][0]
    real.X = np.log1p(real.X)
    with pytest.raises(ValueError):
        _validate(real)


def test_validate_side_fractional_pred_needs_opt_in(make_context_testset):
    pred = make_context_testset()['A'][1]
    pred.X += .25
    with pytest.raises(ValueError):
        _validate(pred, side='pred')
    np.testing.assert_array_equal(_validate(pred, side='pred', allow_fractional_counts=True), pred.var_names)
    with pytest.raises(ValueError):
        _validate(pred, side='real', allow_fractional_counts=True)


def test_check_pred_covers_names_missing_targets():
    with pytest.raises(ValueError, match='g1'):
        _check_pred_covers(np.array(['g0']), ['g0', 'g1'], 'A')
    _check_pred_covers(np.array(['g0', 'g1', 'g2']), ['g0', 'g1'], 'A')


RESULT_COLUMNS = ['metric', 'eta', 'value', 'floor', 'replicate', 'kind', 'n_contexts',
                  'n_targets', 'n_entries', 'version', 'reason', 'replicate_reason']
BREAKDOWN_COLUMNS = ['metric', 'eta', 'axis', 'label', 'label2', 'value', 'replicate',
                     'n_entries', 'reason', 'replicate_reason']


def _score(data, **kwargs):
    from cell_eval2.context import score_context

    params = kwargs.pop('params', ContextParams(de=DEParams(backend='scanpy')))
    return score_context(data, params=params, **kwargs)


def _row(result, name):
    return result.results.filter(result.results['metric'] == name).row(0, named=True)


def test_end_to_end_schema(tmp_path, make_context_testset):
    import json
    import polars as pl

    result = _score(make_context_testset(), outdir=tmp_path,
                    params=ContextParams(de=DEParams(backend='scanpy'), snr_eta=(.9, .8)))
    assert result.results.columns == RESULT_COLUMNS
    assert result.breakdown.columns == BREAKDOWN_COLUMNS
    assert result.results.height == 12
    assert set(p.name for p in tmp_path.iterdir()) == {'context_results.csv', 'context_breakdown.csv', 'context_meta.json'}
    for name in ('context_results.csv', 'context_breakdown.csv'):
        frame = pl.read_csv(tmp_path / name)
        assert frame.columns == (RESULT_COLUMNS if name == 'context_results.csv' else BREAKDOWN_COLUMNS)
    for row in result.results.iter_rows(named=True):
        assert row['floor'] == (None if row['kind'] == 'reference' else .5 if row['metric'] == 'context_dda' else 0.)
        assert (row['replicate'] is None) == (row['kind'] == 'reference')
        assert row['n_contexts'] == 3 and row['n_targets'] == 6 and row['version'] == 1
        assert (row['eta'] is not None) == row['metric'].endswith('_snr')
        if np.isnan(row['value']):
            assert row['reason']
        if row['replicate'] is not None and np.isnan(row['replicate']):
            assert row['replicate_reason']
    meta = json.loads((tmp_path / 'context_meta.json').read_text())
    assert set(meta) == {'family', 'family_version', 'metric_versions', 'cell_eval2_version', 'params',
                         'de_backend', 'environment', 'contexts', 'n_targets', 'targets_dropped',
                         'pred_labels_ignored', 'snr', 'dda_gates', 'timings_s'}
    assert meta['family'] == 'context' and meta['family_version'] == 1
    assert meta['de_backend'] == 'scanpy'
    assert list(meta['snr']) == ['0.9', '0.8']
    assert len(meta['dda_gates']) == 3
    assert all(set(g) == {'x', 'y', 'full', 'h1', 'h2'} for g in meta['dda_gates'])


def test_context_agnostic_prediction_reads_floor(make_context_testset):
    data = make_context_testset()
    pred = data['A'][1]
    result = _score({c: (r, pred) for c, (r, _) in data.items()})
    assert result.results.head(6)['value'].to_list() == [0.] * 6
    assert result.breakdown.filter(result.breakdown['axis'] == 'context').head(18)['value'].to_list() == [0.] * 18


def test_replicate_calls_and_averaging(monkeypatch, make_context_testset):
    from dataclasses import replace
    import polars as pl
    import cell_eval2.context as ctx
    from cell_eval2.metrics.context import DdaScores, Trio, Value

    h1 = {c: ctx._Moments(np.array([[1., 3.], [2., 4.], [7., 9.]]), np.zeros((3, 2)), pl.DataFrame()) for c in 'AB'}
    h2 = {c: ctx._Moments(m.means * 3, m.q, m.de) for c, m in h1.items()}
    calls = []

    def stub(**kwargs):
        calls.append(kwargs)
        return len(calls)

    assert ctx._replicate(h1, h2, stub) == [1, 2]
    assert calls[0]['truth'] is h2 and calls[1]['truth'] is h1
    for call, source in zip(calls, (h1, h2)):
        for c in source:
            np.testing.assert_array_equal(call['pred_delta'][c], source[c].means[:-1] - source[c].means[-1])

    original = ctx._score_family
    values = iter([0., 1., 3.])

    def replace_scores(*args, **kwargs):
        result = original(*args, **kwargs)
        value = next(values)
        trio = Trio(value, value, value)
        interaction = replace(result.interaction, pooled=trio,
                              by_context={c: trio for c in result.interaction.by_context})
        count = 1 if value == 1 else 3
        dda = DdaScores(Value(value), count, {pair: (Value(value), count) for pair in result.dda.by_pair})
        return replace(result, interaction=interaction,
                       snr={eta: interaction for eta in result.snr}, dda=dda)

    monkeypatch.setattr(ctx, '_score_family', replace_scores)
    result = _score(make_context_testset())
    assert result.results.head(7)['replicate'].to_list() == [2.] * 7
    predictive = result.breakdown.filter(~result.breakdown['metric'].is_in(['context_share', 'context_xcos']))
    assert predictive['replicate'].to_list() == [2.] * predictive.height


def test_replicate_is_deterministic(make_context_testset):
    data = make_context_testset()
    a, b = _score(data), _score(data)
    for result in (a, b):
        for metric in ('context_slope', 'context_rho', 'context_amp', 'context_dda'):
            assert np.isfinite(_row(result, metric)['replicate']), metric
    np.testing.assert_array_equal(a.results['replicate'].to_numpy(), b.results['replicate'].to_numpy())
    c = _score(data, params=ContextParams(de=DEParams(backend='scanpy'), seed=1))
    for metric in ('context_slope', 'context_rho', 'context_amp', 'context_dda'):
        assert np.isfinite(_row(c, metric)['replicate']), metric
    assert _row(a, 'context_slope')['replicate'] != _row(c, 'context_slope')['replicate']


def test_determinism_check_rejects_nan_replicates(monkeypatch, make_context_testset):
    from dataclasses import replace
    import polars as pl

    result = _score(make_context_testset())
    invalid = replace(result, results=result.results.with_columns(pl.lit(float('nan')).alias('replicate')))
    monkeypatch.setitem(globals(), '_score', lambda *args, **kwargs: invalid)
    with pytest.raises(AssertionError):
        test_replicate_is_deterministic(make_context_testset)


def test_extra_pred_labels_and_control_are_ignored(make_context_testset, caplog):
    import anndata as ad

    data = make_context_testset()
    expanded, trimmed = {}, {}
    for c, (real, pred) in data.items():
        extra = pred[:3].copy()
        extra.obs['target'] = 'g30'
        expanded[c] = real, ad.concat([pred, extra], index_unique='-')
        trimmed[c] = real, pred[pred.obs.target != 'non-targeting'].copy()
    a, b = _score(expanded), _score(trimmed)
    assert a.results.equals(b.results)
    assert a.breakdown.equals(b.breakdown)
    assert a.meta['pred_labels_ignored'] == dict.fromkeys('ABC', 1)
    assert b.meta['pred_labels_ignored'] == dict.fromkeys('ABC', 0)
    messages = _ignore_messages(caplog)
    assert len(messages) == 3
    assert all("'g30'" in m and 'non-targeting' not in m for m in messages)


def _ignore_messages(caplog):
    return [r.getMessage() for r in caplog.records if 'ignoring prediction labels' in r.getMessage()]


def test_predicted_control_alone_is_not_reported(make_context_testset, caplog):
    result = _score(make_context_testset())
    assert result.meta['pred_labels_ignored'] == dict.fromkeys('ABC', 0)
    assert _ignore_messages(caplog) == []


def test_custom_control_label_is_not_reported(make_context_testset, caplog):
    data = {}
    for c, (real, pred) in make_context_testset().items():
        real, pred = real.copy(), pred.copy()
        for side in (real, pred):
            side.obs['target'] = side.obs['target'].replace({'non-targeting': 'NTC'})
        data[c] = real, pred
    result = _score(data, params=ContextParams(control='NTC', de=DEParams(backend='scanpy')))
    assert result.meta['pred_labels_ignored'] == dict.fromkeys('ABC', 0)
    assert _ignore_messages(caplog) == []


def test_drops_targets_missing_in_a_context(make_context_testset, caplog):
    data = make_context_testset(drop={'B': ['g5']})
    data = {c: (r, p[p.obs.target != 'g5'].copy()) for c, (r, p) in data.items()}
    result = _score(data)
    assert result.meta['n_targets'] == 5
    assert result.meta['targets_dropped'] == {'A': ['g5'], 'B': [], 'C': ['g5']}
    assert 'g5' in caplog.text


def test_tiny_real_groups_are_excluded_before_de(make_context_testset):
    result = _score(make_context_testset(extra_groups={'g20': 1, 'g21': 2, 'g22': 3}))
    assert all(d == ['g20', 'g21', 'g22'] for d in result.meta['targets_dropped'].values())


def test_de_runs_on_the_cohort(monkeypatch, make_context_testset):
    from cell_eval2 import run
    from cell_eval2.ceiling import _disjoint_halves

    data = make_context_testset(drop={'B': ['g5']}, extra_groups={'g20': 2})
    calls = []
    original = run._compute_de_side

    def spy(adata, **kwargs):
        calls.append(adata.copy())
        return original(adata, **kwargs)

    monkeypatch.setattr(run, '_compute_de_side', spy)
    _score(data)
    assert len(calls) == 9
    cohort = {f'g{i}' for i in range(6)} | {'non-targeting'}
    for adata in calls[:3]:
        assert set(adata.obs.target) == cohort
    halves = _disjoint_halves(data['A'][0], 'target', 'non-targeting', 0)
    for got, half in zip(calls[1:3], halves):
        assert set(got.obs_names) == set(half[half.obs.target.isin(cohort)].obs_names)


def test_refuses_fewer_than_two_contexts():
    for data in ({}, {'A': ('does-not-exist', 'does-not-exist')}):
        with pytest.raises(ValueError, match='two|2'):
            _score(data)


def test_resolvable_labels_all_dropped_from_targets(make_context_testset):
    data = make_context_testset(n_targets=3, drop={'B': ['g0']})
    for real, pred in data.values():
        for adata in (real, pred):
            adata.obs['target'] = adata.obs.target.replace({'g1': 'x', 'g2': 'y'})
    result = _score(data)
    assert result.meta['n_targets'] == 2
    assert result.meta['targets_dropped']['A'] == ['g0']


def test_two_contexts(make_context_testset):
    result = _score(make_context_testset(contexts=('A', 'B')))
    pairs = result.breakdown.filter(result.breakdown['axis'] == 'context_pair')
    assert pairs.height == 2
    assert pairs['label'].to_list() == ['A', 'A'] and pairs['label2'].to_list() == ['B', 'B']


def test_all_genes_are_panel_genes(make_context_testset):
    result = _score(make_context_testset(n_targets=6, n_genes=6, cells_per_group=60))
    for row in result.results.iter_rows(named=True):
        if row['metric'] == 'context_dda':
            assert np.isfinite(row['value'])
        else:
            assert np.isnan(row['value']) and 'no genes left' in row['reason']
            assert row['n_entries'] == 0


def test_all_zero_pred_cells_stay_finite(make_context_testset):
    data = make_context_testset()
    for _, pred in data.values():
        indices = np.flatnonzero(pred.obs.target == 'g0')[:3]
        pred.X[indices] = 0
    result = _score(data)
    assert np.isfinite(result.results['value'].to_numpy()).all()


def test_context_names_are_verbatim(make_context_testset):
    result = _score(make_context_testset(contexts=('A|1', 'B,2')))
    pairs = result.breakdown.filter(result.breakdown['axis'] == 'context_pair')
    assert pairs['label'].to_list() == ['A|1', 'A|1']
    assert pairs['label2'].to_list() == ['B,2', 'B,2']


def test_meta_has_no_paths_and_strict_fingerprints(tmp_path, make_context_testset):
    import json

    data = make_context_testset(contexts=('A', 'B'))
    paths = {}
    for c, pair in data.items():
        paths[c] = tuple(tmp_path / f'{c}.{side}.h5ad' for side in ('real', 'pred'))
        for adata, path in zip(pair, paths[c]):
            adata.write_h5ad(path)
    a = _score(paths)
    assert str(tmp_path) not in json.dumps(a.meta)
    assert a.meta['environment']
    data['A'][1].X[0, 0] += 1
    data['A'][1].write_h5ad(paths['A'][1])
    b = _score(paths)
    assert a.meta['contexts']['A']['pred']['fingerprint'] != b.meta['contexts']['A']['pred']['fingerprint']
    assert a.meta['contexts']['A']['real'] == b.meta['contexts']['A']['real']


def test_pred_missing_target_is_refused(make_context_testset):
    data = make_context_testset()
    real, pred = data['A']
    data['A'] = real, pred[pred.obs.target != 'g0'].copy()
    with pytest.raises(ValueError, match='g0'):
        _score(data)


def test_real_raw_and_layers_do_not_change_outputs(make_context_testset):
    data = make_context_testset()
    expected = _score(data)
    for real, _ in data.values():
        raw = real.copy()
        raw.X = np.ones_like(real.X)
        real.raw = raw
        real.layers['different_counts'] = real.X * 3
    actual = _score(data)
    assert actual.results.equals(expected.results)
    assert actual.breakdown.equals(expected.breakdown)
    assert {k: v for k, v in actual.meta.items() if k != 'timings_s'} == {
        k: v for k, v in expected.meta.items() if k != 'timings_s'}


def test_de_input_has_only_counts_and_labels(monkeypatch, make_context_testset):
    from cell_eval2 import run

    data = make_context_testset(extra_groups={'g20': 2})
    for real, _ in data.values():
        real.obs['extra'] = 1
        real.var['extra'] = 1
        real.raw = real.copy()
        real.layers['extra'] = real.X.copy()
        real.obsm['extra'] = np.ones((real.n_obs, 2))
        real.varm['extra'] = np.ones((real.n_vars, 2))
        real.uns['extra'] = 'unused'
    original = run._compute_de_side
    calls = []

    def spy(adata, **kwargs):
        assert adata.raw is None
        assert list(adata.obs.columns) == ['target']
        assert not list(adata.var.columns)
        assert not (adata.layers or adata.obsm or adata.varm or adata.uns)
        assert adata.obs.target.dtype == object
        assert all(type(label) is str for label in adata.obs.target)
        calls.append(adata.n_obs)
        return original(adata, **kwargs)

    monkeypatch.setattr(run, '_compute_de_side', spy)
    _score(data)
    assert len(calls) == 9


def test_replicate_is_independent_of_label_dtype_and_paths(tmp_path, make_context_testset):
    import pandas as pd

    data = make_context_testset(extra_groups={'g20': 2})
    expected = _score(data)
    for real, pred in data.values():
        for adata in (real, pred):
            adata.obs['target'] = pd.Categorical(
                adata.obs.target, categories=sorted(set(adata.obs.target), reverse=True))
    categorical = _score(data)
    paths = {}
    for c, pair in data.items():
        paths[c] = tuple(tmp_path / f'{c}.{side}.h5ad' for side in ('real', 'pred'))
        for adata, path in zip(pair, paths[c]):
            adata.write_h5ad(path)
    on_disk = _score(paths)
    for actual in (categorical, on_disk):
        assert actual.results.equals(expected.results)
        assert actual.breakdown.equals(expected.breakdown)
        assert actual.meta['dda_gates'] == expected.meta['dda_gates']


def test_full_cohort_de_shares_counts(monkeypatch, make_context_testset):
    from cell_eval2 import context as ctx, run

    real = make_context_testset()['A'][0]
    original = run._compute_de_side
    calls = []

    def spy(adata, **kwargs):
        if not calls:
            assert adata.X is real.X
        calls.append(adata.n_obs)
        return original(adata, **kwargs)

    monkeypatch.setattr(run, '_compute_de_side', spy)
    params = ContextParams(de=DEParams(backend='scanpy'))
    ctx._real_side(real, params=params, cfg=_eval_config(params), genes_ref=None)
    assert len(calls) == 3


def test_first_half_is_released_before_processing_second(monkeypatch, make_context_testset):
    import weakref
    from cell_eval2 import context as ctx, ceiling

    real = make_context_testset()['A'][0]
    original_split = ceiling._disjoint_halves
    original_moments = ctx._cell_mean_moments
    halves = []
    calls = []

    def split(*args):
        a, b = original_split(*args)
        halves.extend([weakref.ref(a), weakref.ref(b)])
        return a, b

    def moments(*args, **kwargs):
        if len(calls) == 2:
            assert halves[0]() is None
        calls.append(1)
        return original_moments(*args, **kwargs)

    monkeypatch.setattr(ceiling, '_disjoint_halves', split)
    monkeypatch.setattr(ctx, '_cell_mean_moments', moments)
    params = ContextParams(de=DEParams(backend='scanpy'))
    ctx._real_side(real, params=params, cfg=_eval_config(params), genes_ref=None)
    assert len(calls) == 3
    assert all(ref() is None for ref in halves)


@pytest.mark.parametrize('extra_numpy_params', [False, True])
def test_numpy_params_score_and_write_json(tmp_path, make_context_testset, extra_numpy_params):
    import json
    from collections import UserDict

    extra = dict(snr_cpm=np.float32(5), cell_mean_target_sum=np.float32(1e4),
                 num_threads=np.int64(1), target_gene_map=UserDict({np.str_('g0'): np.str_('g0'), 'g1': None}))
    params = ContextParams(
        de=DEParams(backend='scanpy'), snr_eta=np.array([0.9], dtype=np.float32),
        seed=np.int64(0), **(extra if extra_numpy_params else {}))
    result = _score(make_context_testset(), params=params, outdir=tmp_path)
    meta = json.loads((tmp_path / 'context_meta.json').read_text())
    assert meta['params']['snr_eta'] == [float(np.float32(.9))]
    assert meta['params']['seed'] == 0
    assert meta['params']['target_gene_map'] == ({'g0': 'g0', 'g1': None} if extra_numpy_params else None)
    assert meta['params'] == json.loads(json.dumps(result.meta['params']))
    assert type(params.snr_eta) is tuple and all(type(e) is float for e in params.snr_eta)
    assert type(params.snr_cpm) is type(params.cell_mean_target_sum) is float
    assert type(params.seed) is type(params.num_threads) is int
    if extra_numpy_params:
        assert type(params.target_gene_map) is dict
        assert all(type(k) is str and (v is None or type(v) is str) for k, v in params.target_gene_map.items())
    assert (tmp_path / 'context_results.csv').is_file()
    assert (tmp_path / 'context_breakdown.csv').is_file()


@pytest.mark.parametrize('seed', [0.5, np.float64(1.5), float('nan'), float('inf')])
def test_params_refuse_non_integral_seed(seed):
    with pytest.raises(ValueError, match='seed'):
        ContextParams(seed=seed)


@pytest.mark.parametrize('mapping', [{1: 'g0'}, {'g0': 1}, {'g0': ['g1']}, [('g0', 'g0')]])
def test_params_refuse_invalid_target_gene_map(mapping):
    with pytest.raises(ValueError, match='target_gene_map'):
        ContextParams(target_gene_map=mapping)


def test_metadata_serialization_precedes_output_files(tmp_path, monkeypatch, make_context_testset):
    from cell_eval2 import baseline

    monkeypatch.setattr(baseline, '_environment_record', lambda backend: {'invalid': object()})
    with pytest.raises(TypeError, match='JSON serializable'):
        _score(make_context_testset(), outdir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_nested_numpy_params_still_write_json(tmp_path, make_context_testset):
    import json

    params = ContextParams(de=DEParams(backend='scanpy', p_adj_threshold=np.float32(0.05)),
                           allow_fractional_counts=np.bool_(True))
    _score(make_context_testset(), params=params, outdir=tmp_path)
    meta = json.loads((tmp_path / 'context_meta.json').read_text())
    assert meta['params']['de']['p_adj_threshold'] == pytest.approx(0.05)
    assert meta['params']['allow_fractional_counts'] is True
    assert type(params.allow_fractional_counts) is bool


@pytest.mark.parametrize('bad', [1.5, -1.5, True, np.bool_(False), '2'])
def test_num_threads_must_be_an_integer(bad):
    with pytest.raises(ValueError, match='num_threads'):
        ContextParams(num_threads=bad)


def test_num_threads_accepts_numpy_integers():
    assert ContextParams(num_threads=np.int32(4)).num_threads == 4
    assert type(ContextParams(num_threads=np.int32(4)).num_threads) is int


def test_allow_fractional_counts_must_be_a_bool():
    with pytest.raises(ValueError, match='allow_fractional_counts'):
        ContextParams(allow_fractional_counts='yes')


def test_context_document_settings_and_pinned_de_inputs(tmp_path, monkeypatch, make_context_testset):
    import json
    from cell_eval2 import context as ctx, run
    from cell_eval2.config import FilterParams
    from cell_eval2.settings import engine_record

    params = ContextParams(de=DEParams(backend='pdex', p_adj_threshold=np.float32(.05)),
                           device='cpu', num_threads=4)
    configs = []
    original = run._compute_de_side

    def capture(adata, **kwargs):
        configs.append(kwargs['cfg'])
        return original(adata, **kwargs)

    monkeypatch.setattr(run, '_compute_de_side', capture)
    result = _score(make_context_testset(), params=params, outdir=tmp_path)
    assert configs
    for cfg in configs:
        assert {key: getattr(cfg, key) for key in (
            'target_sum', 'filter', 'version', 'input_type', 'autodetect_input_type',
            'allow_discrete', 'validate_input', 'max_counts_per_cell')} == {
                'target_sum': 1e6, 'filter': FilterParams(filter_gene_min_cpm_cell=5.),
                'version': 'v2', 'input_type': 'counts', 'autodetect_input_type': False,
                'allow_discrete': False, 'validate_input': True, 'max_counts_per_cell': 1e6}
    fresh = ctx._eval_config(params)
    assert fresh.filter is not configs[0].filter
    fresh.filter.filter_gene_min_cpm_cell = 123.
    assert ctx._eval_config(params).filter.filter_gene_min_cpm_cell == 5.
    assert result.document == json.loads((tmp_path / 'evaluation_results.json').read_text())
    settings = result.document['suite']['settings']
    assert settings == {
        'scoring_path': 'context', 'pert_col': 'target', 'control': 'non-targeting',
        'target_gene_map': None, 'cell_mean_target_sum': 1e4, 'snr_eta': .9,
        'snr_cpm': 5., 'seed': 0, 'device': 'cpu',
        'de': {**{k: v for k, v in asdict(params.de).items() if k != 'lfc_nmae_clip'},
               'p_adj_threshold': float(np.float32(.05)),
               'backend': 'pdex', 'engine': engine_record('pdex')}}
    assert 'lfc_nmae_clip' not in settings['de']
    assert type(settings['de']['p_adj_threshold']) is float


def _earlier_context_outputs(out):
    files = ('evaluation_results.json', 'context_results.csv', 'context_breakdown.csv', 'context_meta.json')
    previous = {name: f'earlier {name}\n'.encode() for name in files}
    for name, contents in previous.items():
        (out / name).write_bytes(contents)
    return previous


@pytest.mark.parametrize('names', [('A',), ('A', ''), ('A', 3)])
def test_context_argument_refusals_preserve_all_outputs(tmp_path, names, monkeypatch):
    from cell_eval2 import context as ctx

    previous = _earlier_context_outputs(tmp_path)
    monkeypatch.setattr(ctx, '_load', lambda source: pytest.fail('loaded before argument refusal'))
    with pytest.raises(ValueError, match='two contexts|nonempty strings'):
        _score({name: ('missing', 'missing') for name in names}, outdir=tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == previous


def test_context_removes_stale_document_before_loading(tmp_path, monkeypatch, make_context_testset):
    from cell_eval2 import context as ctx

    _earlier_context_outputs(tmp_path)
    original = ctx._load

    def load(source):
        assert not (tmp_path / 'evaluation_results.json').exists()
        return original(source)

    monkeypatch.setattr(ctx, '_load', load)
    data = make_context_testset()
    real, pred = data['A']
    data['A'] = real, pred[pred.obs.target != 'g0'].copy()
    with pytest.raises(ValueError, match='prediction missing'):
        _score(data, params=ContextParams(de=DEParams(backend='pdex'), device='cpu'), outdir=tmp_path)
    assert not (tmp_path / 'evaluation_results.json').exists()


def test_several_thresholds_remove_document_and_warn_once(tmp_path, make_context_testset, caplog):
    _earlier_context_outputs(tmp_path)
    result = _score(make_context_testset(), outdir=tmp_path,
                    params=ContextParams(de=DEParams(backend='pdex'), device='cpu', snr_eta=(.8, .9)))
    assert result.document is None
    assert {p.name for p in tmp_path.iterdir()} == {
        'context_results.csv', 'context_breakdown.csv', 'context_meta.json'}
    warnings = [r.getMessage() for r in caplog.records if r.levelname == 'WARNING']
    assert warnings == ['evaluation_results.json holds one SNR threshold; not written for snr_eta=(0.8, 0.9)']


def test_context_document_build_precedes_all_writes(tmp_path, monkeypatch, make_context_testset):
    from cell_eval2 import context as ctx

    def refuse(*args, **kwargs):
        assert not list(tmp_path.iterdir())
        raise ValueError('document refused')

    monkeypatch.setattr(ctx.evaluation_results, 'build_context_document', refuse)
    with pytest.raises(ValueError, match='document refused'):
        _score(make_context_testset(), outdir=tmp_path,
               params=ContextParams(de=DEParams(backend='pdex'), device='cpu'))
    assert not list(tmp_path.iterdir())


def test_context_document_is_written_last(tmp_path, monkeypatch, make_context_testset):
    from cell_eval2 import context as ctx

    original = ctx.evaluation_results.write_document
    written = []

    def write(doc, path):
        assert {p.name for p in tmp_path.iterdir()} == {
            'context_results.csv', 'context_breakdown.csv', 'context_meta.json'}
        original(doc, path)
        written.append(path.name)

    monkeypatch.setattr(ctx.evaluation_results, 'write_document', write)
    _score(make_context_testset(), outdir=tmp_path,
           params=ContextParams(de=DEParams(backend='pdex'), device='cpu'))
    assert written == ['evaluation_results.json']


@pytest.mark.parametrize('invalid', [object(), float('nan')])
def test_context_settings_serialization_precedes_all_writes(tmp_path, monkeypatch, make_context_testset, invalid):
    from cell_eval2 import settings

    monkeypatch.setattr(settings, 'engine_record', lambda backend: invalid)
    with pytest.raises((TypeError, ValueError)):
        _score(make_context_testset(), outdir=tmp_path,
               params=ContextParams(de=DEParams(backend='pdex'), device='cpu'))
    assert not list(tmp_path.iterdir())


def test_context_document_settings_resolve_auto(monkeypatch):
    from cell_eval2 import context as ctx, run

    params = ContextParams()
    monkeypatch.setattr(run, '_cache_device', lambda cfg: 'cpu')
    settings = ctx._document_settings(params, ctx._eval_config(params), 'pdex')
    assert settings['device'] == 'cpu'
    assert settings['de']['backend'] == 'pdex'
