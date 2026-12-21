import numpy as np
import pytest

from cell_eval2.metrics.context import (
    CONTEXT_METRICS, CONTEXT_METRICS_VERSION, decompose, high_snr_mask,
    interaction_scores, noise_variances, reference_scores,
    undefined_interaction, undefined_reference,
)


def _data():
    rng = np.random.default_rng(7)
    return {c: rng.normal(size=(4, 3)) for c in 'ABC'}


def _zeros(data):
    return {c: np.zeros_like(v) for c, v in data.items()}


def _trios(scores):
    return [scores.pooled, *scores.by_context.values()]


def _values(trio):
    return [trio.slope, trio.rho, trio.amp]


def test_decompose_cancels_a_per_context_offset():
    data = _data()
    shifted = {c: v + i * np.array([2, 5, -3]) for i, (c, v) in enumerate(data.items())}
    for left, right in zip(decompose(data), decompose(shifted)):
        for c in data:
            np.testing.assert_allclose(left[c], right[c], atol=1e-12)


def test_context_agnostic_prediction_scores_exactly_zero():
    truth = _data()
    pred = {c: truth['A'] + i * 0.3 for i, c in enumerate(truth)}
    for mask in (None, np.arange(12).reshape(4, 3) % 2 == 0):
        scores = interaction_scores(decompose(pred)[1], decompose(truth)[1], _zeros(truth), delta_hat=pred, mask=mask)
        for trio in _trios(scores):
            assert _values(trio) == [0, 0, 0]


def test_context_mean_prediction_scores_exactly_zero():
    truth = _data()
    pred = {c: np.tile(v[0], (4, 1)) for c, v in truth.items()}
    scores = interaction_scores(decompose(pred)[1], decompose(truth)[1], _zeros(truth), delta_hat=pred)
    for trio in _trios(scores):
        assert _values(trio) == [0, 0, 0]


def test_tiny_aligned_prediction_keeps_formulas():
    truth = _data()
    gamma = decompose(truth)[1]
    scores = interaction_scores({c: v * 1e-7 for c, v in gamma.items()}, gamma, _zeros(truth),
                                delta_hat={c: v * 1e-7 for c, v in truth.items()})
    for trio in _trios(scores):
        np.testing.assert_allclose(_values(trio), [1e-7, 1, 1e-7], rtol=1e-9)


def test_slope_equals_rho_times_amp():
    truth = _data()
    pred = {c: np.sin(v) for c, v in truth.items()}
    scores = interaction_scores(decompose(pred)[1], decompose(truth)[1],
                                {c: np.full_like(v, 0.01) for c, v in truth.items()}, delta_hat=pred)
    for trio in _trios(scores):
        assert trio.slope == pytest.approx(trio.rho * trio.amp, rel=1e-12)


def test_noise_free_perfect_prediction():
    truth = _data()
    gamma = decompose(truth)[1]
    for trio in _trios(interaction_scores(gamma, gamma, _zeros(truth), delta_hat=truth)):
        np.testing.assert_allclose(_values(trio), [1, 1, 1])


def test_noise_variances_exact_operator():
    q = {c: np.exp(v) for c, v in _data().items()}
    expected_a, expected_g = _zeros(q), _zeros(q)
    for source in q:
        for t in range(4):
            for g in range(3):
                basis = _zeros(q)
                basis[source][t, g] = 1
                a, gamma = decompose(basis)
                for c in q:
                    expected_a[c] += a[c] ** 2 * q[source][t, g]
                    expected_g[c] += gamma[c] ** 2 * q[source][t, g]
    for actual, expected in zip(noise_variances(q), (expected_a, expected_g)):
        for c in q:
            np.testing.assert_allclose(actual[c], expected[c], atol=1e-12)


def test_masked_denominator_uses_masked_noise():
    gamma = _data()
    pred = {c: v * 2 for c, v in gamma.items()}
    noise = {c: np.full_like(v, 0.01) for c, v in gamma.items()}
    mask = np.arange(12).reshape(4, 3) % 2 == 0
    result = interaction_scores(pred, gamma, noise, delta_hat=pred, mask=mask)
    den = sum((v[mask] ** 2 - noise[c][mask]).sum() for c, v in gamma.items())
    dot = sum((v[mask] * pred[c][mask]).sum() for c, v in gamma.items())
    assert result.pooled.slope == pytest.approx(dot / den)
    assert result.n_entries == 6


def test_nan_precedes_zero_guard():
    gamma = _data()
    for mask in (None, np.zeros((4, 3), dtype=bool)):
        result = interaction_scores(_zeros(gamma), gamma,
                                    {c: v * v + 1 for c, v in gamma.items()}, delta_hat=gamma, mask=mask)
        for trio in _trios(result):
            assert np.isnan(_values(trio)).all() and trio.reason
    for result in (undefined_interaction('AB', 'empty'), undefined_reference('AB', 'empty')):
        assert result.n_entries == 0
    assert undefined_reference('AB', 'empty').xcos.reason == 'empty'


def test_masked_context_agnostic_prediction_is_zero():
    pred = {c: np.array([[0.], [0.1]]) for c in 'ABC'}
    gamma = {c: np.array([[v], [-v]]) for c, v in zip('ABC', [1., 1., -2.])}
    scores = interaction_scores(decompose(pred)[1], gamma, _zeros(gamma),
                                delta_hat=pred, mask=np.array([[True], [False]]))
    for trio in _trios(scores):
        assert _values(trio) == [0, 0, 0]


def test_reference_scores_hand_example():
    a = {'A': np.array([[1., 0], [-1, 1], [0, -1]]),
         'B': np.array([[0., 1], [1, -1], [-1, 0]])}
    gamma = decompose(a)[1]
    noise = {c: np.full_like(v, 0.1) for c, v in a.items()}
    r = reference_scores(a, gamma, noise, _zeros(a))
    assert r.share.value == pytest.approx(6 / 6.8)
    assert r.xcos.value == pytest.approx(-2 / 3.4)
    assert r.share_by_context['A'].value == pytest.approx(3 / 3.4)
    assert r.n_entries == 6


def test_xcos_needs_both_energies_positive():
    a = {c: np.array([[1.], [-1.]]) for c in 'AB'}
    for noise in ({c: np.full((2, 1), 1.5) for c in a},
                  {'A': np.zeros((2, 1)), 'B': np.full((2, 1), 1.5)}):
        r = reference_scores(a, a, noise, _zeros(a))
        assert np.isnan(r.xcos.value) and r.xcos.reason
    a['C'] = a['A']
    noise = _zeros(a)
    noise['C'][:] = 1.5
    r = reference_scores(a, a, noise, _zeros(a))
    assert np.isfinite(r.xcos_by_pair['A', 'B'].value)
    assert np.isnan(r.xcos.value)
    assert r.xcos.reason == r.xcos_by_pair['A', 'C'].reason


def test_high_snr_mask_union_and_cpm():
    # eta=.75, delta=2 and noise=1 put the signal exactly at the threshold.
    means = {c: np.array([[3., 3., 3.], [1., 1., 1.]]) for c in 'AB'}
    q = {'A': np.full((2, 3), 5.), 'B': np.full((2, 3), 0.5)}
    means['B'][1, 1] = 0
    means['B'][0, 1] = 2
    mask = high_snr_mask(means, q, eta=.75, cpm=0, target_sum=5e4, panel_cols=np.array([2]))
    np.testing.assert_array_equal(mask, [[True, False]])


@pytest.mark.parametrize('ts', [1e4, 5e4])
def test_high_snr_cpm_gate_reads_cpm_at_the_given_target_sum(ts):
    # Controls at 6 and 4 CPM, as cell_mean log means at this target sum; a large, noise-free
    # change on every gene, so only the strict 5 CPM gate decides.
    ctrl = np.log1p(ts * np.array([6e-6, 4e-6, 6e-6]))
    means = {'A': np.vstack([ctrl + 3, ctrl])}
    q = {'A': np.zeros((2, 3))}
    mask = high_snr_mask(means, q, eta=.9, cpm=5., target_sum=ts, panel_cols=np.array([2]))
    np.testing.assert_array_equal(mask, [[True, False]])


def test_registry_pins_names_versions_floors():
    names = ['context_slope', 'context_rho', 'context_amp', 'context_slope_snr',
             'context_rho_snr', 'context_amp_snr', 'context_dda', 'context_share', 'context_xcos']
    assert list(CONTEXT_METRICS) == names
    assert CONTEXT_METRICS_VERSION == 1
    assert [m.version for m in CONTEXT_METRICS.values()] == [1] * 9
    assert [m.floor for m in CONTEXT_METRICS.values()] == [0.] * 6 + [.5, None, None]
    assert [m.kind for m in CONTEXT_METRICS.values()] == ['score', 'diagnostic', 'diagnostic'] * 2 + ['score', 'reference', 'reference']
    assert [m.direction for m in CONTEXT_METRICS.values()] == ['higher', 'higher', 'none'] * 2 + ['higher', 'none', 'none']
    assert all(m.name == name and m.description for name, m in CONTEXT_METRICS.items())


def _de_tables():
    import polars as pl

    rows = [(f'g{t}', f'g{g}', .01, 1.) for t in range(3) for g in range(5)]
    x = pl.DataFrame(rows, schema=['target', 'feature', 'p_adj', 'log2_fold_change'], orient='row')
    y = x.with_columns((-pl.col('log2_fold_change')).alias('log2_fold_change'))
    return x, y


def _gate(x, y, own=None, floor=0):
    from cell_eval2.metrics.context import dda_gate

    return dda_gate(x, y, targets=['g0', 'g1', 'g2'], genes=[f'g{i}' for i in range(5)],
                    own_gene={} if own is None else own, p_adj_threshold=.05, min_abs_log2fc=floor)


def test_dda_gate_selection():
    import polars as pl

    x, y = _de_tables()
    y = y.with_columns(
        pl.when((pl.col('target') == 'g0') & (pl.col('feature') == 'g3')).then(.05)
        .otherwise(pl.col('p_adj')).alias('p_adj'),
        pl.when(pl.col('feature') == 'g4').then(float('nan'))
        .when((pl.col('target') == 'g1') & (pl.col('feature') == 'g3')).then(1.)
        .otherwise(pl.col('log2_fold_change')).alias('log2_fold_change'),
    )
    gate = _gate(x, y, {0: 0, 1: 1, 2: 2})
    assert set(zip(gate.t, gate.g)) == {(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 3)}
    assert gate.n_sig_both == 14
    assert gate.n_targets == 3
    np.testing.assert_array_equal(gate.sign_x, 1)
    np.testing.assert_array_equal(gate.sign_y, -1)


def test_dda_gate_min_abs_log2fc():
    import polars as pl

    x, y = _de_tables()
    x = x.with_columns(pl.when(pl.col('feature') == 'g3').then(.05).otherwise(.1).alias('log2_fold_change'))
    gate = _gate(x, y, floor=.1)
    assert len(gate.t) == 12 and 3 not in gate.g


def test_dda_gate_partial_and_empty_own_gene_map():
    x, y = _de_tables()
    assert len(_gate(x, y).t) == 15
    gate = _gate(x, y, {1: 1})
    assert len(gate.t) == 14 and (1, 1) not in set(zip(gate.t, gate.g))


def test_dda_score_semantics():
    from cell_eval2.metrics.context import DdaGate, dda_score

    gate = DdaGate(np.array([0, 0, 0]), np.array([0, 1, 2]), np.ones(3), -np.ones(3), 3, 1)
    one = DdaGate(np.array([0]), np.array([0]), np.ones(1), -np.ones(1), 1, 1)
    pred = {'A': np.array([[1., -1., 0.]]), 'B': np.array([[-1., 1., 0.]]), 'C': np.ones((1, 3))}
    scores = dda_score(pred, {('A', 'B'): gate, ('B', 'C'): one})
    assert scores.by_pair['A', 'B'][0].value == .5
    assert scores.by_pair['B', 'C'][0].value == 0
    assert scores.dda.value == .375 and scores.n_pairs == 4


def test_identical_predicted_delta_reads_half():
    from cell_eval2.metrics.context import dda_score

    gate = _gate(*_de_tables())
    pred = np.random.default_rng(2).normal(size=(3, 5))
    pred[0, 0] = 0
    assert dda_score({'A': pred, 'B': pred}, {('A', 'B'): gate}).dda.value == .5


def test_dda_empty_gate():
    from cell_eval2.metrics.context import dda_score

    x, y = _de_tables()
    empty = _gate(x.head(0), y.head(0))
    pred = {c: np.ones((3, 5)) for c in 'ABC'}
    scores = dda_score(pred, {('A', 'B'): empty, ('A', 'C'): _gate(x, y)})
    assert scores.dda.value == .5
    assert np.isnan(scores.by_pair['A', 'B'][0].value)
    assert scores.by_pair['A', 'B'][0].reason == 'no gated pairs'
    result = dda_score(pred, {('A', 'B'): empty})
    assert np.isnan(result.dda.value) and result.dda.reason
