import json

import polars as pl
import pytest

from cell_eval2.cli import main


def _args(data, root, outdir):
    root.mkdir(parents=True, exist_ok=True)
    args = ['context', '-o', str(outdir), '--set', 'de.backend=scanpy']
    for c, (real, pred) in data.items():
        r, p = root / f'{c}.real.h5ad', root / f'{c}.pred.h5ad'
        real.write_h5ad(r)
        pred.write_h5ad(p)
        args.extend(['--context', c, str(r), str(p)])
    return args


def test_cli_context_end_to_end(tmp_path, make_context_testset, capsys):
    out = tmp_path / 'out'
    main(_args(make_context_testset(), tmp_path / 'inputs', out))
    assert {p.name for p in out.iterdir()} == {
        'context_results.csv', 'context_breakdown.csv', 'context_meta.json', 'evaluation_results.json'}
    stdout = capsys.readouterr().out
    assert 'context_slope' in stdout and 'context_dda' in stdout and 'replicate' in stdout
    assert stdout.splitlines()[-1] == 'wrote evaluation_results.json'
    assert json.loads((out / 'context_meta.json').read_text())['de_backend'] == 'scanpy'


def test_cli_context_refuses_duplicate_names(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(['context', '--context', 'A', 'r', 'p', '--context', 'A', 'r', 'p',
              '-o', str(tmp_path), '--set', 'de.backend=scanpy'])
    assert exc.value.code == 2
    assert 'duplicate context' in capsys.readouterr().err


def test_cli_context_set_accepts_only_de_keys(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(['context', '--context', 'A', 'r', 'p', '--context', 'B', 'r', 'p',
              '-o', str(tmp_path), '--set', 'de.backend=scanpy', '--set', 'pert_col=x'])
    assert exc.value.code == 2
    assert 'only de.' in capsys.readouterr().err


@pytest.mark.parametrize('extension', ['yaml', 'json'])
def test_cli_context_target_gene_map_file(tmp_path, make_context_testset, extension):
    import yaml

    data = make_context_testset()
    main(_args(data, tmp_path / 'genes', tmp_path / 'original'))
    mapping = {f'construct_{i + 1}': f'g{i}' for i in range(6)}
    reverse = {v: k for k, v in mapping.items()}
    for real, pred in data.values():
        for adata in (real, pred):
            adata.obs['target'] = adata.obs.target.astype(str).replace(reverse)
    path = tmp_path / f'map.{extension}'
    path.write_text(json.dumps(mapping) if extension == 'json' else yaml.safe_dump(mapping))
    main(_args(data, tmp_path / 'constructs', tmp_path / 'mapped') + ['--target-gene-map', str(path)])
    a = pl.read_csv(tmp_path / 'original' / 'context_results.csv')
    b = pl.read_csv(tmp_path / 'mapped' / 'context_results.csv')
    assert a.equals(b)
    assert str(path) not in (tmp_path / 'mapped' / 'context_meta.json').read_text()


def test_cli_context_no_target_genes(tmp_path, make_context_testset):
    main(_args(make_context_testset(), tmp_path / 'inputs', tmp_path / 'out') + ['--no-target-genes'])
    result = pl.read_csv(tmp_path / 'out' / 'context_results.csv')
    assert result.row(0, named=True)['n_entries'] == 6 * 40
    meta = json.loads((tmp_path / 'out' / 'context_meta.json').read_text())
    assert meta['params']['target_gene_map'] == {'*': None}


def test_cli_context_snr_eta_list(tmp_path, make_context_testset):
    main(_args(make_context_testset(), tmp_path / 'inputs', tmp_path / 'out') + ['--snr-eta', '.9', '.8'])
    result = pl.read_csv(tmp_path / 'out' / 'context_results.csv')
    for name in ('context_slope_snr', 'context_rho_snr', 'context_amp_snr'):
        assert result.filter(pl.col('metric') == name)['eta'].to_list() == [.9, .8]


@pytest.mark.parametrize('contents', ['- g0', 'g0: 123', '12: g0'])
def test_cli_context_refuses_non_mapping_gene_file(tmp_path, contents, capsys):
    path = tmp_path / 'map.yaml'
    path.write_text(contents)
    with pytest.raises(SystemExit) as exc:
        main(['context', '--context', 'A', 'r', 'p', '--context', 'B', 'r', 'p',
              '-o', str(tmp_path / 'out'), '--set', 'de.backend=scanpy', '--target-gene-map', str(path)])
    assert exc.value.code == 2
    assert 'mapping' in capsys.readouterr().err


def test_cli_context_gene_flags_are_mutually_exclusive(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(['context', '--context', 'A', 'r', 'p', '-o', str(tmp_path),
              '--set', 'de.backend=scanpy', '--target-gene-map', 'map.yaml', '--no-target-genes'])
    assert exc.value.code == 2
    assert 'not allowed with argument' in capsys.readouterr().err


@pytest.mark.parametrize('refusal', ['duplicate', 'mapping', 'set', 'parameters'])
def test_cli_context_refusals_preserve_outputs(tmp_path, refusal):
    out = tmp_path / 'out'
    out.mkdir()
    previous = {name: f'earlier {name}\n'.encode() for name in (
        'evaluation_results.json', 'context_results.csv', 'context_breakdown.csv', 'context_meta.json')}
    for name, contents in previous.items():
        (out / name).write_bytes(contents)
    second = 'A' if refusal == 'duplicate' else 'B'
    extra = {'duplicate': [], 'mapping': ['--target-gene-map', str(tmp_path / 'missing.json')],
             'set': ['--set', 'pert_col=x'], 'parameters': ['--snr-eta', '1']}[refusal]
    with pytest.raises(SystemExit) as exc:
        main(['context', '--context', 'A', 'missing', 'missing',
              '--context', second, 'missing', 'missing', '-o', str(out), *extra])
    assert exc.value.code == 2
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


def test_cli_context_document_no_target_genes(tmp_path, make_context_testset):
    out = tmp_path / 'out'
    main(_args(make_context_testset(), tmp_path / 'inputs', out)
         + ['--set', 'de.backend=pdex', '--device', 'cpu', '--no-target-genes'])
    doc = json.loads((out / 'evaluation_results.json').read_text())
    assert doc['suite']['settings']['target_gene_map'] == {'*': None}


def test_cli_context_several_thresholds_no_document(tmp_path, make_context_testset, capsys):
    out = tmp_path / 'out'
    main(_args(make_context_testset(), tmp_path / 'inputs', out)
         + ['--set', 'de.backend=pdex', '--device', 'cpu', '--snr-eta', '0.8', '0.9'])
    assert {p.name for p in out.iterdir()} == {
        'context_results.csv', 'context_breakdown.csv', 'context_meta.json'}
    assert capsys.readouterr().out.splitlines()[-1] == (
        'evaluation_results.json not written: one SNR threshold per document (got 2)')
