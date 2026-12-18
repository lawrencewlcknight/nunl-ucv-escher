"""Offline stage budgets, independent evidence, artifact identity and fail-closed gates."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import hunl_escher.preflop_preparation as implementation
from hunl_escher.preflop_artifacts import cell_key


def descriptors():
    return [dict(cards=[0, 1, 2, 3 + i // 16], history=[0, 0, 0, 0], path=[1, 1],
                 choices=[(i // 4) % 4, i % 4]) for i in range(256)]


def cells(rows, count, seed):
    return {cell_key(row): dict(descriptor=row, samples=count, mean_bb=1., se_bb=.125,
            sample_variance_bb2=.125 ** 2 * count, independent_seed=seed)
            for row in rows}


def solution():
    certificate = dict(support_passed=True, stability_passed=True, coverage_min=1.,
        ess_min=32., tv_max=.01, branches=[dict(supported_mass=1., strategy_tv=.01,
        weighted_ess=32., reach_probability=1., stability_ready=True)])
    return dict(revision=1, actor=0, legal_actions=[1, 4], actions=[1, 4],
        strategy=np.full((169, 2), .5).tolist(), reach=np.full((2, 1326), 1./1326).tolist(),
        completed_batches=64, root_updates=[64]*169, root_ess=[32.]*169,
        root_tv=[.01]*169, certificate=certificate)


@pytest.fixture
def prepared_stubs(monkeypatch, tmp_path):
    checkpoint = tmp_path / 'checkpoint.pkl'
    checkpoint.write_bytes(b'frozen fake checkpoint')
    expected = implementation.digest(checkpoint)
    monkeypatch.setattr(implementation, 'POLICY_SHA256', expected)
    # The loader in the artifact module compares this known identity too.
    import hunl_escher.preflop_artifacts as artifacts
    monkeypatch.setattr(artifacts, 'POLICY_SHA256', expected)
    clock, stages = [1000.], []
    monkeypatch.setattr(implementation, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(implementation, '_load', lambda path: ('game', 'blueprint'))
    def priors(game, blueprint, *, deadline):
        stages.append(('policy', deadline - clock[0]))
        clock[0] += 1.
        records = [dict(root=name, passed=True, public_history=[0, 0, 0, 0, i])
                   for i, (name, _) in enumerate(implementation.ROOTS)]
        priors = {implementation.public_key(record['public_history']):
                  dict(actions=[1, 4], strategy=np.full((169, 2), .5).tolist(),
                       preparation_updates=1000, certified_solution=solution()) for record in records}
        return priors, descriptors(), records
    def samples(game, blueprint, rows, count, *, seed, deadline):
        stages.append(('sample', count, seed, deadline - clock[0]))
        clock[0] += 1.
        return cells(rows, count, seed), [{}]
    monkeypatch.setattr(implementation, '_prepare_priors', priors)
    monkeypatch.setattr(implementation, '_sample_cells', samples)
    monkeypatch.setattr(implementation, '_state_from_descriptor', lambda game, row: None)
    monkeypatch.setattr(implementation, '_downstream_probe', lambda *args, **kwargs:
                        dict(status='COMPLETE', completed_pairs=3, records=[], decision_seconds=60.))
    stopped = []
    monkeypatch.setattr(implementation, '_shutdown', lambda: stopped.append(True) or True)
    return checkpoint, clock, stages, stopped


def test_bounded_stages_build_hash_verified_immutable_artifact_and_compact_report(prepared_stubs, tmp_path):
    checkpoint, clock, stages, stopped = prepared_stubs
    report = implementation.prepare(checkpoint, tmp_path / 'out', max_seconds=120.)
    assert report['status'] == 'PASS' and report['admission_gate_passed'] and report['workers_stopped']
    assert stopped == [True]
    assert stages[0] == ('policy', 45.)
    assert stages[1][1] == 512 and stages[1][-1] == 22.5
    assert stages[2][1] == 256 and stages[2][-1] == 11.25
    assert stages[1][2] != stages[2][2]
    assert report['scored_play_started'] is False
    assert report['validation_summary']['qualified_cache_cells'] == 256
    assert report['validation_summary']['downstream_probe']['decision_seconds'] == 60.
    directory = Path(report['artifact_directory'])
    assert {p.name for p in directory.iterdir()} == {'manifest.json', 'priors.json', 'payoffs.json', 'validation.json'}
    manifest = implementation.validate_artifact(directory, checkpoint_hash=implementation.digest(checkpoint),
        expected_manifest_sha256=report['artifact_manifest_sha256'])
    assert manifest['status'] == 'PASS'
    with pytest.raises(FileExistsError):
        implementation.prepare(checkpoint, tmp_path / 'out', max_seconds=120.)


@pytest.mark.parametrize('failure', ['offline', 'cache_count', 'holdout_count', 'holdout_bias', 'probe', 'shutdown', 'timeout'])
def test_every_incomplete_or_failed_gate_stops_and_preserves_failed_artifact(prepared_stubs, tmp_path, monkeypatch, failure):
    checkpoint, clock, _, stopped = prepared_stubs
    if failure == 'offline':
        monkeypatch.setattr(implementation, '_prepare_priors', lambda *a, **k: (_ for _ in ()).throw(ValueError('root support')))
    elif failure in ('cache_count', 'holdout_count'):
        def samples(game, blueprint, rows, count, *, seed, deadline):
            bad = (failure == 'cache_count' and count == 512) or (failure == 'holdout_count' and count == 256)
            return cells(rows, count - int(bad), seed), []
        monkeypatch.setattr(implementation, '_sample_cells', samples)
    elif failure == 'holdout_bias':
        original = implementation._assess_holdout
        def wrong(payoffs, holdout):
            report = original(payoffs, holdout)
            report['status'] = 'FAIL'
            report['failures'] = ['predeclared cell']
            return report
        monkeypatch.setattr(implementation, '_assess_holdout', wrong)
    elif failure == 'probe':
        monkeypatch.setattr(implementation, '_downstream_probe', lambda *a, **k: dict(status='INCOMPLETE', completed_pairs=2))
    elif failure == 'shutdown':
        monkeypatch.setattr(implementation, '_shutdown', lambda: False)
    else:
        def too_long(*a, **k):
            clock[0] += 121.
            return dict(status='COMPLETE', completed_pairs=3)
        monkeypatch.setattr(implementation, '_downstream_probe', too_long)
    report = implementation.prepare(checkpoint, tmp_path / failure, max_seconds=120.)
    assert report['status'] == 'FAIL' and not report['admission_gate_passed']
    with pytest.raises(ValueError):
        implementation.validate_artifact(report['artifact_directory'])
    if failure != 'shutdown':
        assert stopped == [True] and report['workers_stopped']


def test_wrong_checkpoint_never_loads_or_launches_workers(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'wrong.pkl'
    checkpoint.write_bytes(b'wrong policy')
    monkeypatch.setattr(implementation, '_load', lambda *args: pytest.fail('Wrong model reached loader'))
    monkeypatch.setattr(implementation, '_shutdown', lambda: True)
    report = implementation.prepare(checkpoint, tmp_path / 'wrong', max_seconds=60.)
    assert report['status'] == 'FAIL' and 'frozen P368' in report['error']


@pytest.mark.parametrize('mutation', ['file', 'manifest', 'identity', 'gate', 'prior', 'solution', 'missing_solution', 'symlink'])
def test_tampered_artifacts_cannot_be_loaded(prepared_stubs, tmp_path, mutation):
    checkpoint, _, _, _ = prepared_stubs
    report = implementation.prepare(checkpoint, tmp_path / mutation, max_seconds=120.)
    directory = Path(report['artifact_directory'])
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if mutation == 'file':
        (directory / 'payoffs.json').write_text('{}')
    elif mutation == 'manifest':
        with pytest.raises(ValueError, match='digest'):
            implementation.validate_artifact(directory, expected_manifest_sha256='0' * 64)
        return
    elif mutation == 'identity':
        manifest['checkpoint_sha256'] = '1' * 64
        implementation._write(manifest_path, manifest)
    elif mutation == 'gate':
        value = json.loads((directory / 'validation.json').read_text())
        value['checks']['workers_stopped'] = False
        implementation._write(directory / 'validation.json', value)
        manifest['files']['validation.json'] = implementation.digest(directory / 'validation.json')
        implementation._write(manifest_path, manifest)
    elif mutation in ('prior', 'solution', 'missing_solution'):
        value = json.loads((directory / 'priors.json').read_text())
        row = value[next(iter(value))]
        if mutation == 'prior':
            row['strategy'][0] = [2., -1.]
        elif mutation == 'solution':
            row['certified_solution']['root_ess'][0] = -1.
        else:
            row.pop('certified_solution')
        implementation._write(directory / 'priors.json', value)
        manifest['files']['priors.json'] = implementation.digest(directory / 'priors.json')
        implementation._write(manifest_path, manifest)
    else:
        real = directory / 'priors-real.json'
        (directory / 'priors.json').rename(real)
        (directory / 'priors.json').symlink_to(real)
    with pytest.raises(ValueError):
        implementation.validate_artifact(directory)


def test_holdout_bound_accounts_for_both_independent_estimates_and_residual_variance():
    rows = descriptors()[:1]
    trained, holdout = cells(rows, 512, 1), cells(rows, 256, 2)
    key = cell_key(rows[0])
    holdout[key]['mean_bb'] = 1.2
    result = implementation._assess_holdout(trained, holdout)
    assert result['status'] == 'PASS' and result['unbiased_residual_identity']
    assert result['cells'][0]['combined_standard_error_bb'] == pytest.approx(np.sqrt(2) * .125)
    assert result['cells'][0]['simultaneous_95_percent_difference_bound_bb'] > .2
    holdout[key]['mean_bb'] = -199.
    assert implementation._assess_holdout(trained, holdout)['status'] == 'FAIL'


def test_shutdown_attempts_both_pool_families_even_if_first_did_not_stop(monkeypatch):
    import hunl_escher.preflop_rollouts as preflop
    import hunl_escher.balanced_flop_rollouts as flop
    called = []
    monkeypatch.setattr(preflop, 'shutdown_worker_pools', lambda: called.append('preflop') or False)
    monkeypatch.setattr(flop, 'shutdown_worker_pools', lambda: called.append('flop') or True)
    assert implementation._shutdown() is False
    assert called == ['preflop', 'flop']


def test_structural_final_validation_failure_revokes_every_pass_marker(prepared_stubs, tmp_path, monkeypatch):
    checkpoint, _, _, _ = prepared_stubs
    original = implementation._prepare_priors
    def invalid(*args, **kwargs):
        priors, descriptors, records = original(*args, **kwargs)
        # Actual root rows are valid; corrupt a nonroot prior to exercise the
        # final artifact check after successful numerical stage admission.
        priors['descendant'] = dict(actions=[1], strategy=[[2.]] * 169, preparation_updates=1)
        return priors, descriptors, records
    monkeypatch.setattr(implementation, '_prepare_priors', invalid)
    report = implementation.prepare(checkpoint, tmp_path / 'invalid-final', max_seconds=120.)
    assert report['status'] == 'FAIL' and not report['admission_gate_passed']
    assert 'Artifact validation failed' in report['error']
    directory = Path(report['artifact_directory'])
    assert json.loads((directory / 'manifest.json').read_text())['status'] == 'FAIL'
    assert json.loads((directory / 'validation.json').read_text())['status'] == 'FAIL'
