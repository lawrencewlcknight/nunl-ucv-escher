"""Blocker-aware teacher targets, root-level validation and fail-closed artifacts."""
from dataclasses import replace
import copy
import hashlib
import json
import time

import numpy as np
import pytest
import torch

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS
from hunl_escher.rebel_belief import PBS, BeliefTarget, ReBeLBeliefModel
from hunl_escher.search_cfr import SearchBudgetExpired
from hunl_escher import rebel_training as training


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(board=(), *, chance=False, all_in=False):
    state = load_hunl_game().new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_native_action(card)
    cursor = 0
    while cursor < len(board):
        state.apply_native_action(1)
        state.apply_native_action(1)
        count = 3 if cursor == 0 else 1
        for card in board[cursor:cursor + count]:
            state.apply_native_action(card)
        cursor += count
    if chance:
        state.apply_native_action(20000 if all_in else 1)
        state.apply_native_action(1)
    return state


def pin_fixture(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'frozen-p368.pt'
    checkpoint.write_bytes(b'unit-test frozen blueprint identity')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(training, 'benchmark_profile', lambda _: {'policy_sha256': digest})
    blueprint = Uniform()
    blueprint.checkpoint_path = checkpoint
    return blueprint, digest


def test_exact_chance_preserves_conditional_constant_under_nonuniform_blockers():
    game = load_hunl_game()
    state = position((8, 21, 38), chance=True)
    pbs = PBS.from_state(state, np.random.default_rng(9).random((2, len(HANDS))) ** 2)
    seen = []
    def conditional(child):
        seen.append(child)
        result = np.tile([[3.], [-3.]], (1, len(HANDS)))
        result[:, ~child.valid] = 0.
        return result
    values, standard_error, info = training.chance_target(
        game, pbs, conditional, np.random.default_rng(10), samples=49)
    expected = np.tile([[3.], [-3.]], (1, len(HANDS)))
    expected[:, ~pbs.valid] = 0.
    np.testing.assert_allclose(values, expected, atol=2e-13)
    np.testing.assert_array_equal(standard_error, 0.)
    assert info['exact_chance_enumeration'] and info['samples'] == len(seen) == 49
    assert info['importance'] == pytest.approx(49 / 45)
    assert len({child.board[-1] for child in seen}) == 49
    assert all(child.phase == 'decision' and child.board[:3] == pbs.board for child in seen)


def test_exact_all_in_river_target_uses_terminal_settlements_and_is_zero_sum():
    game = load_hunl_game()
    state = position((8, 21, 38, 43), chance=True, all_in=True)
    pbs = PBS.from_state(state, np.random.default_rng(29).random((2, len(HANDS))))
    def forbidden(_):
        pytest.fail('Terminal showdown must not ask an auxiliary network for values')
    values, error, info = training.chance_target(game, pbs, forbidden,
                                               np.random.default_rng(30), samples=48)
    assert info['all_in'] and info['exact_chance_enumeration']
    assert info['importance'] == pytest.approx(48 / 44)
    assert np.max(np.abs(values)) <= 200. + 1e-10
    assert abs(np.sum(values * pbs.marginals())) < 1e-9
    assert not values[:, ~pbs.valid].any() and not error.any()


def passing_records():
    return [dict(stratum=key, root=root, mse_pot=.0001, zero_mse_pot=.01,
                 bias_pot=(-.01 if root == 0 else .01),
                 bias_pot_by_seat=([-.01, .01] if root == 0 else [.01, -.01]),
                 policy_mse=.001 if key.startswith('decision') else None, supported=True)
            for key in training.STRATA for root in (0, 1)]


def test_validation_uses_independent_public_roots_for_bias_uncertainty():
    report = training.validation_metrics(passing_records(),
                                         training.RebelTrainingConfig(validation_roots_per_stratum=2))
    assert report['passed']
    for result in report['strata'].values():
        assert result['roots'] == 2
        assert result['bias_95_upper_pot'] == pytest.approx(.0196)
        assert result['rmse_pot'] == pytest.approx(.01)
        assert result['relative_rmse'] == pytest.approx(.1)
        assert result['bias_95_upper_pot_by_seat'] == pytest.approx([.0196, .0196])


def test_teacher_gate_does_not_cancel_opposite_seat_biases():
    records = passing_records()
    for row in records:
        row.update(bias_pot=0., bias_pot_by_seat=[.03, -.03], mse_pot=.0009)
    report = training.validation_metrics(records, training.RebelTrainingConfig(validation_roots_per_stratum=2))
    assert report['passed'] is False
    assert all(row['bias_95_upper_pot'] == pytest.approx(.03) for row in report['strata'].values())


def test_rollout_gate_does_not_cancel_opposite_seat_biases(monkeypatch):
    pbs = PBS.from_state(position(), np.ones((2, len(HANDS))))
    class BiasedModel:
        def values(self, pbs):
            return np.tile([[.1], [-.1]], (1, len(HANDS))) * training._scale(pbs)
    monkeypatch.setattr(training, '_rollout', lambda *a, **kw: (0., 1, 0))
    roots = {key: [pbs, pbs] for key in training.STRATA}
    report = training.validate_rollouts(load_hunl_game(), BiasedModel(), Uniform(), roots,
        training.RebelTrainingConfig(validation_roots_per_stratum=2, rollout_repeats=2), float('inf'))
    assert report['passed'] is False
    for row in report['strata'].values():
        assert row['noise_adjusted_rmse_pot'] == pytest.approx(.1)
        assert row['bias_95_upper_pot_by_seat'] == pytest.approx([.1, .1])
        assert row['bias_95_upper_pot'] == pytest.approx(.1)


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'nan', 'no_policy', 'no_seat_bias', 'extra'])
def test_validation_rejects_incomplete_or_invalid_evidence(change):
    records = passing_records()
    if change == 'missing':
        records.pop()
    elif change == 'duplicate':
        records[1]['root'] = 0
    elif change == 'nan':
        records[0]['mse_pot'] = float('nan')
    elif change == 'no_policy':
        for row in records:
            if row['stratum'].startswith('decision'):
                row['policy_mse'] = None
    elif change == 'no_seat_bias':
        records[0].pop('bias_pot_by_seat')
    else:
        records.append(dict(records[0], stratum='not_a_real_stratum'))
    report = training.validation_metrics(records, training.RebelTrainingConfig(validation_roots_per_stratum=2))
    assert report['passed'] is False


def artifact_fixture(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    blueprint, digest = pin_fixture(tmp_path, monkeypatch)
    directory = tmp_path / 'artifacts'
    ReBeLBeliefModel(hidden_size=8, hand_hidden=8, seed=1).save(directory / 'model')
    files = {str(p.relative_to(directory)): training._hash(p) for p in directory.rglob('*') if p.is_file()}
    manifest = dict(revision=training.TRAINING_REVISION, quality_gate_passed=True,
                    blueprint_sha256=digest, files=files, support={})
    (directory / 'manifest.json').write_text(json.dumps(manifest))
    return directory, blueprint, manifest


def test_validated_artifact_requires_literal_gate_and_pinned_bytes(tmp_path, monkeypatch):
    directory, blueprint, manifest = artifact_fixture(tmp_path, monkeypatch)
    assert isinstance(training.load_validated_artifacts(directory, blueprint), training.ValidatedBeliefEvaluator)
    for gate in (False, 'true', 1, None):
        (directory / 'manifest.json').write_text(json.dumps(dict(manifest, quality_gate_passed=gate)))
        with pytest.raises(ValueError, match='Unvalidated'):
            training.load_validated_artifacts(directory, blueprint)
    (directory / 'manifest.json').write_text(json.dumps(manifest))
    blueprint.checkpoint_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='wrong-blueprint'):
        training.load_validated_artifacts(directory, blueprint)


@pytest.mark.parametrize('mutation', ['tamper', 'extra_file', 'symlink', 'unsafe_manifest'])
def test_validated_artifacts_reject_tampering_and_unlisted_files(tmp_path, monkeypatch, mutation):
    directory, blueprint, manifest = artifact_fixture(tmp_path, monkeypatch)
    if mutation == 'tamper':
        with (directory / 'model/arrays.npz').open('ab') as handle:
            handle.write(b'changed')
    elif mutation == 'extra_file':
        (directory / 'unlisted.json').write_text('{}')
    elif mutation == 'symlink':
        source = directory / 'model/arrays.npz'
        target = tmp_path / 'external.npz'
        source.rename(target)
        source.symlink_to(target)
    else:
        manifest['files']['../external.npz'] = '0' * 64
        (directory / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='artifact|manifest'):
        training.load_validated_artifacts(directory, blueprint)


def test_expired_training_publishes_failure_and_never_accepts_artifacts(tmp_path, monkeypatch):
    blueprint, digest = pin_fixture(tmp_path, monkeypatch)
    seen = []
    output = tmp_path / 'training'
    report = training.train_rebel(load_hunl_game(), blueprint, output,
                                 deadline=time.monotonic() - 1., progress=lambda r: seen.append(copy.deepcopy(r)))
    assert report['status'] == 'INCOMPLETE_TRAINING_TIME_LIMIT'
    assert report['quality_gate']['passed'] is False
    assert report['blueprint_sha256'] == digest
    assert seen[-1] == json.loads((output / 'training_report.json').read_text())
    assert not (output / 'artifacts').exists()
    assert training._hash(blueprint.checkpoint_path) == digest


def test_descendant_and_selfplay_targets_cannot_leak_heldout_flops_or_preflop_histories():
    reach = np.ones((2, len(HANDS)))
    preflop = PBS.from_state(position(), reach)
    other_preflop_state = position()
    other_preflop_state.apply_native_action(333)
    other_preflop = PBS.from_state(other_preflop_state, reach)
    heldout_flop = PBS.from_state(position((8, 21, 38)), reach)
    heldout_river = PBS.from_state(position((38, 8, 21, 43, 48)), reach)
    unrelated = PBS.from_state(position((9, 22, 39)), reach)
    targets = [BeliefTarget(pbs, np.zeros((2, len(HANDS))))
               for pbs in (preflop, other_preflop, heldout_flop, heldout_river, unrelated)]
    retained = training.exclude_heldout_targets(targets, {(21, 8, 38)}, {preflop.public_history})
    assert len(retained) == 2
    assert retained[0] is targets[1] and retained[1] is targets[4]


def test_tiny_real_curriculum_fails_closed_on_heldout_teacher_timeout(tmp_path, monkeypatch):
    """Run real solving, fitting and self-play; inject only validation expiry."""
    torch.set_num_threads(1)
    game = load_hunl_game()
    blueprint, digest = pin_fixture(tmp_path, monkeypatch)
    def public_roots(board, amount):
        state = position()
        reach = np.ones((2, len(HANDS)))
        rows = {}
        state.apply_native_action(amount)
        rows['decision_0'] = PBS.from_state(state, reach)
        state.apply_native_action(1)
        rows['chance_0'] = PBS.from_state(state, reach)
        for size, chunk in ((3, board[:3]), (4, board[3:4]), (5, board[4:5])):
            for card in chunk:
                state.apply_native_action(card)
            rows[f'decision_{size}'] = PBS.from_state(state, reach)
            if size < 5:
                state.apply_native_action(1)
                state.apply_native_action(1)
                rows[f'chance_{size}'] = PBS.from_state(state, reach)
        return rows
    fitted = public_roots((8, 21, 38, 43, 48), 19990)
    heldout = [public_roots((9, 22, 39, 44, 49), 19980),
               public_roots((10, 23, 40, 45, 50), 19970)]
    def roots(_game, _blueprint, count, rng, **kwargs):
        if count == 1:
            return {key: [fitted[key]] for key in training.STRATA}
        assert count == 2 and kwargs['forbidden_flops'] and kwargs['forbidden_preflop_histories']
        return {key: [root[key] for root in heldout] for key in training.STRATA}
    monkeypatch.setattr(training, 'reachable_roots', roots)
    solve = training._solve_target
    expired = []
    def teacher(game, pbs, *args, **kwargs):
        if pbs.public_history == heldout[0]['decision_0'].public_history:
            expired.append(pbs)
            raise SearchBudgetExpired()
        return solve(game, pbs, *args, **kwargs)
    monkeypatch.setattr(training, '_solve_target', teacher)
    config = training.RebelTrainingConfig(
        roots_per_street=1, validation_roots_per_stratum=2,
        teacher_iterations=2, teacher_min_iterations=1, teacher_seconds=30.,
        turn_teacher_seconds=30., turn_export_reserve_seconds=5.,
        turn_teacher_iterations=2, turn_teacher_min_iterations=1,
        chance_samples=1, validation_chance_samples=1, all_in_samples=1,
        selfplay_generations=1, selfplay_hands=1, solver_iterations=2,
        solver_min_iterations=1, solver_seconds=5., max_raises=1, max_nodes=1024,
        threads=1, epochs=1, hidden_size=8, batch_size=1,
        rollout_probes_per_root=2, rollout_repeats=2,
        rollout_iterations=2, rollout_min_iterations=1, rollout_seconds=2.)
    output = tmp_path / 'tiny-curriculum'
    report = training.train_rebel(game, blueprint, output, config, deadline=time.monotonic() + 90.)
    stages = [json.loads(row)['stage'] for row in (output / 'curriculum_report.jsonl').read_text().splitlines()]
    assert stages == ['terminal_late', 'late_boundaries', 'flop', 'preflop_boundaries', 'preflop', 'selfplay_0']
    assert report['generations'][0]['completed_hands'] == 1
    assert report['training_targets'] > 7
    assert len(expired) == 1 and report['status'] == 'QUALITY_GATE_FAILED'
    assert report['phase'] == 'independent_teacher_validation'
    assert report['reason'] == 'Individual teacher budget expired before valid target finalization'
    assert report['quality_gate']['passed'] is False
    assert not (output / 'artifacts').exists()
    assert training._hash(blueprint.checkpoint_path) == digest
