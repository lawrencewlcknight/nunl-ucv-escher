"""The diagnostic changes only turn mixing after the existing admission checks."""
from dataclasses import asdict

import pytest

from hunl_escher.card_parallel_weight_search import ARMS, CardParallelWeightConfig, CardParallelWeightPolicy
from hunl_escher.modicum import HAND_INDEX
from test_card_parallel_search import Uniform, fake_backend, position


@pytest.mark.parametrize('rounds', [64, 128, 448, 512])
def test_arms_share_backend_inputs_but_mix_every_hand_and_omitted_action(monkeypatch, rounds):
    state, policies, options = position(2), {}, []
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, rounds)
    for arm in ARMS:
        policy = CardParallelWeightPolicy(state.get_game(), Uniform(), CardParallelWeightConfig(turn_weighting=arm))
        try:
            actual = policy.action_probabilities_from_view(view)
            weight = rounds/(rounds+64.) if arm == 'sweep_dependent' else .875
            prior = Uniform().action_probabilities_from_view(view)
            assert policy.last_rows
            for hand, row in policy.last_rows.items():
                assert set(row) == set(prior)
                for action, value in row.items():
                    assert value == pytest.approx((1-weight)*prior[action] + (weight if action == max(prior) else 0.))
                    assert policy.beliefs.likelihood(view, view.native_actions[action])[hand] == pytest.approx(value)
            assert actual == policy.last_rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
            assert policy.last_deployed_search_mixture == pytest.approx(weight)
            assert policy.last_turn_deployed_mixture == pytest.approx(weight)
            assert policy.diagnostics()['card_parallel_turn_deployed_mixture_sum'] == pytest.approx(weight)
            assert policy.diagnostics()['card_parallel_turn_searched_decisions'] == 1
            options.append({k: v for k, v in backend.instances[-1].kwargs.items()
                            if k not in ('deadline', 'shared_cache')})
            policies[arm] = actual
        finally:
            policy.close()
    assert options[0] == options[1]
    assert options[0]['threads'] == 16
    assert options[0]['card_workers'] == 4
    assert options[0]['batch_size'] == 48
    assert (policies['sweep_dependent'] == policies['fixed']) == (rounds == 448)


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('street', [0, 1, 3])
def test_early_p368_and_fixed_river_are_identical_between_arms(monkeypatch, arm, street):
    state = position(street)
    view = state.decision_view()
    if street == 3:
        fake_backend(monkeypatch, view, 128)
    policy = CardParallelWeightPolicy(state.get_game(), Uniform(), CardParallelWeightConfig(turn_weighting=arm))
    if street < 2:
        monkeypatch.setattr(policy, '_make_range_search', lambda *a, **kw: pytest.fail('early search'))
    actual = policy.action_probabilities_from_view(view)
    assert actual == (Uniform().action_probabilities_from_view(view) if street < 2
                      else {a: float(a == max(actual)) for a in actual})
    assert policy.last_deployed_search_mixture == (0. if street < 2 else 1.)
    policy.close()


@pytest.mark.parametrize('arm', ARMS)
def test_63_sweeps_never_admit_either_weight(monkeypatch, arm):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view, 63)
    policy = CardParallelWeightPolicy(state.get_game(), Uniform(), CardParallelWeightConfig(turn_weighting=arm))
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    assert policy.last_deployed_search_mixture == 0
    assert policy.diagnostics()['card_parallel_turn_deployed_mixture_sum'] == 0
    assert policy.diagnostics()['card_parallel_turn_fallback_decisions'] == 1
    policy.close()


@pytest.mark.parametrize('arm', ARMS)
def test_finalization_at_inclusive_deadline_recommits_actual_fallback(monkeypatch, arm):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view, 128)
    policy = CardParallelWeightPolicy(state.get_game(), Uniform(), CardParallelWeightConfig(turn_weighting=arm))
    clock = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: clock[0])
    commit = policy.beliefs.commit_rows
    def delayed_commit(view, rows, actual):
        commit(view, rows, actual)
        if rows is not None:
            clock[0] = 160.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', delayed_commit)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert policy.last_deployed_search_mixture == 0
    assert policy.last_turn_deployed_mixture == 0
    assert policy.diagnostics()['card_parallel_turn_deployed_mixture_sum'] == 0
    assert policy.diagnostics()['stop_finalization_time_limit'] == 1
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, probability in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    policy.close()


def test_arm_dataclasses_differ_only_in_turn_weighting():
    a, b = [asdict(CardParallelWeightConfig(turn_weighting=arm)) for arm in ARMS]
    assert a.pop('turn_weighting') == 'sweep_dependent'
    assert b.pop('turn_weighting') == 'fixed'
    assert a == b
    assert a['late_iterations'] == 1048576
    assert a['late_prior_iterations'] == 64
    assert a['max_decision_seconds'] == 60


@pytest.mark.parametrize('changes', [dict(turn_weighting='adaptive'), dict(fixed_turn_mixture=.8),
    dict(fixed_river_mixture=.875), dict(late_prior_iterations=32), dict(early_search_enabled=True)])
def test_diagnostic_contract_rejects_other_policy_changes(changes):
    with pytest.raises(ValueError):
        CardParallelWeightConfig(**changes)
