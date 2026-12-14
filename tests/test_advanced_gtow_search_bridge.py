"""Real late-street solving through the offline GTO Wizard wire contract.

The checkpoint is small and synthetic; search, ranges, action sampling, the GTO
client and chip conversion are production code. Solver iterations/tree size are
reduced explicitly, while its 60s/75s deadline contract is retained.
"""
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest

from hunl_escher.advanced_search import DEADLINE_FINALIZATION_REVISION
from hunl_escher.advanced_slumbot import AdvancedSearchAgent, search_configuration
from hunl_escher.api import GTOWizardClient
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.offline import synthetic_payloads
from hunl_escher.remote import parse_gtow
from test_policy_sampling_experiment import frozen_source


class _SelectedAction:
    """Select a positive-mass action deterministically to reach both late streets."""
    def __init__(self):
        self.index = 1
        self.last = None

    def choice(self, indices, *, p):
        self.last = dict(zip(indices, p))
        assert all(np.isfinite(value) and value >= 0 for value in p)
        assert sum(p) == pytest.approx(1.)
        assert self.last[self.index] > 0
        return self.index


class _GTOWireServer:
    """Apply GTO request bodies to an independent, fully dealt local game."""
    def __init__(self, hero):
        self.hero = hero
        self.state = load_hunl_game().new_initial_state()
        self.cards = iter((48, 49, 0, 1, 12, 17, 22, 27, 32))
        self.requests = []
        self.opponent_raised = set()

    def _advance(self):
        while not self.state.is_terminal():
            if self.state.is_chance_node():
                self.state.apply_native_action(next(self.cards))
            elif self.state.current_player() != self.hero:
                view = self.state.decision_view()
                if view.street in (0, 1) and view.street not in self.opponent_raised:
                    # Both are legal exact amounts absent from the blueprint menu.
                    amount = (275, 137)[view.street]
                    native = amount + view.contributions[view.player] - view.street_contributions[view.player]
                    assert native not in view.native_actions
                    self.opponent_raised.add(view.street)
                    self.state.apply_street_raise_to(amount)
                else:
                    self.state.apply_native_action(1)
            else:
                break

    def payload(self):
        _, payload = synthetic_payloads(self.state, self.hero, hand_id=41)
        for seat, player in enumerate(payload['game_state']['players']):
            player['name'] = 'ucv-escher' if seat == self.hero else 'GTO Wizard'
        return payload

    def request(self, method, path, body=None):
        self.requests.append((method, path, deepcopy(body)))
        assert method == 'POST'
        if path == '/hands':
            assert len(self.requests) == 1
            assert body == {'game_name': 'HUNL 200BB'}
        else:
            assert path == '/hands/41/act'
            view = self.state.decision_view()
            assert view.player == self.hero
            if body['action'] == 'b':
                self.state.apply_street_raise_to(body['amount'])
            else:
                assert body == {'action': 'c' if view.to_call else 'k'}
                self.state.apply_native_action(1)
        self._advance()
        return self.payload()


@pytest.mark.parametrize('hero', [0, 1])
@pytest.mark.parametrize('street', [2, 3])
def test_real_search_gtow_bridge_preserves_ranges_history_and_exact_chips(
        frozen_source, hero, street):
    _, checkpoint = frozen_source
    agent = AdvancedSearchAgent(checkpoint=checkpoint, seed=9107,
                               search_seconds=60., decision_limit_seconds=75.)
    assert asdict(agent.policy.config) == search_configuration(60.)
    assert DEADLINE_FINALIZATION_REVISION == 2
    assert agent.policy.config.max_decision_seconds == 60.
    assert not agent.policy.config.early_search_enabled
    # Keep production turn maturity thresholds: these short turn solves must
    # fall back explicitly; the genuine river solve must pass its certificate.
    agent.policy.config = replace(agent.policy.config, late_iterations=80,
                                  late_min_iterations=32, late_max_raises=1)
    selector = _SelectedAction()
    agent.rng = selector
    server = _GTOWireServer(hero)
    client = GTOWizardClient(action_menu=agent.action_menu, transport=server)
    agent.reset_hand()
    remote = client.new_hand()
    while remote.view.street < street:
        assert agent.choose(remote.view) == 1
        remote = client.act(1)

    assert remote.hero == hero and remote.view.street == street
    assert remote.view == server.state.decision_view()
    assert remote.view.contributions == (412, 412)
    assert 'b275' in remote.history and 'b137' in remote.history
    assert not remote.terminal

    # Malicious/unexpected revealed opponent cards cannot affect the observation
    # consumed by the real search. In particular they never become range truth.
    concealed = server.payload()
    revealed = deepcopy(concealed)
    revealed['game_state']['players'][1 - hero]['hole_cards'] = 'KsKh'
    assert parse_gtow(revealed).view == parse_gtow(concealed).view == remote.view

    before = agent.diagnostics()
    selector.index = agent.action_menu.index('half_pot')
    index = agent.choose(remote.view)
    stats = agent.diagnostics()
    assert index == selector.index and remote.view.legal_mask[index]
    assert stats['opponent_off_menu_likelihood_events'] >= 2
    assert stats.get('late_stop_structural_limit', 0) == 0
    assert stats.get('stop_finalization_time_limit', 0) == 0
    if street == 3:
        assert stats['street_3_searched'] == 1
        assert stats['searched_decisions'] - before.get('searched_decisions', 0) == 1
        assert stats['river_certificate_count'] == 1
        assert agent.policy.last_rows is not None
    else:
        assert stats['late_rejected_iterations'] >= 1
        assert stats.get('street_2_searched', 0) == 0

    rebuilt, reach = agent.policy.beliefs.at(remote.view)
    assert rebuilt._public_history == remote.view.public_history == server.state._public_history
    assert rebuilt.decision_view().contributions == (412, 412)
    blocked = np.isin(HAND_ARRAY, remote.board).any(axis=1)
    assert np.all(np.isfinite(reach)) and np.all(reach >= 0)
    assert np.all(reach.sum(axis=1) > 0) and np.all(reach[:, blocked] == 0)
    actual = HAND_INDEX[tuple(sorted(remote.hole))]
    committed = agent.policy.beliefs.committed_policies[public_context(remote.view)]
    assert dict(committed[HANDS[actual]]) == pytest.approx(selector.last)
    if street == 3:
        assert len(committed) == 1081
        assert dict(committed[HANDS[actual]]) == agent.policy.last_rows[actual]

    # The actual HTTP-body producer must emit current-street chips, not the
    # larger total-hand native raise amount that the search uses internally.
    native = remote.view.native_actions[index]
    previous_streets = remote.view.contributions[hero] - remote.view.street_contributions[hero]
    assert previous_streets == 412
    client.act(index)
    assert server.requests[-1] == ('POST', '/hands/41/act',
                                  {'action': 'b', 'amount': native - previous_streets})
    assert client.current.hand_id == 41
    assert client.current.history[:len(remote.history)] == remote.history
    assert f'b{native - previous_streets}' in client.current.history[len(remote.history):]
    assert agent.decision_timing()['returned_count'] == agent.decision_timing()['count']
    assert agent.decision_timing()['over_limit_count'] == 0
