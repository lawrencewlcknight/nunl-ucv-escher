"""Offline production-contract checks for the private P368 search benchmark."""
from dataclasses import asdict, replace
import json
import shutil
from types import SimpleNamespace

import pytest

from hunl_escher import advanced_slumbot as advanced
from hunl_escher import p128_benchmark as benchmark
from hunl_escher.advanced_search import AdvancedSearchConfig
from hunl_escher.api import AmbiguousOutcome, SlumbotClient
from hunl_escher.checkpointing import sha256_file
from hunl_escher.game import load_hunl_game
from test_policy_sampling_experiment import frozen_source
from test_remote import MockServer


@pytest.fixture
def policy(frozen_source, tmp_path):
    _, source = frozen_source
    root = tmp_path / 'p368'
    root.mkdir()
    shutil.copyfile(source, root / 'P368.pkl')
    marker = dict(label='P368', sha256=sha256_file(source), outer_iteration=10,
                  active_seconds=100)
    (root / 'P368.json').write_text(json.dumps(marker))
    (root / 'continuation.json').write_text(json.dumps(dict(
        status='TRAINING_COMPLETE', final_recovery_verified=True, smoke=True,
        checkpoints={'P368': marker})))
    return root


@pytest.fixture
def cheap_search(monkeypatch):
    """Use the real loaded policy and adapter with a test-only tiny solve budget."""
    agents = []
    original_init = advanced.AdvancedSearchAgent.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        assert asdict(self.policy.config) == advanced.search_configuration()
        self.policy.config = replace(self.policy.config, max_decision_seconds=.000001)
        agents.append(self)

    monkeypatch.setattr(advanced.AdvancedSearchAgent, '__init__', initialize)
    return agents


def factory(server):
    return lambda provider, menu: SlumbotClient(action_menu=menu, transport=server)


def read_results(output):
    return [json.loads(line) for line in (output / 'hand_results.jsonl').read_text().splitlines()]


def test_offline_smoke_preserves_frozen_design_and_compact_results(
        policy, cheap_search, tmp_path, monkeypatch):
    monkeypatch.setenv('SLUMBOT_USERNAME', 'UNUSED_PRIVATE_USERNAME')
    monkeypatch.setenv('SLUMBOT_PASSWORD', 'UNUSED_PRIVATE_PASSWORD')
    monkeypatch.setenv('GTO_WIZARD_API_KEY', 'UNUSED_PRIVATE_KEY')
    server = MockServer('slumbot')
    output = tmp_path / 'benchmark'
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))

    assert report['status'] == 'COMPLETE'
    assert report['policy'] == 'P368'
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 8
    assert report['completed_pilot_hands'] == 0
    assert report['total_hand_cap'] == 8
    assert report['max_seconds'] == 96 * 3600
    assert report['seed'] == 3687901 and report['main_action_seed'] == 3687902
    assert report['search_config'] == advanced.search_configuration()
    assert report['search_config']['seed'] == 20261206
    assert report['search_config']['max_decision_seconds'] == 30
    assert report['decision_limit_seconds'] == 45
    assert report['decision_finish_reserve_seconds'] == 15
    assert not report['search_config']['early_search_enabled']
    assert report['primary_metric'] == 'raw_bb'
    assert report['private_slumbot_session'] and report['concurrent_hands'] == 1
    assert report['automatic_retries'] == 0
    assert report['estimate']['confidence'] == .95
    assert report['estimate']['observations'] == [8]
    assert report['estimate']['full_fixed_sample']
    assert not report['estimate']['confirmatory']
    assert report['estimate'] == report['raw_estimate']
    assert not report['opponent_version_verified']
    assert not (output / 'pilot_precision.json').exists()
    assert not any('login' in path for _, path, _ in server.requests)

    rows = read_results(output)
    assert len(rows) == 8 and [r['ordinal'] for r in rows] == list(range(8))
    assert len({r['hand_id'] for r in rows}) == 8
    assert report['raw']['main'] == [r['raw_bb'] for r in rows]
    assert report['total_winnings_bb'] == sum(r['raw_bb'] for r in rows)
    assert report['search_diagnostics'] == cheap_search[0].diagnostics()
    timings = [json.loads(line) for line in (output / 'decision_times.jsonl').read_text().splitlines()]
    assert report['decision_timing'] == cheap_search[0].decision_timing()
    assert report['completed_decision_timing'] == report['decision_timing']
    assert report['decision_timing']['count'] == len(timings)
    assert len(timings) == len([r for r in server.requests if r[1].endswith('/act')])
    assert sum(r['decision_timing']['count'] for r in rows) == len(timings)
    assert all(r['outcome'] == 'returned' and not r['over_limit'] for r in timings)
    assert all(r['elapsed_seconds'] >= 0 and r['street'] in (0, 1, 2, 3) for r in timings)
    timing_text = (output / 'decision_times.jsonl').read_text()
    assert not any(secret in timing_text for secret in
                   ('SECRET_TOKEN', 'UNUSED_PRIVATE', 'hole_cards', 'board_cards', 'public_history'))
    assert sum(r['search_diagnostics']['decisions'] for r in rows) == report['search_diagnostics']['decisions']
    for row in rows:
        assert set(row) == {'event', 'time_unix', 'ordinal', 'hand_id', 'hero',
                            'raw_bb', 'wall_seconds', 'search_diagnostics', 'decision_timing'}
        assert row['hero'] in (0, 1) and row['wall_seconds'] >= 0
    serialized = (output / 'hand_results.jsonl').read_text()
    for forbidden in ('SECRET_TOKEN', 'UNUSED_PRIVATE', 'hole_cards', 'board_cards', 'public_history'):
        assert forbidden not in serialized
    assert json.loads((output / 'report.json').read_text()) == report
    assert (output / 'hands.jsonl').is_file()
    design = (output / 'design.json').read_bytes()
    with pytest.raises(FileExistsError):
        advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert (output / 'design.json').read_bytes() == design
    assert server.number == 8


def test_production_completes_exactly_8000_fresh_hands_and_resets_identical_observations(
        tmp_path, monkeypatch):
    class Client:
        provider = 'slumbot'
        transport = SimpleNamespace(request=lambda *args, **kwargs: None)

        def __init__(self):
            self.calls = 0

        def new_hand(self):
            self.calls += 1
            self.current = SimpleNamespace(hand_id=self.calls, hero=0)

    class Agent:
        checkpoint_hash = 'verified-test-policy'
        action_menu = ('fold', 'call')

        def __init__(self, **kwargs):
            self.resets = self.decisions = 0
            self.used = True

        def reset_hand(self):
            self.resets += 1
            self.used = False

        def choose(self, view):
            assert not self.used, 'Identical consecutive observations still require a hand reset'
            self.used = True
            self.decisions += 1
            return 1

        def diagnostics(self):
            return {'decisions': self.decisions}

        def decision_timing(self):
            timing = advanced.empty_decision_timing()
            timing.update(count=self.decisions, returned_count=self.decisions)
            if self.decisions:
                timing.update(mean_seconds=0., median_seconds=0., min_seconds=0., max_seconds=0.)
            return timing

        def hand_decision_timing(self):
            timing = self.decision_timing()
            timing.update(count=int(self.used), returned_count=int(self.used))
            return timing

    journals = {}

    class Journal:
        def __init__(self, path):
            self.rows = journals.setdefault(path.name, [])

        def write(self, event, **data):
            self.rows.append(dict(event=event, **data))

        def close(self):
            pass

    client, agent = Client(), Agent()
    # Production counting runs the actual loop; file persistence has a separate
    # real smoke check, avoiding 8,000 quadratic-size report writes here.
    monkeypatch.setattr(benchmark, 'verified_candidate', lambda *a, **k:
                        ({}, {'policy_sha256': agent.checkpoint_hash}))
    monkeypatch.setattr(advanced, 'AdvancedSearchAgent', lambda **kwargs: agent)
    monkeypatch.setattr(benchmark, 'Journal', Journal)
    monkeypatch.setattr(benchmark, 'write_json', lambda *args: None)
    identical_view = SimpleNamespace(player=0, hole_cards=(48, 49), public_history=())

    def complete(client, agent, journal, phase, label, ordinal):
        assert phase == 'main' and label == 'P368'
        assert agent.resets == ordinal + 1
        client.new_hand()
        agent.choose(identical_view)
        return (.5 if ordinal % 2 else -.5,) * 2

    monkeypatch.setattr(benchmark, 'collect_hand', complete)
    report = advanced.run_benchmark(tmp_path, tmp_path / 'full', client_factory=lambda *args: client)
    assert report['status'] == 'COMPLETE'
    assert report['fresh_hand_attempts'] == client.calls == agent.resets == agent.decisions == 8000
    assert report['completed_confirmation_hands'] == report['total_hand_cap'] == 8000
    assert report['completed_pilot_hands'] == 0
    assert not report['unresolved_hand_attempt']
    assert report['estimate']['observations'] == [8000]
    assert report['estimate']['full_fixed_sample']
    assert report['search_diagnostics'] == {'decisions': 8000}
    rows = journals['hand_results.jsonl']
    assert len(rows) == 8000
    assert all(row['search_diagnostics'] == {'decisions': 1} for row in rows)


def test_explicit_agent_reset_clears_beliefs_even_when_cards_and_history_repeat(policy, cheap_search):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / 'P368.pkl')
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_action(card)
    view = state.decision_view()
    agent.choose(view)
    previous = agent.policy.beliefs
    assert previous.committed_policies
    rng_state = agent.rng.bit_generator.state
    agent.reset_hand()
    assert agent.policy.beliefs is not previous
    assert not agent.policy.beliefs.committed_policies
    assert agent.rng.bit_generator.state == rng_state
    agent.choose(view)
    assert agent.diagnostics()['decisions'] == 2


@pytest.mark.parametrize('failed_path', ['/new_hand', '/act'])
def test_ambiguous_post_preserves_partial_sample_and_diagnostics_without_replacement(
        policy, cheap_search, tmp_path, failed_path):
    class FailOnThirdHand(MockServer):
        def request(self, method, path, body=None):
            fail = (path.endswith(failed_path) and
                    self.number == (2 if failed_path == '/new_hand' else 3))
            result = super().request(method, path, body)
            if fail:
                raise AmbiguousOutcome('simulated lost response after mutation')
            return result

    server = FailOnThirdHand('slumbot')
    output = tmp_path / 'partial'
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert report['status'] == 'INCOMPLETE_PROVIDER_ERROR'
    assert report['completed_confirmation_hands'] == 2
    assert report['fresh_hand_attempts'] == server.number == 3
    assert report['unresolved_hand_attempt']
    assert report['incomplete_sample_warning']
    assert report['estimate']['observations'] == [2]
    assert not report['estimate']['full_fixed_sample']
    assert len([r for r in server.requests if r[1].endswith('/new_hand')]) == 3
    assert server.requests[-1][1].endswith(failed_path)
    rows = read_results(output)
    assert len(rows) == 2
    diagnostics = report['search_diagnostics']
    assert diagnostics == cheap_search[0].diagnostics()
    assert diagnostics['decisions'] == len([r for r in server.requests if r[1].endswith('/act')])
    completed_decisions = sum(r['search_diagnostics']['decisions'] for r in rows)
    assert diagnostics['decisions'] == completed_decisions + (failed_path == '/act')
    assert report['decision_timing']['count'] == diagnostics['decisions']
    assert report['completed_decision_timing']['count'] == completed_decisions
    assert report['decision_timing'] == cheap_search[0].decision_timing()
    assert json.loads((output / 'report.json').read_text()) == report


@pytest.mark.parametrize('fail_final_hand', [False, True])
def test_reservation_is_persisted_before_post_and_diagnostic_samples_stay_separate(
        policy, cheap_search, tmp_path, fail_final_hand):
    output = tmp_path / 'reserved'
    reservations = []

    class ObserveReservations(MockServer):
        def request(self, method, path, body=None):
            if path.endswith('/new_hand'):
                saved = json.loads((output / 'report.json').read_text())
                rows = read_results(output)
                assert saved['fresh_hand_attempts'] == self.number + 1
                assert saved['unresolved_hand_attempt'] is True
                assert saved['completed_confirmation_hands'] == self.number == len(rows)
                completed_decisions = sum(r['search_diagnostics']['decisions'] for r in rows)
                assert saved.get('completed_search_diagnostics', {}).get('decisions', 0) == completed_decisions
                reservations.append(saved)
            result = super().request(method, path, body)
            if fail_final_hand and self.number == 8 and path.endswith('/act'):
                raise AmbiguousOutcome('simulated lost final action response')
            return result

    server = ObserveReservations('slumbot')
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert len(reservations) == report['fresh_hand_attempts'] == 8
    assert [r['fresh_hand_attempts'] for r in reservations] == list(range(1, 9))
    assert report['status'] == ('INCOMPLETE_PROVIDER_ERROR' if fail_final_hand else 'COMPLETE')
    assert report['unresolved_hand_attempt'] is fail_final_hand
    assert report['completed_confirmation_hands'] == (7 if fail_final_hand else 8)
    assert report['search_diagnostics_scope'] == 'all attempted decisions, including any unresolved final hand'
    assert report['completed_search_diagnostics_scope'] == 'completed hands only; same sample as hand_results.jsonl'
    rows = read_results(output)
    assert len(rows) == report['completed_confirmation_hands']
    completed_decisions = sum(r['search_diagnostics']['decisions'] for r in rows)
    assert report['completed_search_diagnostics']['decisions'] == completed_decisions
    assert report['search_diagnostics']['decisions'] == completed_decisions + int(fail_final_hand)
    assert report['search_diagnostics'] == cheap_search[0].diagnostics()
    if not fail_final_hand:
        assert report['completed_search_diagnostics'] == report['search_diagnostics']
    assert json.loads((output / 'report.json').read_text()) == report


@pytest.mark.parametrize('expired_before_search', [False, True])
def test_agent_deadline_checks_both_sides_of_search(policy, cheap_search, monkeypatch,
                                                expired_before_search):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / 'P368.pkl', deadline=1.)
    clock, calls = [2. if expired_before_search else 0.], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])

    def slow(view):
        calls.append(view)
        clock[0] = 2.
        return {1: 1.}

    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', slow)
    with pytest.raises(TimeoutError):
        agent.choose(SimpleNamespace(legal_mask=(True, True)))
    assert len(calls) == (0 if expired_before_search else 1)


@pytest.mark.parametrize('failure', [TimeoutError, RuntimeError])
def test_incomplete_search_saves_diagnostics_without_sending_an_action(
        policy, cheap_search, tmp_path, monkeypatch, failure):
    original_choose = advanced.AdvancedSearchAgent.choose

    def failed_choose(self, view):
        original_choose(self, view)
        raise failure('simulated search interruption')

    monkeypatch.setattr(advanced.AdvancedSearchAgent, 'choose', failed_choose)
    server = MockServer('slumbot')
    output = tmp_path / 'failed-search'
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert report['status'] == ('INCOMPLETE_TIME_LIMIT' if failure is TimeoutError else 'EVALUATION_ERROR')
    assert report['completed_confirmation_hands'] == 0
    assert report['fresh_hand_attempts'] == 1 and report['unresolved_hand_attempt']
    assert report['estimate'] is None
    assert report['search_diagnostics']['decisions'] == 1
    assert report['completed_search_diagnostics'] == {}
    assert report['search_diagnostics'] == cheap_search[0].diagnostics()
    assert not any(path.endswith('/act') for _, path, _ in server.requests)
    assert read_results(output) == []
    assert json.loads((output / 'report.json').read_text()) == report


@pytest.mark.parametrize('smoke', [False, True])
def test_provenance_mismatch_fails_before_client_creation(policy, tmp_path, smoke):
    if smoke:
        (policy / 'P368.pkl').write_bytes(b'corrupt')
        reason = 'Policy hash'
    else:
        manifest = json.loads((policy / 'continuation.json').read_text())
        manifest['smoke'] = False
        (policy / 'continuation.json').write_text(json.dumps(manifest))
        reason = 'pinned production P368'

    def must_not_connect(*args):
        pytest.fail('Provenance rejection must precede client creation')

    output = tmp_path / 'rejected'
    with pytest.raises(ValueError, match=reason):
        advanced.run_benchmark(policy, output, smoke=smoke, client_factory=must_not_connect)
    assert not output.exists()


@pytest.mark.parametrize('provider,hours', [('gtow', 368), ('slumbot', 128), ('slumbot', 200)])
def test_advanced_mode_rejects_wrong_policy_or_provider_before_reading_artifacts(
        tmp_path, provider, hours):
    with pytest.raises(ValueError, match='P368 Slumbot'):
        benchmark.run_benchmark(tmp_path / 'missing', tmp_path / 'result',
                                provider=provider, policy_hours=hours, advanced_search=True)


def test_smoke_requires_an_offline_client_before_any_network_access(policy, tmp_path):
    with pytest.raises(ValueError, match='injected offline'):
        advanced.run_benchmark(policy, tmp_path / 'result', smoke=True)


def test_production_client_ignores_credentials_and_never_logs_in(monkeypatch):
    monkeypatch.setenv('SLUMBOT_USERNAME', 'UNUSED_PRIVATE_USERNAME')
    monkeypatch.setenv('SLUMBOT_PASSWORD', 'UNUSED_PRIVATE_PASSWORD')

    def must_not_login(*args, **kwargs):
        pytest.fail('Anonymous benchmark construction must not make a login request')

    monkeypatch.setattr(benchmark.JSONTransport, 'request', must_not_login)
    client = benchmark.benchmark_client('slumbot', ('fold', 'call'))
    assert client.token is None
    assert client.transport.timeout == 180
    assert client.transport.min_interval == .5
    assert client.transport.post_attempts == 1
    assert client.transport.retryable_post_statuses == ()


def test_decision_timing_covers_all_streets_and_sampling_but_excludes_callback_io(
        policy, monkeypatch):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / 'P368.pkl')
    assert agent.decision_timing() == advanced.empty_decision_timing()
    assert agent.hand_decision_timing() == advanced.empty_decision_timing()
    empty = agent.decision_timing()
    assert empty['count'] == empty['returned_count'] == empty['failed_count'] == 0
    assert empty['limit_seconds'] == 45
    assert all(empty[key] is None for key in
               ('mean_seconds', 'median_seconds', 'min_seconds', 'max_seconds'))
    clock, durations, events = [100.], iter((1., 3., 2., 10.)), []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])

    def probabilities(view):
        # All belief/range/search/commit work happens inside this call. The
        # final quarter-second is action sampling, also inside the decision.
        assert agent.policy.decision_deadline == clock[0] + 30.
        clock[0] += next(durations) - .25
        return {1: 1.}

    def sample(indices, *, p):
        clock[0] += .25
        return 1

    def persist(data):
        events.append(data)
        clock[0] += 100.  # Slow fsync/report I/O must not inflate decision time.

    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', probabilities)
    agent.rng = SimpleNamespace(choice=sample)
    agent.on_decision = persist
    for street in range(4):
        assert agent.choose(SimpleNamespace(legal_mask=(True, True), street=street)) == 1
        assert agent.policy.decision_deadline is None
    timing = agent.decision_timing()
    assert timing == dict(count=4, mean_seconds=4., median_seconds=2.5,
                         min_seconds=1., max_seconds=10., over_limit_count=0,
                         returned_count=4, failed_count=0, limit_seconds=45.)
    assert agent.hand_decision_timing() == timing
    assert [r['elapsed_seconds'] for r in events] == [1., 3., 2., 10.]
    assert [r['street'] for r in events] == list(range(4))
    assert all(r['outcome'] == 'returned' and not r['over_limit'] for r in events)
    agent.reset_hand()
    assert agent.decision_timing() == timing
    assert agent.hand_decision_timing() == advanced.empty_decision_timing()
    # Summaries must be snapshots, not mutable internal state exposed to callers.
    timing['count'] = -1
    assert agent.decision_timing()['count'] == 4


@pytest.mark.parametrize('elapsed', [30., 30.25, 44.99])
def test_search_timeout_returns_committed_p368_fallback_below_stop_limit(
        policy, monkeypatch, elapsed):
    from hunl_escher.modicum import public_context
    from test_advanced_search import position

    agent = advanced.AdvancedSearchAgent(checkpoint=policy / 'P368.pkl')
    view = position(3).decision_view()
    expected = agent.policy.blueprint.action_probabilities_from_view(view)
    clock, sampled, events = [0.], [], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])

    def late_search(view, public, reach, blueprint, deadline):
        assert deadline == 30.
        clock[0] = elapsed  # Simulate a native operation reaching the deadline.
        return {index: {action: float(action == 1) for action in prior}
                for index, prior in blueprint.items()}, True

    def sample(indices, *, p):
        sampled.append(dict(zip(indices, p)))
        return indices[0]

    monkeypatch.setattr(agent.policy, '_late', late_search)
    agent.rng = SimpleNamespace(choice=sample)
    agent.on_decision = events.append
    assert agent.choose(view) in expected
    assert sampled[0] == pytest.approx(expected)
    committed = agent.policy.beliefs.committed_policies[public_context(view)]
    assert dict(committed[tuple(sorted(view.hole_cards))]) == pytest.approx(expected)
    assert agent.policy.last_rows is None
    assert agent.diagnostics()['fallback_decisions'] == 1
    assert agent.diagnostics()['stop_finalization_time_limit'] == 1
    assert agent.decision_timing()['returned_count'] == 1
    assert agent.decision_timing()['over_limit_count'] == 0
    assert events[0]['outcome'] == 'returned' and not events[0]['over_limit']
    assert agent.policy.decision_deadline is None


def test_runner_continues_after_30_second_fallbacks(policy, tmp_path, monkeypatch):
    clock, agents = [1000.], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])
    original_init = advanced.AdvancedSearchAgent.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        agents.append(self)
        original_fallback = self.policy.oracle.probabilities

        # Mandatory P368 inference overruns the search deadline. Optional
        # search must be skipped and the fallback still sent to the server.
        def slow_fallback(view):
            result = original_fallback(view)
            clock[0] += 31.
            return result

        def unexpected_search(*args, **kwargs):
            raise AssertionError('Search must not start after the soft deadline')

        # reset_hand installs a fresh oracle for each hand.
        original_reset = self.policy.reset_hand
        def reset_hand():
            nonlocal original_fallback
            original_reset()
            original_fallback = self.policy.oracle.probabilities
            monkeypatch.setattr(self.policy.oracle, 'probabilities', slow_fallback)
        monkeypatch.setattr(self.policy, 'reset_hand', reset_hand)
        monkeypatch.setattr(self.policy.oracle, 'probabilities', slow_fallback)
        monkeypatch.setattr(self.policy, '_late', unexpected_search)

    monkeypatch.setattr(advanced.AdvancedSearchAgent, '__init__', initialize)
    output, server = tmp_path / 'fallback-continue', MockServer('slumbot')
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert report['status'] == 'COMPLETE'
    assert report['completed_confirmation_hands'] == report['fresh_hand_attempts'] == server.number == 8
    timing = report['decision_timing']
    assert timing['count'] == timing['returned_count'] > 0
    assert timing['failed_count'] == timing['over_limit_count'] == 0
    assert timing['min_seconds'] == timing['max_seconds'] == 31.
    assert len([r for r in server.requests if r[1].endswith('/act')]) == timing['count']
    assert report['completed_decision_timing'] == timing
    assert not report['unresolved_hand_attempt']
    assert len(read_results(output)) == 8


@pytest.mark.parametrize('elapsed', [45., 45.25])
def test_decision_limit_records_failed_attempt_and_rejects_late_action(
        policy, monkeypatch, elapsed):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / 'P368.pkl')
    clock, events = [0.], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])

    def slow(view):
        assert agent.policy.decision_deadline == 30.
        clock[0] = elapsed
        return {1: 1.}

    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', slow)
    agent.on_decision = events.append
    with pytest.raises(advanced.DecisionTimeLimitExceeded):
        agent.choose(SimpleNamespace(legal_mask=(True, True), street=3))
    assert agent.policy.decision_deadline is None
    timing = agent.decision_timing()
    assert timing['count'] == timing['failed_count'] == timing['over_limit_count'] == 1
    assert timing['returned_count'] == 0
    assert timing['max_seconds'] == timing['min_seconds'] == timing['mean_seconds'] == elapsed
    assert events[0]['outcome'] == 'decision_limit_exceeded'
    assert events[0]['over_limit']


@pytest.mark.parametrize('error,outcome', [(RuntimeError, 'error'),
                                          (KeyboardInterrupt, 'interrupted')])
def test_failed_search_attempt_is_timed_and_deadline_cleared(policy, monkeypatch, error, outcome):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / 'P368.pkl')
    clock, events = [0.], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])

    def fail(view):
        clock[0] = 2.5
        raise error('controlled failure')

    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', fail)
    agent.on_decision = events.append
    with pytest.raises(error, match='controlled failure'):
        agent.choose(SimpleNamespace(legal_mask=(True, True), street=2))
    assert agent.policy.decision_deadline is None
    assert agent.decision_timing()['failed_count'] == 1
    assert agent.decision_timing()['returned_count'] == 0
    assert agent.decision_timing()['max_seconds'] == 2.5
    assert events[0]['outcome'] == outcome and not events[0]['over_limit']


def test_runner_stops_on_45_second_decision_without_posting_or_replacing_hand(
        policy, tmp_path, monkeypatch):
    original_choose = advanced.AdvancedSearchAgent.choose
    agents = []

    def bounded_slow_choose(self, view):
        agents.append(self)
        # Only algorithm time advances; HTTP and setup remain on the real clock.
        with monkeypatch.context() as patch:
            clock = [advanced.time.monotonic()]
            patch.setattr(advanced.time, 'monotonic', lambda: clock[0])

            def probabilities(view):
                clock[0] += 45.
                return {1: 1.}

            patch.setattr(self.policy, 'action_probabilities_from_view', probabilities)
            return original_choose(self, view)

    monkeypatch.setattr(advanced.AdvancedSearchAgent, 'choose', bounded_slow_choose)
    output, server = tmp_path / 'slow-decision', MockServer('slumbot')
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert report['status'] == 'INCOMPLETE_DECISION_TIME_LIMIT'
    assert report['fresh_hand_attempts'] == server.number == 1
    assert report['completed_confirmation_hands'] == 0 and report['unresolved_hand_attempt']
    assert not any(path.endswith('/act') for _, path, _ in server.requests)
    assert report['decision_timing'] == agents[0].decision_timing()
    assert report['decision_timing']['count'] == report['decision_timing']['over_limit_count'] == 1
    assert report['decision_timing']['max_seconds'] == 45.
    assert report['completed_decision_timing'] == advanced.empty_decision_timing()
    rows = [json.loads(line) for line in (output / 'decision_times.jsonl').read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['outcome'] == 'decision_limit_exceeded'
    assert rows[0]['over_limit'] and rows[0]['elapsed_seconds'] == 45.
    assert read_results(output) == []
    assert json.loads((output / 'report.json').read_text()) == report


def test_report_decision_time_excludes_slow_slumbot_http_calls(policy, tmp_path, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])
    original_init = advanced.AdvancedSearchAgent.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)

        def probabilities(view):
            clock[0] += 1.
            return {1: 1.}  # Check/call always remains legal in this mock game.

        monkeypatch.setattr(self.policy, 'action_probabilities_from_view', probabilities)

    class SlowHTTP(MockServer):
        def request(self, method, path, body=None):
            clock[0] += 100.
            return super().request(method, path, body)

    monkeypatch.setattr(advanced.AdvancedSearchAgent, '__init__', initialize)
    output, server = tmp_path / 'slow-http', SlowHTTP('slumbot')
    report = advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    assert report['status'] == 'COMPLETE'
    timing = report['decision_timing']
    assert timing['count'] > 0
    assert all(timing[key] == 1. for key in
               ('mean_seconds', 'median_seconds', 'min_seconds', 'max_seconds'))
    assert timing['over_limit_count'] == timing['failed_count'] == 0
    assert report['wall_seconds'] > 100. * timing['count']
    rows = [json.loads(line) for line in (output / 'decision_times.jsonl').read_text().splitlines()]
    assert len(rows) == timing['count'] and all(r['elapsed_seconds'] == 1. for r in rows)


def test_hand_result_write_failure_preserves_completed_score_and_timing_snapshot(
        policy, cheap_search, tmp_path, monkeypatch):
    original_write = benchmark.Journal.write

    def fail_result_write(self, event, **data):
        if event == 'hand_result':
            raise OSError('controlled hand result write failure')
        return original_write(self, event, **data)

    monkeypatch.setattr(benchmark.Journal, 'write', fail_result_write)
    output, server = tmp_path / 'result-write-failure', MockServer('slumbot')
    with pytest.raises(OSError, match='controlled hand result write failure'):
        advanced.run_benchmark(policy, output, smoke=True, client_factory=factory(server))
    report = json.loads((output / 'report.json').read_text())
    assert report['status'] == 'INTERRUPTED'
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == server.number == 1
    assert not report['unresolved_hand_attempt']
    assert len(report['scores']['main']) == len(report['raw']['main']) == 1
    assert report['completed_search_diagnostics'] == report['search_diagnostics']
    assert report['completed_decision_timing'] == report['decision_timing']
    assert report['decision_timing'] == cheap_search[0].decision_timing()
    assert report['decision_timing']['count'] > 0
    assert read_results(output) == []  # Failure affects this file, not the settled score.
