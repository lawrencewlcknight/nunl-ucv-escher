"""Offline randomized allocation, private protocol, accounting and supervision."""
from collections import Counter
import json
import math
import os
import time

import numpy as np
import pytest

from hunl_escher import robust_range_slumbot as study
from hunl_escher.game import DEFAULT_ACTION_MENU
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_compiled_slumbot import Sessions, rows


@pytest.fixture(autouse=True)
def preflight(monkeypatch):
    monkeypatch.setattr(study, 'verify_compiled_backend', lambda: dict(status='VERIFIED', offline_fixture=True))


def cheap_worker(conn, spec, identity, seed, deadline):
    diagnostics = {arm: dict(decisions=0, resets=0) for arm in study.ARMS}
    conn.send(dict(event='ready', policy_sha256=identity['policy_sha256'],
        action_menu=DEFAULT_ACTION_MENU, diagnostics_by_arm=diagnostics))
    arm = None
    try:
        while True:
            command = conn.recv()
            if command['cmd'] == 'stop':
                break
            if command['cmd'] == 'reset':
                arm = command['arm']
                for metrics in diagnostics.values():
                    metrics['resets'] += 1
                conn.send(dict(event='reset_complete', ordinal=command['ordinal'], arm=arm,
                               diagnostics_by_arm=diagnostics))
                continue
            assert command['cmd'] == 'choose' and command['arm'] == arm
            started = time.monotonic()
            conn.send(dict(event='decision_started', decision_id=command['decision_id'],
                           arm=arm, started=started))
            diagnostics[arm]['decisions'] += 1
            conn.send(dict(event='decision_result', decision_id=command['decision_id'], arm=arm,
                action=1, status='returned', error_type=None, diagnostics=diagnostics[arm],
                record=dict(elapsed_seconds=time.monotonic() - started,
                    street=command['view'].street, outcome='returned', over_limit=False)))
    except EOFError:
        pass
    finally:
        conn.close()


def stalled_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event='ready', policy_sha256=identity['policy_sha256'], action_menu=DEFAULT_ACTION_MENU))
    try:
        command = conn.recv()
        assert command['cmd'] == 'reset'
        conn.send(dict(event='reset_complete', ordinal=command['ordinal'], arm=command['arm'],
            diagnostics_by_arm={arm: {} for arm in study.ARMS}))
        command = conn.recv()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'],
            arm=command['arm'], started=time.monotonic()))
        time.sleep(30)
    finally:
        conn.close()


def late_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event='ready', policy_sha256=identity['policy_sha256'], action_menu=DEFAULT_ACTION_MENU))
    try:
        command = conn.recv()
        conn.send(dict(event='reset_complete', ordinal=command['ordinal'], arm=command['arm'],
            diagnostics_by_arm={arm: {} for arm in study.ARMS}))
        command = conn.recv()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'],
            arm=command['arm'], started=time.monotonic()))
        conn.send(dict(event='decision_result', decision_id=command['decision_id'], arm=command['arm'],
            action=1, status='returned', error_type=None, diagnostics={},
            record=dict(elapsed_seconds=75., street=0, outcome='returned', over_limit=True)))
        while True:
            conn.recv()
    except EOFError:
        pass
    finally:
        conn.close()


def wrong_reset_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event='ready', policy_sha256=identity['policy_sha256'], action_menu=DEFAULT_ACTION_MENU))
    try:
        command = conn.recv()
        conn.send(dict(event='reset_complete', ordinal=command['ordinal'] + 1, arm=command['arm'],
            diagnostics_by_arm={arm: {} for arm in study.ARMS}))
        time.sleep(30)
    finally:
        conn.close()


def test_allocation_balanced_independent_reproducible():
    for worker in range(2):
        schedule = study.arm_schedule(worker, 2000)
        assert schedule == study.arm_schedule(worker, 2000)
        assert Counter(schedule) == dict(candidate=1000, control=1000)
        for start in range(0, 2000, 20):
            assert Counter(schedule[start:start + 20]) == dict(candidate=10, control=10)
    assert study.arm_schedule(0, 2000) != study.arm_schedule(1, 2000)


@pytest.mark.parametrize('worker,hands,block', [(-1, 20, 20), (2, 20, 20), (0, 21, 20), (0, 20, 3), (0, 0, 20)])
def test_invalid_allocation(worker, hands, block):
    with pytest.raises(ValueError):
        study.arm_schedule(worker, hands, block_size=block)


def test_cpu_affinity_disjoint_twelve(monkeypatch):
    allocated = []
    current = set(range(5, 29))
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: current.copy(), raising=False)
    def pin(_, cpus):
        nonlocal current
        current = set(cpus)
        allocated.append(current)
    monkeypatch.setattr(os, 'sched_setaffinity', pin, raising=False)
    first = study.pin_worker_affinity(0)
    current = set(range(5, 29))
    second = study.pin_worker_affinity(1)
    assert len(first) == len(second) == 12 and not set(first) & set(second)
    current = set(range(23))
    with pytest.raises(RuntimeError):
        study.pin_worker_affinity(0)


def block_rows(blocks=3):
    result = []
    for worker in range(2):
        for block in range(blocks):
            for position, arm in enumerate(['candidate', 'control', 'candidate', 'control']):
                result.append(dict(worker_id=worker, block_id=block, block_position=position,
                    arm=arm, raw_bb=float(worker + block * 3) if arm == 'candidate' else -1.))
    return result


def test_statistics_respects_complete_balanced_blocks_and_session_strata():
    scored = block_rows()
    result = study.comparison_summary(scored, block_size=4, complete=True)
    assert result['complete_blocks'] == 6
    assert result['complete_blocks_by_session'] == {'0': 3, '1': 3}
    assert result['all_completed_difference_bb100'] == result['complete_block_difference_bb100'] == 450.
    assert result['interval_95_bb100'][0] < 450 < result['interval_95_bb100'][1]
    assert result['no_duplicate_deals'] and not result['confirmatory']
    assert result == study.comparison_summary(scored, block_size=4, complete=True)


def test_partial_block_returns_retained_without_changing_complete_block_interval():
    scored = block_rows()
    reference = study.comparison_summary(scored, block_size=4, complete=True)
    scored.append(dict(worker_id=0, block_id=4, block_position=0, arm='candidate', raw_bb=-200.))
    result = study.comparison_summary(scored, block_size=4, complete=False)
    assert result['complete_blocks'] == 6 and result['incomplete_blocks'] == 1
    assert result['omitted_from_block_interval_hands'] == 1
    assert result['interval_95_bb100'] == reference['interval_95_bb100']
    assert result['complete_block_difference_bb100'] == reference['complete_block_difference_bb100']
    assert result['all_completed_difference_bb100'] != reference['all_completed_difference_bb100']
    assert result['inference_scope'] == 'descriptive_incomplete_sample'


def test_degenerate_and_insufficient_block_samples_have_no_interval():
    assert study.comparison_summary([], block_size=4)['interval_95_bb100'] is None
    assert study.comparison_summary(block_rows(1), block_size=4)['interval_95_bb100'] is None
    scored = block_rows()
    for row in scored:
        row['raw_bb'] = 0.
    assert study.comparison_summary(scored, block_size=4)['interval_95_bb100'] is None


def test_duplicate_position_rejected():
    scored = block_rows()
    scored.append(dict(scored[0]))
    with pytest.raises(ValueError):
        study.comparison_summary(scored, block_size=4)


def test_offline_two_sessions_balance_arms_and_separate_diagnostics(policy, tmp_path):
    output = tmp_path / 'study'
    server = Sessions(output=output)
    report = study.run_benchmark(policy, output, smoke=True, transport=server, _worker_target=cheap_worker)
    assert report['status'] == 'COMPLETE', report
    assert report['workers_stopped']
    assert report['completed_hands'] == report['fresh_hand_attempts'] == 8
    assert report['completed_pilot_hands'] == 0
    assert len(server.servers) == 2 and server.maximum_active == 1
    assert [s.number for s in server.servers] == [4, 4]
    hands = rows(output, 'hand_results.jsonl')
    timings = rows(output, 'decision_times.jsonl')
    assert len(hands) == 8 and sorted(r['ordinal'] for r in hands) == list(range(8))
    for worker in (0, 1):
        assert Counter(r['arm'] for r in hands if r['worker_id'] == worker) == dict(candidate=2, control=2)
    for arm in study.ARMS:
        stats = report['arms'][arm]
        assert stats['completed_hands'] == 4
        assert stats['decision_timing']['count'] == sum(r['arm'] == arm for r in timings)
        assert stats['search_diagnostics']['resets'] == 8  # Both agents reset for every hand.
    assert report['comparison']['complete_blocks'] == 2
    assert report['comparison']['full_fixed_sample']
    assert not report['unresolved_hand_attempt']
    assert json.loads((output/'summary.json').read_text())['workers_stopped']
    assert json.loads((output/'diagnostics_by_arm.json').read_text()) == report['arms']
    journal = rows(output, 'hands.jsonl')
    for request in [r for r in journal if r['event'] == 'request_new_hand']:
        assignment = next(r for r in journal if r['event'] == 'arm_assigned' and r['ordinal'] == request['ordinal'])
        assert journal.index(assignment) < journal.index(request)
        assert request['arm'] == assignment['arm']
    assert all('SECRET_TOKEN' not in p.read_text() for p in output.glob('*.json*'))
    with pytest.raises(FileExistsError):
        study.run_benchmark(policy, output, smoke=True, transport=server, _worker_target=cheap_worker)


@pytest.mark.parametrize('failed_path', ['/new_hand', '/act'])
def test_ambiguous_outcome_stops_all_no_retry_or_replacement(policy, tmp_path, failed_path):
    output = tmp_path / 'partial'
    server = Sessions(failed_path=failed_path, output=output)
    report = study.run_benchmark(policy, output, smoke=True, transport=server, _worker_target=cheap_worker)
    assert report['status'] == 'INCOMPLETE_PROVIDER_ERROR'
    assert report['workers_stopped'] and report['unresolved_hand_attempt']
    assert report['fresh_hand_attempts'] == sum(s.number for s in server.servers)
    assert server.requests[-1][1].endswith(failed_path)
    assert report['incomplete_sample_warning']
    assert not report['comparison']['full_fixed_sample']


def test_reset_acknowledgement_precedes_any_mutating_request(policy, tmp_path):
    server = Sessions()
    report = study.run_benchmark(policy, tmp_path/'bad_reset', smoke=True, transport=server,
                                 _worker_target=wrong_reset_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert not server.requests and report['fresh_hand_attempts'] == 0
    assert report['workers_stopped']


def test_late_action_is_never_sent(policy, tmp_path):
    server = Sessions(hero=0)
    report = study.run_benchmark(policy, tmp_path/'late', smoke=True, transport=server,
                                 _worker_target=late_worker)
    assert report['status'] == 'INCOMPLETE_DECISION_TIME_LIMIT'
    assert not any(path.endswith('/act') for _, path, _ in server.requests)
    assert report['workers_stopped']


def test_parent_watchdog_stops_native_worker_without_action(policy, tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'DECISION_LIMIT_SECONDS', .5)
    server = Sessions(hero=0)
    report = study.run_benchmark(policy, tmp_path/'watchdog', smoke=True, transport=server,
                                 _worker_target=stalled_worker)
    assert report['status'] == 'INCOMPLETE_DECISION_TIME_LIMIT', report
    assert not any(path.endswith('/act') for _, path, _ in server.requests)
    assert report['workers_stopped'] and report['decision_timing']['censored_watchdog_count']


def test_numerical_verification_failure_prevents_network(policy, tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'verify_compiled_backend', lambda: dict(status='FAILED'))
    server = Sessions()
    report = study.run_benchmark(policy, tmp_path/'gate', smoke=True, transport=server,
                                 _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR' and not server.requests


@pytest.mark.parametrize('kwargs', [dict(workers=3), dict(max_seconds=0), dict(max_seconds=math.inf),
                                   dict(max_seconds=study.BENCHMARK_SECONDS+1)])
def test_invalid_limits_before_provider(policy, tmp_path, kwargs):
    with pytest.raises(ValueError):
        study.run_benchmark(policy, tmp_path/'invalid', smoke=True, transport=Sessions(), **kwargs)


def test_real_requests_cannot_use_test_hooks(policy, tmp_path):
    with pytest.raises(ValueError):
        study.run_benchmark(policy, tmp_path/'invalid', transport=Sessions())
    with pytest.raises(ValueError):
        study.run_benchmark(policy, tmp_path/'invalid2', smoke=True)


def test_hand_resets_even_when_opponent_folds_before_first_decision(policy, tmp_path, monkeypatch):
    from test_remote import MockServer
    def immediate_fold(self):
        while not self.state.is_terminal():
            if self.state.is_chance_node():
                self.state.apply_action(int(self.rng.choice(self.state.legal_actions())))
            elif self.state.current_player() != self.hero:
                self.state.apply_action(0)
            else:
                break
    monkeypatch.setattr(MockServer, 'advance', immediate_fold)
    server = Sessions(hero=1)
    report = study.run_benchmark(policy, tmp_path/'terminal_only', smoke=True, transport=server,
                                 _worker_target=cheap_worker)
    assert report['status'] == 'COMPLETE'
    assert report['completed_hands'] == 8 and report['decision_timing']['count'] == 0
    assert all(report['arms'][arm]['search_diagnostics']['resets'] == 8 for arm in study.ARMS)
    assert all(report['arms'][arm]['search_diagnostics']['decisions'] == 0 for arm in study.ARMS)
    assert all(path.endswith('/new_hand') for _, path, _ in server.requests)


def settlement_failure_worker(conn, spec, identity, seed, deadline):
    from pathlib import Path
    conn.send(dict(event='ready', policy_sha256=identity['policy_sha256'], action_menu=DEFAULT_ACTION_MENU))
    try:
        command = conn.recv()
        conn.send(dict(event='reset_complete', ordinal=command['ordinal'], arm=command['arm'],
            diagnostics_by_arm={arm: {} for arm in study.ARMS}))
        command = conn.recv()
        started = time.monotonic()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'], arm=command['arm'], started=started))
        first_worker = seed == study.ACTION_SEED
        if first_worker:
            marker = Path(spec['checkpoint']).parent / 'settlement-in-flight'
            limit = started + 10
            while not marker.exists() and time.monotonic() < limit:
                time.sleep(.002)
            assert marker.exists()
        conn.send(dict(event='decision_result', decision_id=command['decision_id'], arm=command['arm'],
            action=None if first_worker else 0,
            record=dict(elapsed_seconds=time.monotonic() - started, street=0,
                        outcome='error' if first_worker else 'returned', over_limit=False),
            diagnostics=dict(decisions=1), error_type='SimulatedFailure' if first_worker else None,
            status='EVALUATION_ERROR' if first_worker else 'returned'))
        while True:
            conn.recv()
    except EOFError:
        pass
    finally:
        conn.close()


def test_in_flight_known_terminal_outcome_survives_other_workers_failure(policy, tmp_path):
    from pathlib import Path
    # Checkpoint resides alongside the marker passed to the worker.
    from hunl_escher.p128_benchmark import verified_candidate
    spec, _ = verified_candidate(policy, smoke=True, policy_hours=368)
    marker = Path(spec['checkpoint']).parent / 'settlement-in-flight'
    class CorrectDelayedSettlement(Sessions):
        def request(self, method, path, body=None):
            result = super().request(method, path, body)
            if path.endswith('/act'):
                marker.touch()
                time.sleep(.2)
            return result
    report = study.run_benchmark(policy, tmp_path/'inflight', smoke=True,
        transport=CorrectDelayedSettlement(hero=0), _worker_target=settlement_failure_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['completed_hands'] == 1
    assert report['fresh_hand_attempts'] == 2
    assert report['unresolved_hand_attempt'] and report['workers_stopped']
    assert sum(report['arms'][arm]['completed_hands'] for arm in study.ARMS) == 1


def test_real_worker_separates_arm_agents_and_resets_both_before_new_hand(monkeypatch):
    from types import SimpleNamespace
    from hunl_escher import parallel_range_search
    import torch
    created = {}
    class FakeAgent:
        def __init__(self, *, arm, **kwargs):
            self.arm = arm
            self.checkpoint_hash = 'pinned'
            self.action_menu = DEFAULT_ACTION_MENU
            self.reset_count = self.choices = 0
            self.closed = False
            created[arm] = self
        def reset_hand(self):
            self.reset_count += 1
        def diagnostics(self):
            return dict(resets=self.reset_count, choices=self.choices)
        def choose(self, view):
            self.choices += 1
            self.on_decision(dict(elapsed_seconds=.01, street=view.street, outcome='returned'))
            return 1
        def close(self):
            self.closed = True
    class Pipe:
        def __init__(self):
            self.commands = iter([
                dict(cmd='reset', arm='candidate', ordinal=0),
                dict(cmd='choose', arm='candidate', decision_id=1, view=SimpleNamespace(street=0)),
                dict(cmd='reset', arm='control', ordinal=1),  # No decisions in this hand.
                dict(cmd='reset', arm='candidate', ordinal=2),
                dict(cmd='choose', arm='candidate', decision_id=2, view=SimpleNamespace(street=1)),
                dict(cmd='stop')])
            self.sent = []
            self.closed = False
        def recv(self):
            return next(self.commands)
        def send(self, value):
            self.sent.append(value)
        def close(self):
            self.closed = True
    monkeypatch.setattr(study, 'RobustRangeAgent', FakeAgent)
    monkeypatch.setattr(study, 'pin_worker_affinity', lambda _: list(range(12)))
    monkeypatch.setattr(study, 'verify_sources', lambda: dict(status='VERIFIED'))
    monkeypatch.setattr(parallel_range_search, 'warmup_compiled', lambda: {})
    monkeypatch.setattr(torch, 'set_num_threads', lambda _: None)
    monkeypatch.setattr(torch, 'set_num_interop_threads', lambda _: None)
    pipe = Pipe()
    study._search_worker(pipe, {}, dict(policy_sha256='pinned'), study.ACTION_SEED, time.monotonic()+30)
    assert pipe.closed and all(agent.closed for agent in created.values())
    assert created['candidate'].choices == 2 and created['control'].choices == 0
    assert all(agent.reset_count == 3 for agent in created.values())
    assert [row['event'] for row in pipe.sent] == [
        'ready', 'reset_complete', 'decision_started', 'decision_result',
        'reset_complete', 'reset_complete', 'decision_started', 'decision_result']
    assert all(row['arm'] == 'candidate' for row in pipe.sent if row['event'] == 'decision_result')
