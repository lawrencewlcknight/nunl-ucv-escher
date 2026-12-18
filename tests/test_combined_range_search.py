"""Full-sweep parity, atomic bank publication, cancellation and ownership."""
import gc
import time
import weakref

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS
from hunl_escher.parallel_range_search import ParallelRangeSearch
from hunl_escher.throughput_range_search import ThroughputRangeSearch
from hunl_escher.river_sweep_range_search import RiverSweepRangeSearch
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.combined_range_search import (CombinedRangeSearch, verify_backend, warmup_compiled,
                                               native_handoff_reserve, verify_sampled_backend)


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [i for i, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([7. if i == 1 else 1. for i in legal])
        return dict(zip(legal, weights / weights.sum()))


def public_state(street=3, holes=((48, 49), (0, 1))):
    state = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(state._cards) < (9 if street == 3 else 8):
        state.apply_native_action(next(board)) if state.is_chance_node() else state.apply_action(1)
    return state


def make(cls=CombinedRangeSearch, *, street=3, state=None, reach=None, **kwargs):
    state = public_state(street) if state is None else state
    if reach is None:
        reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    kwargs.setdefault('batch_size', 48 if street == 2 else 1)
    return cls(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


def same_learning(candidate, reference, tolerance=3e-9):
    assert candidate.iterations == reference.iterations
    assert candidate.nodes.keys() == reference.nodes.keys()
    assert candidate.board_counts == reference.board_counts
    assert candidate.rng.bit_generator.state == reference.rng.bit_generator.state
    for key, node in candidate.nodes.items():
        other = reference.nodes[key]
        np.testing.assert_allclose(node.regrets, other.regrets, atol=tolerance, rtol=2e-11)
        np.testing.assert_allclose(node.strategy_sum, other.strategy_sum, atol=tolerance, rtol=2e-11)
        np.testing.assert_array_equal(node.default, other.default)
        assert (node.sweeps, node.average_sweeps) == (other.sweeps, other.average_sweeps)
    np.testing.assert_allclose(candidate.root_policy(), reference.root_policy(), atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize('street', [2, 3])
@pytest.mark.parametrize('threads', [1, 8, 12])
def test_fixed_work_both_banks_equal_established_engines(street, threads):
    reference_type = RiverSweepRangeSearch if street == 2 else ParallelRangeSearch
    options = dict(street=street, threads=threads, seed=73, max_raises=1, average_delay=2)
    candidate, reference = make(**options), make(reference_type, **options)
    try:
        for rounds in (1, 2, 4):
            candidate.advance(rounds)
            reference.advance(rounds)
            same_learning(candidate, reference)
        diagnostics = candidate.diagnostics()
        assert diagnostics['native_commit_copy_bytes'] == 0
        assert diagnostics['native_bank_commits'] == 7
        assert diagnostics['native_live_bank'] == 'B'
        assert diagnostics['native_learning_calls'] == 3
        assert 1 <= diagnostics['native_peak_active_workers'] <= threads
        if street == 2:
            assert diagnostics['completed_full_sweeps'] == 7
            assert diagnostics['public_card_evaluations'] == 7 * 48
            assert diagnostics['completed_seat_evaluations'] == 7 * 96
            assert set(candidate.board_counts.values()) == {7}
        else:
            actual, expected = candidate.river_certificate(), reference.river_certificate()
            for key in ('search_expected_p0_bb', 'search_nash_conv_bb', 'blueprint_nash_conv_bb'):
                assert actual[key] == pytest.approx(expected[key], abs=3e-9)
    finally:
        candidate.close()
        reference.close()


@pytest.mark.parametrize('street', [2, 3])
@pytest.mark.parametrize('prefix', [1, 2])
@pytest.mark.parametrize('abort', ['first_seat', 'second_seat', 'final_card', 'after_staging'])
def test_cancellation_never_exposes_partial_bank_and_resumes(street, prefix, abort):
    options = dict(street=street, threads=4, seed=17, max_raises=0, average_delay=0)
    candidate = make(**options)
    reference = make(RiverSweepRangeSearch if street == 2 else ParallelRangeSearch, **options)
    try:
        candidate.advance(prefix)
        reference.advance(prefix)
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy(), node.sweeps)
                 for key, node in candidate.nodes.items()}
        before = candidate.diagnostics()
        if abort in ('first_seat', 'second_seat'):
            candidate._abort_after_seat = 0 if abort == 'first_seat' else 1
        else:
            candidate._abort_after_card = 48 if abort == 'after_staging' else (47 if street == 2 else 0)
        result = candidate.advance(5)
        assert result['stopped_reason'] == 'deadline'
        assert result['iterations'] == prefix
        assert result['native_live_bank'] == before['native_live_bank']
        assert result['turn_board_counts'] == before['turn_board_counts']
        for key, (regrets, sums, count) in saved.items():
            np.testing.assert_array_equal(candidate.nodes[key].regrets, regrets)
            np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, sums)
            assert candidate.nodes[key].sweeps == count
        candidate._abort_after_card = candidate._abort_after_seat = -1
        candidate.advance(3)
        reference.advance(3)
        same_learning(candidate, reference)
    finally:
        candidate.close()
        reference.close()


@pytest.mark.parametrize('street', [2, 3])
def test_nonfinite_staging_is_rejected_without_publishing_any_bank(street):
    state = public_state(street)
    state.apply_action(state.decision_view().action_menu.index('all_in'))
    candidate = make(street=street, state=state, max_raises=0, threads=2, average_delay=0)
    try:
        candidate.advance(1)
        # Both signs remain finite in the live learning arrays. Their positive
        # regret mass overflows during matching; no resulting NaN may commit.
        candidate.root.regrets[:] = np.finfo(np.float64).max
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in candidate.nodes.items()}
        result = candidate.advance(2)
        assert result['stopped_reason'] == 'nonfinite_update'
        assert result['iterations'] == 1
        for key, (regrets, sums) in saved.items():
            np.testing.assert_array_equal(candidate.nodes[key].regrets, regrets)
            np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, sums)
    finally:
        candidate.close()


@pytest.mark.parametrize('street', [2, 3])
def test_actual_expiry_and_memory_admission_never_commit(street):
    candidate = make(street=street, max_raises=1, threads=2)
    try:
        for card in candidate._canonical_cards:
            candidate._register(None if card == 52 else int(card))
        out = np.zeros(2, dtype=np.int64)
        status = candidate.native_library.hunl_combined_run(candidate._handle,
            candidate._canonical_cards.ctypes.data, len(candidate._canonical_cards), 3,
            0., out.ctypes.data, -1, -1)
        assert status == 1 and out[0] == 0
        assert candidate.advance(3, deadline=time.monotonic()-1)['iterations'] == 0
        assert not any(node.regrets.any() or node.strategy_sum.any() for node in candidate.nodes.values())
    finally:
        candidate.close()
    with pytest.raises(RangeSearchLimit, match='max_memory_bytes'):
        make(street=street, max_memory_bytes=1)
    candidate = make(street=street, max_raises=1, threads=2)
    try:
        candidate.max_memory_bytes = candidate._admit(0)
        result = candidate.advance(1)
        assert result['stopped_reason'] == 'structural_limit' and result['iterations'] == 0
    finally:
        candidate.close()


def test_bank_storage_addresses_alternate_without_learning_allocations():
    candidate = make(street=2, threads=4, max_raises=0, average_delay=0)
    try:
        candidate.advance(2)
        before = candidate.diagnostics()
        bank_a = candidate.root.regrets.ctypes.data
        candidate.advance(1)
        bank_b = candidate.root.regrets.ctypes.data
        assert bank_a != bank_b
        candidate.advance(1)
        assert candidate.root.regrets.ctypes.data == bank_a
        after = candidate.diagnostics()
        for key in ('native_resident_bytes', 'native_table_allocations', 'native_workspace_allocations',
                    'native_cached_plans', 'packed_bytes', 'table_bytes'):
            assert before[key] == after[key]
        assert after['native_commit_copy_bytes'] == 0
        assert after['native_bank_commits'] == 4
    finally:
        candidate.close()


@pytest.mark.parametrize('prefix', [1, 2])
def test_exported_bank_view_remains_valid_after_close_and_solver_destruction(prefix):
    candidate = make(max_raises=1, threads=4, average_delay=0)
    candidate.advance(prefix)
    exported = np.asarray(candidate.root.regrets)
    expected = exported.copy()
    owner = weakref.ref(candidate._native_owner)
    candidate.close()
    candidate.close()
    with pytest.raises(RuntimeError, match='closed'):
        candidate.advance(1)
    del candidate
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(exported, expected)
    del exported
    gc.collect()
    assert owner() is None


def test_zero_own_reach_and_private_cards_do_not_change_public_strategy():
    reach = np.zeros((2, len(HANDS)))
    reach[0, HANDS.index((40, 41))] = 1.
    reach[1, HANDS.index((40, 42))] = .1
    reach[1, HANDS.index((44, 45))] = .6
    reach[1, HANDS.index((48, 49))] = .3
    shared = {}
    options = dict(street=2, reach=reach, max_raises=1, average_delay=0, shared_cache=shared)
    first = make(threads=1, **options)
    second = make(threads=4, state=public_state(2, holes=((36, 37), (40, 41))), **options)
    reference = make(RiverSweepRangeSearch, threads=1, **options)
    try:
        first.advance(3)
        second.advance(3)
        reference.advance(3)
        same_learning(second, first)
        same_learning(first, reference)
        valid = first.kernels[first.board].valid
        zero_own = valid & (first.reach[first.root.player] == 0)
        assert np.count_nonzero(first.root.regrets[zero_own]) > 0
        for node in first.nodes.values():
            invalid = ~first.kernels[node.board].valid
            np.testing.assert_array_equal(node.strategy_sum[invalid], 0.)
    finally:
        first.close()
        second.close()
        reference.close()


@pytest.mark.parametrize('kwargs', [dict(threads=0), dict(threads=17), dict(threads=True),
                                  dict(batch_size=2), dict(batch_size=True)])
def test_invalid_backend_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


@pytest.mark.parametrize('threads', [1, 8, 12])
def test_sampled_turn_matches_throughput_stream_tables_and_policy(threads):
    options = dict(street=2, batch_size=1, threads=threads, seed=73,
                   max_raises=1, average_delay=2)
    candidate, reference = make(**options), make(ThroughputRangeSearch, **options)
    try:
        for rounds in (1, 2, 4, 7):
            candidate.advance(rounds)
            reference.advance(rounds)
            same_learning(candidate, reference)
        result = candidate.diagnostics()
        assert result['completed_sampled_rounds'] == 14
        assert result['completed_full_sweeps'] == 0
        assert result['completed_card_evaluations'] == 14
        assert result['completed_seat_evaluations'] == 28
        assert result['native_commit_copy_bytes'] == 0
        assert any(0 < node.sweeps < candidate.iterations for node in candidate.nodes.values())
        rows = np.zeros((len(candidate._native_tables), 2), dtype=np.uint64)
        candidate.native_library.hunl_combined_stats(candidate._handle,
            candidate._resident_stats.ctypes.data, candidate._resident_boards.ctypes.data,
            rows.ctypes.data, len(rows))
        assert rows.tolist() == [[node.sweeps, node.average_sweeps]
                                 for node in candidate._native_tables]
    finally:
        candidate.close()
        reference.close()


@pytest.mark.parametrize('prefix', [1, 2])
@pytest.mark.parametrize('abort', ['first_seat', 'second_seat', 'after_staging'])
def test_sampled_cancel_retains_unvisited_tables_and_rng_then_resumes(prefix, abort):
    options = dict(street=2, batch_size=1, threads=4, seed=17,
                   max_raises=0, average_delay=2)
    candidate, reference = make(**options), make(ThroughputRangeSearch, **options)
    try:
        candidate.advance(prefix)
        reference.advance(prefix)
        before_rng = candidate.rng.bit_generator.state
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy(),
                       node.sweeps, node.average_sweeps)
                 for key, node in candidate.nodes.items()}
        if abort == 'after_staging':
            candidate._abort_after_card = 48
        else:
            candidate._abort_after_seat = 0 if abort == 'first_seat' else 1
        result = candidate.advance(65)
        assert result['stopped_reason'] == 'deadline'
        assert candidate.iterations == prefix
        assert candidate.rng.bit_generator.state == before_rng
        for key, (regrets, sums, sweeps, average_sweeps) in saved.items():
            node = candidate.nodes[key]
            np.testing.assert_array_equal(node.regrets, regrets)
            np.testing.assert_array_equal(node.strategy_sum, sums)
            assert (node.sweeps, node.average_sweeps) == (sweeps, average_sweeps)
        candidate._abort_after_seat = candidate._abort_after_card = -1
        # Cross the buffered draw boundary and revisit previous boards.
        candidate.advance(65)
        reference.advance(65)
        same_learning(candidate, reference, tolerance=1e-8)
    finally:
        candidate.close()
        reference.close()


def test_backend_startup_verifies_independent_full_sweep_and_atomicity():
    warmup = warmup_compiled()
    assert warmup['native_dependencies'] == ['combined_kernel.cpp']
    result = verify_backend()
    assert result['status'] == 'VERIFIED'
    assert result['maximum_absolute_error'] < result['absolute_tolerance']
    assert result['admission_reference']['completed_full_sweeps'] == 64
    assert result['admission_reference']['maximum_policy_error'] < 1e-11


def test_sampled_backend_startup_verifies_stream_parity_and_atomicity():
    metadata = warmup_compiled(batch_size=1)
    assert metadata['compiled_backend'] == 'cpp17_combined_resident_sampled'
    assert metadata['public_cards_per_turn_sweep'] == 1
    assert 'touched tables' in metadata['commit']
    assert warmup_compiled()['public_cards_per_turn_sweep'] == 48
    result = verify_sampled_backend()
    assert result['status'] == 'VERIFIED'
    assert result['maximum_absolute_error'] < result['absolute_tolerance']
    assert len(result['checks']) == 4


def test_sampled_preparation_failure_keeps_committed_prefix_rng(monkeypatch):
    options = dict(street=2, batch_size=1, threads=2, seed=17, max_raises=0)
    candidate, reference = make(**options), make(ThroughputRangeSearch, **options)
    original = candidate._register
    registrations = []
    def fail_second(card):
        registrations.append(card)
        if len(registrations) == 2:
            raise RangeSearchLimit('injected during lazy board preparation')
        return original(card)
    try:
        monkeypatch.setattr(candidate, '_register', fail_second)
        result = candidate.advance(65)
        assert result['stopped_reason'] == 'structural_limit'
        assert candidate.iterations == 1
        reference.advance(1)
        same_learning(candidate, reference)
        monkeypatch.setattr(candidate, '_register', original)
        candidate.advance(65)
        reference.advance(65)
        same_learning(candidate, reference, tolerance=1e-8)
    finally:
        candidate.close()
        reference.close()


def test_sampled_nonfinite_staging_and_expiry_leave_prior_policy_and_rng():
    state = public_state(2)
    state.apply_action(state.decision_view().action_menu.index('all_in'))
    candidate = make(street=2, state=state, batch_size=1, max_raises=0, threads=2)
    try:
        candidate.advance(1)
        candidate.root.regrets[:] = np.finfo(np.float64).max
        regrets, sums = candidate.root.regrets.copy(), candidate.root.strategy_sum.copy()
        rng = candidate.rng.bit_generator.state
        result = candidate.advance(2)
        assert result['stopped_reason'] == 'nonfinite_update'
        assert candidate.iterations == 1
        assert candidate.rng.bit_generator.state == rng
        np.testing.assert_array_equal(candidate.root.regrets, regrets)
        np.testing.assert_array_equal(candidate.root.strategy_sum, sums)
        result = candidate.advance(3, deadline=time.monotonic()-1)
        assert result['stopped_reason'] == 'deadline' and candidate.iterations == 1
        assert candidate.rng.bit_generator.state == rng
    finally:
        candidate.close()


def test_failed_python_table_registration_is_closed_and_stats_capacity_is_bounded(monkeypatch):
    candidate = make(max_raises=0, threads=2)
    original = np.ctypeslib.as_array
    called = [False]
    def fail_once(*args, **kwargs):
        if not called[0]:
            called[0] = True
            raise MemoryError('injected after native table registration')
        return original(*args, **kwargs)
    monkeypatch.setattr(np.ctypeslib, 'as_array', fail_once)
    result = candidate.advance(1)
    assert result['stopped_reason'] == 'structural_limit'
    assert result['iterations'] == 0
    assert candidate._closed and candidate._native_owner.closed
    assert result['native_table_allocations'] == 1
    assert not candidate._native_tables
    # A zero-capacity caller must receive no table rows even when native
    # registration succeeded before the Python view allocation failed.
    sentinel = np.asarray([1234567, 7654321], dtype=np.uint64)
    candidate.native_library.hunl_combined_stats(candidate._handle,
        candidate._resident_stats.ctypes.data, candidate._resident_boards.ctypes.data,
        sentinel.ctypes.data, 0)
    np.testing.assert_array_equal(sentinel, [1234567, 7654321])
    candidate.close()


def test_long_river_learning_preserves_alternating_cfr_and_delayed_averaging():
    options = dict(street=3, threads=8, max_raises=2, average_delay=16, seed=91)
    candidate, reference = make(**options), make(ParallelRangeSearch, **options)
    try:
        candidate.advance(128)
        reference.advance(128)
        same_learning(candidate, reference)
        for key, node in candidate.nodes.items():
            np.testing.assert_array_equal(node.regrets, reference.nodes[key].regrets)
            np.testing.assert_array_equal(node.strategy_sum, reference.nodes[key].strategy_sum)
    finally:
        candidate.close()
        reference.close()


def test_unchanged_sync_reuses_precreated_views_and_skips_publication_work(monkeypatch):
    candidate = make(max_raises=1, threads=2, average_delay=0)
    try:
        candidate.advance(1)
        bank_b = candidate.root.regrets
        passes = candidate.diagnostics()['native_sync_passes']
        def no_arrays(*args, **kwargs):
            pytest.fail('unchanged sync allocated a new NumPy array')
        monkeypatch.setattr(np, 'empty', no_arrays)
        candidate._refresh_native(synchronize=True)
        candidate._refresh_native(synchronize=True)
        assert candidate.diagnostics()['native_sync_passes'] == passes
        assert candidate.root.regrets is bank_b
        # Both banks are allocated before learning; publishing a later bank
        # selects an existing object rather than constructing a new view.
        monkeypatch.undo()
        candidate.advance(1)
        assert candidate.root.regrets is not bank_b
        candidate.advance(1)
        assert candidate.root.regrets is bank_b
        before_close = candidate.diagnostics()['native_sync_passes']
        candidate.close()
        assert candidate.diagnostics()['native_sync_passes'] == before_close
    finally:
        candidate.close()


@pytest.mark.parametrize('remaining,tables,expected', [(60., 6348, 2.),
    (60., 20000, 2.), (60., 10, .1), (.2, 6348, .05), (-1., 6348, 0.)])
def test_native_publication_reserve_is_bounded_inside_existing_allowance(remaining, tables, expected):
    assert native_handoff_reserve(remaining, tables) == pytest.approx(expected)
    assert 0 <= native_handoff_reserve(remaining, tables) <= max(0., remaining)*.25


def test_run_passes_reduced_native_budget_without_extending_caller_deadline(monkeypatch):
    candidate = make(max_raises=0, threads=1)
    try:
        candidate._register(None)
        captured = []
        def no_work(handle, cards, card_count, count, seconds, out, abort_seat, abort_card):
            captured.append(seconds)
            return 0
        monkeypatch.setattr(candidate.native_library, 'hunl_combined_run', no_work)
        now = 12345.
        monkeypatch.setattr('hunl_escher.combined_range_search.time.monotonic', lambda: now)
        candidate.deadline = now+60.
        original_deadline = candidate.deadline
        candidate._run_native(1)
        expected = native_handoff_reserve(60., len(candidate._native_tables))
        assert captured == [60.-expected]
        assert candidate.deadline == original_deadline
        assert candidate.diagnostics()['native_handoff_reserve_seconds'] == expected
    finally:
        candidate.close()
