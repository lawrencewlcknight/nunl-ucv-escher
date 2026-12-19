"""Card-parallel numerical parity, complete-sweep publication and bounded teams."""
import gc
import time
import weakref

import numpy as np
import pytest

from hunl_escher.card_parallel_range_search import CardParallelRangeSearch, verify_backend, warmup_compiled
from hunl_escher.combined_range_search import CombinedRangeSearch
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS
from hunl_escher.range_search import RangeSearchLimit


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [i for i, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([7. if i == 1 else 1. for i in legal])
        return dict(zip(legal, weights / weights.sum()))


def public_state(street=2, actor=0, holes=(48, 49, 0, 1)):
    state = load_hunl_game().new_initial_state()
    for card in holes:
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(state._cards) < (9 if street == 3 else 8):
        state.apply_native_action(next(board)) if state.is_chance_node() else state.apply_action(1)
    if state.current_player() != actor:
        state.apply_action(1)
    return state


def make(cls=CardParallelRangeSearch, *, street=2, state=None, reach=None, **kwargs):
    state = public_state(street) if state is None else state
    if reach is None:
        reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    kwargs.setdefault('batch_size', 48 if street == 2 else 1)
    return cls(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


def same_learning(candidate, reference):
    assert candidate.iterations == reference.iterations
    assert candidate.nodes.keys() == reference.nodes.keys()
    assert candidate.board_counts == reference.board_counts
    for key, node in candidate.nodes.items():
        other = reference.nodes[key]
        np.testing.assert_allclose(node.regrets, other.regrets, atol=3e-9, rtol=2e-11)
        np.testing.assert_allclose(node.strategy_sum, other.strategy_sum, atol=3e-9, rtol=2e-11)
        np.testing.assert_array_equal(node.default, other.default)
        assert (node.sweeps, node.average_sweeps) == (other.sweeps, other.average_sweeps)
    np.testing.assert_allclose(candidate.root_policy(), reference.root_policy(), atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize('street', [2, 3])
@pytest.mark.parametrize('threads', [12, 16])
@pytest.mark.parametrize('actor', [0, 1])
def test_fixed_work_matches_serial_cards_for_both_seats_and_allocations(street, threads, actor):
    state = public_state(street, actor)
    opts = dict(street=street, state=state, threads=threads, seed=17, max_raises=1, average_delay=2)
    candidate, reference = make(**opts), make(CombinedRangeSearch, **opts)
    try:
        for rounds in (1, 2, 3):
            candidate.advance(rounds)
            reference.advance(rounds)
            same_learning(candidate, reference)
        d = candidate.diagnostics()
        assert 1 <= d['native_peak_active_workers'] <= threads
        assert d['native_total_worker_limit'] == threads
        assert d['native_nested_worker_pools'] is False
        assert d['native_commit_copy_bytes'] == 0
        if street == 2:
            assert d['native_card_contexts'] == 4
            assert d['native_card_batches'] == 6 * 12
            assert d['native_card_scratch_bytes'] > 0
            assert d['native_parallel_card_capacity'] == 4
            assert d['completed_card_evaluations'] == 6 * 48
            assert d['completed_seat_evaluations'] == 6 * 96
            assert set(candidate.board_counts.values()) == {6}
        else:
            assert d['native_card_contexts'] == 0
            actual, expected = candidate.river_certificate(), reference.river_certificate()
            for key in ('search_expected_p0_bb', 'search_nash_conv_bb', 'blueprint_nash_conv_bb'):
                assert actual[key] == pytest.approx(expected[key], abs=3e-9)
    finally:
        candidate.close()
        reference.close()


@pytest.mark.parametrize('abort', ['first_seat', 'second_seat', 'first_card', 'middle_card', 'final_card', 'after_staging'])
@pytest.mark.parametrize('prefix', [1, 2])
def test_abort_of_parallel_batch_is_atomic_and_resume_matches_reference(abort, prefix):
    opts = dict(max_raises=0, threads=12, seed=17, average_delay=0)
    candidate, reference = make(**opts), make(CombinedRangeSearch, **opts)
    try:
        candidate.advance(prefix)
        reference.advance(prefix)
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy(), node.sweeps)
                 for key, node in candidate.nodes.items()}
        saved_policy = candidate.root_policy().copy()
        if abort in ('first_seat', 'second_seat'):
            candidate._abort_after_seat = int(abort == 'second_seat')
        else:
            candidate._abort_after_card = {'first_card': 0, 'middle_card': 17,
                'final_card': 47, 'after_staging': 48}[abort]
        d = candidate.advance(3)
        assert d['stopped_reason'] == 'deadline'
        assert d['iterations'] == prefix
        assert set(candidate.board_counts.values()) == {prefix}
        for key, (r, s, n) in saved.items():
            np.testing.assert_array_equal(candidate.nodes[key].regrets, r)
            np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, s)
            assert candidate.nodes[key].sweeps == n
        np.testing.assert_array_equal(candidate.root_policy(), saved_policy)
        candidate._abort_after_card = candidate._abort_after_seat = -1
        candidate.advance(2)
        reference.advance(2)
        same_learning(candidate, reference)
    finally:
        candidate.close()
        reference.close()


def test_single_and_four_card_contexts_are_numerically_identical_and_bounded():
    single = make(threads=1, card_workers=1, max_raises=0)
    parallel = make(threads=16, card_workers=4, max_raises=0)
    try:
        single.advance(5)
        parallel.advance(5)
        same_learning(parallel, single)
        a, b = single.diagnostics(), parallel.diagnostics()
        assert b['native_card_scratch_bytes'] == 4 * a['native_card_scratch_bytes']
        assert b['native_resident_bytes'] > a['native_resident_bytes']
        before = parallel.diagnostics()
        parallel.advance(2)
        after = parallel.diagnostics()
        for key in ('native_resident_bytes', 'native_workspace_allocations', 'native_table_allocations'):
            assert before[key] == after[key]
    finally:
        single.close()
        parallel.close()


def test_wall_deadline_cancels_inside_work_and_returns_joined_without_commit():
    candidate = make(threads=16, max_raises=1, average_delay=0)
    reference = make(CombinedRangeSearch, threads=16, max_raises=1, average_delay=0)
    try:
        candidate.advance(1)
        reference.advance(1)
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in candidate.nodes.items()}
        out = np.zeros(2, dtype=np.int64)
        begun = time.monotonic()
        status = candidate.native_library.hunl_card_parallel_run(candidate._handle,
            candidate._canonical_cards.ctypes.data, 48, 100000, .001,
            out.ctypes.data, -1, -1)
        assert status == 1 and out[0] == 0
        assert time.monotonic() - begun < 2.
        candidate._refresh_native(synchronize=True)
        for key, (r, s) in saved.items():
            np.testing.assert_array_equal(candidate.nodes[key].regrets, r)
            np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, s)
        candidate.advance(1)
        reference.advance(1)
        same_learning(candidate, reference)
    finally:
        candidate.close()
        reference.close()


def test_nonfinite_profile_never_publishes_learning():
    state = public_state()
    state.apply_action(state.decision_view().action_menu.index('all_in'))
    solver = make(state=state, threads=16, max_raises=0)
    try:
        solver.advance(1)
        solver.root.regrets[:] = np.finfo(np.float64).max
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in solver.nodes.items()}
        result = solver.advance(1)
        assert result['stopped_reason'] == 'nonfinite_update' and result['iterations'] == 1
        for key, (r, s) in saved.items():
            np.testing.assert_array_equal(solver.nodes[key].regrets, r)
            np.testing.assert_array_equal(solver.nodes[key].strategy_sum, s)
    finally:
        solver.close()


def test_memory_admission_covers_card_scratch_and_keeps_exported_storage_alive():
    with pytest.raises(RangeSearchLimit):
        make(max_memory_bytes=1)
    solver = make(threads=12, max_raises=0)
    solver.max_memory_bytes = solver._admit(0)
    assert solver.advance(1)['stopped_reason'] == 'structural_limit'
    assert solver.iterations == 0
    solver.close()
    solver = make(threads=12, max_raises=0)
    solver.advance(1)
    view = np.asarray(solver.root.regrets)
    expected = view.copy()
    owner = weakref.ref(solver._native_owner)
    solver.close()
    del solver
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(view, expected)
    del view
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize('card_workers', [0, 5, 1.5, True])
def test_card_workers_configuration_rejects_unbounded_or_ambiguous_values(card_workers):
    with pytest.raises(ValueError, match='card_workers'):
        make(card_workers=card_workers)


def test_turn_requires_complete_public_enumeration():
    with pytest.raises(ValueError, match='48 public cards'):
        make(batch_size=1)


def test_native_verification_includes_both_production_allocations_and_direct_blockers():
    result = verify_backend()
    assert result['status'] == 'VERIFIED'
    assert result['admission_reference']['completed_full_sweeps'] == 64
    assert any('threads_12' in c for c in result['checks'])
    assert any('threads_16' in c for c in result['checks'])
    metadata = warmup_compiled()
    assert metadata['max_threads'] == 16
    assert metadata['max_concurrent_cards'] == 4


@pytest.mark.parametrize('actor', [0, 1])
def test_production_two_raise_tree_matches_after_sixty_four_sweeps(actor):
    """Exercise accumulated shared-table reductions in the actual raise cap."""
    # A raised preflop pot retains actual multi-raise turn branches while
    # avoiding an enormous unraised200bb tree in the regression suite.
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    state.apply_street_raise_to(4000)
    state.apply_action(1)
    board = iter((12, 17, 22, 27))
    while len(state._cards) < 8:
        state.apply_native_action(next(board)) if state.is_chance_node() else state.apply_action(1)
    if state.current_player() != actor:
        state.apply_action(1)
    opts = dict(state=state, threads=16, seed=31, max_raises=2, average_delay=16)
    candidate, reference = make(**opts), make(CombinedRangeSearch, **opts)
    try:
        # Resumed calls cross averaging activation and bank parities. Bound
        # every check so unexpectedly slow hardware cannot hang the suite.
        deadline = time.monotonic() + 60.
        for count in (17, 47):
            candidate.advance(count, deadline=deadline)
            reference.advance(count, deadline=deadline)
            same_learning(candidate, reference)
        assert candidate.iterations == 64
        assert set(candidate.board_counts.values()) == {64}
        assert candidate.diagnostics()['completed_seat_evaluations'] == 64 * 96
    finally:
        candidate.close()
        reference.close()
