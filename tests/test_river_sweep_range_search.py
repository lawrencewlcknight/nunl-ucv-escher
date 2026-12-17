"""Full enumeration, blocker normalization, bounded work and atomic learning."""
import copy
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS
from hunl_escher.parallel_range_search import ParallelRangeSearch
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.river_sweep_range_search import RiverSweepRangeSearch, verify_backend, warmup_compiled
from hunl_escher.search_cfr import SearchBudgetExpired


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [i for i, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([7. if action == 1 else 1. for action in legal])
        return dict(zip(legal, weights / weights.sum()))


def public_state(street=2, *, facing_all_in=False):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(state._cards) < (9 if street == 3 else 8):
        state.apply_native_action(next(board)) if state.is_chance_node() else state.apply_action(1)
    if facing_all_in:
        view = state.decision_view()
        state.apply_action(view.action_menu.index("all_in"))
    return state


def make(*, cls=RiverSweepRangeSearch, street=2, facing_all_in=False, **kwargs):
    state = public_state(street, facing_all_in=facing_all_in)
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    kwargs.setdefault("threads", 1)
    kwargs.setdefault("max_raises", 0)
    kwargs.setdefault("average_delay", 0)
    return cls(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


def serial_reference(search):
    """Python traversal, independent of compiled batching/reduction/commit."""
    profile, expected = {}, {}
    own = search.kernels[search.board].valid.astype(float)
    for card in sorted(search.board_counts):
        for player in (0, 1):
            pending = {}
            search._walk(search.root, player, own, search.reach[1-player], profile, card, pending)
            for key, arrays in pending.items():
                if key not in expected:
                    expected[key] = tuple(a.copy() / 48. for a in arrays)
                else:
                    for total, array in zip(expected[key], arrays):
                        total[:] += array / 48.
    return expected


def assert_updates_equal(actual, expected, *, exact=False):
    assert actual.keys() == expected.keys()
    for key in actual:
        for a, b in zip(actual[key], expected[key]):
            if exact:
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("facing_all_in", [False, True])
def test_full48_matches_independent_serial_frozen_reference(facing_all_in):
    search = make(facing_all_in=facing_all_in, threads=3, max_raises=0 if facing_all_in else 1)
    try:
        cards, actual = search._batch()
        assert cards == sorted(search.board_counts)
        assert len(cards) == len(set(cards)) == 48
        assert_updates_equal(actual, serial_reference(search))
        assert not any(n.regrets.any() or n.strategy_sum.any() for n in search.nodes.values())
    finally:
        search.close()


def test_two_signed_linear_commits_equal_independent_reference_and_honest_counters():
    search = make(facing_all_in=True, threads=2)
    reference = make(facing_all_in=True)
    try:
        for t in (1, 2):
            expected = serial_reference(reference)
            for key, (delta, average) in expected.items():
                reference.nodes[key].regrets += t * delta
                reference.nodes[key].strategy_sum += t * average
            result = search.advance(1)
            for key, node in search.nodes.items():
                np.testing.assert_allclose(node.regrets, reference.nodes[key].regrets, atol=2e-11)
                np.testing.assert_allclose(node.strategy_sum, reference.nodes[key].strategy_sum, atol=2e-11)
                assert node.sweeps == node.average_sweeps == t
            assert result["iterations"] == result["root_sweeps"] == result["completed_full_sweeps"] == t
            assert result["public_card_evaluations"] == result["completed_card_evaluations"] == 48 * t
            assert result["completed_seat_evaluations"] == 96 * t
            assert set(search.board_counts.values()) == {t}
            assert set(search.sample_draw_counts.values()) == {t}
            assert result["aborted_full_sweeps"] == 0
        assert (search.root.regrets < 0).any(), "Turn regret updates must remain signed"
    finally:
        search.close()
        reference.close()


def test_one_and_twelve_threads_and_reversed_input_are_identical():
    one, twelve = make(), make(threads=12, chunk_size=12)
    try:
        _, serial = one._batch()
        _, parallel = twelve._batch(cards=list(reversed(twelve.board_counts)))
        assert_updates_equal(parallel, serial, exact=True)
        diagnostics = twelve.diagnostics()
        assert 1 <= diagnostics["native_peak_active_workers"] <= 12
        assert diagnostics["peak_chunk_cards"] == 12
        assert diagnostics["seat_work_finished"] == 96
        # The same persistent native pool serves subsequent sweeps.
        pool = twelve._pool
        twelve.advance(1)
        assert twelve._pool == pool
    finally:
        one.close()
        twelve.close()


def test_44_river_normalization_and_prechance_fold_are_exact():
    search = make(facing_all_in=True)
    try:
        hero = HANDS.index((48, 49))
        villain = HANDS.index((0, 1))
        opponent = np.zeros(len(HANDS))
        opponent[villain] = 1.
        valid_rivers = []
        total = 0.
        for card in sorted(search.board_counts):
            kernel = search._kernel((*search.board, card))
            mass = kernel.compatible_mass(opponent)[hero]
            if mass:
                valid_rivers.append(card)
            total += (48. / 44.) * mass / 48.
        assert len(valid_rivers) == 44
        assert total == pytest.approx(1., abs=2e-15)
        cards, updates = search._batch()
        node = search.root
        fold_column = node.actions.index(0)
        own = search.kernels[search.board].valid.astype(float)
        profile, pending = {}, {}
        expected_fold = (-node.children[0].spent[node.player] / 100.
                         * search.kernels[search.board].compatible_mass(search.reach[1-node.player]))
        mean_values = np.zeros(len(HANDS))
        for card in cards:
            mean_values += search._walk(node, node.player, own, search.reach[1-node.player],
                                        profile, card, pending) / 48.
        # Q(fold)=regret(fold)+V; folding ends before chance, so it is neither
        # multiplied by 48 nor by 48/44 nor reduced to 44 of the 48 cards.
        np.testing.assert_allclose(updates[node.context][0][:, fold_column] + mean_values,
                                   expected_fold, atol=2e-11)
    finally:
        search.close()


def snapshot(search):
    return {"rng": copy.deepcopy(search.rng.bit_generator.state),
            "iterations": search.iterations, "public_samples": search.public_samples,
            "boards": search.board_counts.copy(), "draws": search.sample_draw_counts.copy(),
            "nodes": {k: (n.regrets.copy(), n.strategy_sum.copy(), n.sweeps, n.average_sweeps)
                      for k, n in search.nodes.items()}}


def assert_unchanged(search, before):
    assert search.rng.bit_generator.state == before["rng"]
    assert search.iterations == before["iterations"]
    assert search.public_samples == before["public_samples"]
    assert search.board_counts == before["boards"]
    assert search.sample_draw_counts == before["draws"]
    for key, node in search.nodes.items():
        if key in before["nodes"]:
            r, a, sweeps, averages = before["nodes"][key]
            np.testing.assert_array_equal(node.regrets, r)
            np.testing.assert_array_equal(node.strategy_sum, a)
            assert (node.sweeps, node.average_sweeps) == (sweeps, averages)
        else:
            assert not node.regrets.any() and not node.strategy_sum.any()
            assert node.sweeps == node.average_sweeps == 0


@pytest.mark.parametrize("failure,reason", [(SearchBudgetExpired, "deadline"),
                                           (RangeSearchLimit, "structural_limit"),
                                           (FloatingPointError, "nonfinite_update")])
def test_late_card_second_seat_failure_discards_all_learning(failure, reason, monkeypatch):
    search = make(threads=1)
    try:
        search.advance(1)
        before = snapshot(search)
        original = search._compiled_walk
        calls = 0
        def fail_late(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 96:
                raise failure()
            return original(*args, **kwargs)
        monkeypatch.setattr(search, "_compiled_walk", fail_late)
        result = search.advance(1)
        assert result["stopped_reason"] == reason
        assert_unchanged(search, before)
        assert result["completed_full_sweeps"] == 1
        assert result["aborted_completed_card_work"] == 47
        assert result["aborted_completed_seat_work"] == 95
        assert result["aborted_full_sweeps"] == 1
        assert search._sweep_reserve_bytes == 0
    finally:
        search.close()


def test_real_deadline_on_final_seat_discards_complete_previous_cards(monkeypatch):
    search = make(threads=1)
    try:
        before = snapshot(search)
        original = search._compiled_walk
        calls = 0
        def expire(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 96:
                search.deadline = time.monotonic() - .001
            return original(*args, **kwargs)
        monkeypatch.setattr(search, "_compiled_walk", expire)
        assert search.advance(1)["stopped_reason"] == "deadline"
        assert_unchanged(search, before)
    finally:
        search.close()


def test_nonfinite_last_card_result_never_reaches_live_learning(monkeypatch):
    search = make(threads=2)
    try:
        before = snapshot(search)
        original = search._compiled_walk
        final_card = max(search.board_counts)
        def corrupt(packed, player, *args, **kwargs):
            values, pending = original(packed, player, *args, **kwargs)
            if packed is search._packed.get(final_card) and player == 1:
                next(iter(pending.values()))[0].flat[0] = np.nan
            return values, pending
        monkeypatch.setattr(search, "_compiled_walk", corrupt)
        result = search.advance(1)
        assert result["stopped_reason"] == "nonfinite_update"
        assert_unchanged(search, before)
        assert result["aborted_completed_card_work"] == 48
    finally:
        search.close()


def test_memory_bound_covers_accumulated_reduction_and_only_current_chunk(monkeypatch):
    search = make(threads=3, chunk_size=2)
    try:
        before = snapshot(search)
        packed = [search._pack(card) for card in search.board_counts]
        single = max(search._working_bytes(item) for item in packed)
        persistent = search._admit(0)
        previous_peak = search._peak_memory
        # Enough for a chunk, but not all reduced and eventual commit arrays.
        search.max_memory_bytes = persistent + 2 * single
        result = search.advance(1)
        assert result["stopped_reason"] == "structural_limit"
        assert_unchanged(search, before)
        assert result["peak_chunk_cards"] <= 2
        assert result["peak_chunk_working_bytes"] <= 2 * single
        assert result["peak_accounted_memory_bytes"] <= max(previous_peak, search.max_memory_bytes)
        search.max_memory_bytes = 16 * 1024**3
        result = search.advance(1)
        assert result["completed_full_sweeps"] == 1
        assert result["peak_chunk_cards"] == 2
        assert result["peak_chunk_working_bytes"] < sum(search._working_bytes(p) for p in packed)
        assert result["peak_reduction_bytes"] > 0
    finally:
        search.close()


def test_post_enumeration_commit_failure_is_atomic(monkeypatch):
    search = make()
    try:
        before = snapshot(search)
        original = search._batch
        def fail_commit(*args, **kwargs):
            result = original(*args, **kwargs)
            search.deadline = time.monotonic() - .001
            return result
        monkeypatch.setattr(search, "_batch", fail_commit)
        result = search.advance(1)
        assert result["stopped_reason"] == "deadline"
        assert result["aborted_completed_seat_work"] == 96
        assert_unchanged(search, before)
    finally:
        search.close()


def test_commit_reuses_owned_reduction_buffers_without_aliasing_live_tables(monkeypatch):
    search = make()
    try:
        original = search._batch
        captured = {}
        def capture(*args, **kwargs):
            cards, updates = original(*args, **kwargs)
            for key, arrays in updates.items():
                node = search.nodes[key]
                for array in arrays:
                    assert array.flags.owndata
                    assert not any(np.shares_memory(array, live)
                                   for live in (node.regrets, node.strategy_sum, node.default))
            captured.update(updates)
            return cards, updates
        monkeypatch.setattr(search, "_batch", capture)
        result = search.advance(1)
        assert result["completed_full_sweeps"] == 1
        for key, (regrets, sums) in captured.items():
            assert search.nodes[key].regrets is regrets
            assert search.nodes[key].strategy_sum is sums
    finally:
        search.close()


def test_expiry_after_some_owned_buffers_are_staged_never_changes_live_learning(monkeypatch):
    search = make()
    try:
        search.advance(1)
        before = snapshot(search)
        original_batch, original_check = search._batch, search._check
        staging = False
        staged_checks = 0
        def begin_staging(*args, **kwargs):
            nonlocal staging
            result = original_batch(*args, **kwargs)
            staging = True
            return result
        def expire_after_two_staged_nodes():
            nonlocal staged_checks
            if staging:
                staged_checks += 1
                if staged_checks == 3:
                    raise SearchBudgetExpired()
            original_check()
        monkeypatch.setattr(search, "_batch", begin_staging)
        monkeypatch.setattr(search, "_check", expire_after_two_staged_nodes)
        assert search.advance(1)["stopped_reason"] == "deadline"
        assert staged_checks == 3
        assert_unchanged(search, before)
    finally:
        search.close()


def test_river_is_identical_to_parent_cfr_plus_and_certificate():
    reference = make(cls=ParallelRangeSearch, street=3, threads=2, max_raises=1)
    search = make(street=3, threads=2, max_raises=1)
    try:
        reference.advance(4)
        search.advance(4)
        for key, node in search.nodes.items():
            np.testing.assert_array_equal(node.regrets, reference.nodes[key].regrets)
            np.testing.assert_array_equal(node.strategy_sum, reference.nodes[key].strategy_sum)
        for key in ("search_expected_p0_bb", "search_nash_conv_bb", "blueprint_nash_conv_bb"):
            assert search.river_certificate()[key] == reference.river_certificate()[key]
        assert search.diagnostics()["completed_full_sweeps"] == 0
    finally:
        search.close()
        reference.close()


@pytest.mark.parametrize("kwargs", [{"batch_size": 1}, {"chunk_size": 0},
                                     {"threads": 2, "chunk_size": 3}])
def test_invalid_full_sweep_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


def test_partial_or_duplicate_public_card_batch_is_rejected():
    search = make()
    try:
        with pytest.raises(ValueError):
            search._batch(cards=[next(iter(search.board_counts))] * 48)
        with pytest.raises(ValueError):
            search._batch(count=12)
    finally:
        search.close()


def test_startup_preflight_checks_full_enumeration_and_blockers():
    assert warmup_compiled()["compiled_backend"] == "cpp17_coordinated_full48river"
    result = verify_backend()
    assert result["status"] == "VERIFIED"
    assert result["public_cards_checked"] == 48
    assert result["compatible_deal_rivers"] == 44
    assert "full48_both_seats_match_serial_numpy" in result["checks"]
    assert result["maximum_absolute_error"] < 1e-11
    reference = result["admission_reference"]
    assert reference["status"] == "VERIFIED"
    assert reference["admission_sweeps"] == 64
    assert reference["comparison_sweeps"] == 256
    assert reference["maximum_policy_error"] < 1e-11
    assert reference["qualification"] == "numerical_fixture_only_not_playing_strength"
