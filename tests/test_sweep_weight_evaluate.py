"""Fixed-work checkpoints, private-state disposal, and bounded diagnostic work."""
from collections import deque
import json
from queue import Empty
import time

import numpy as np
import pytest

from hunl_escher import sweep_weight_evaluate as evaluator
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY
from hunl_escher.sweep_weight_rollouts import RootActionValues


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


class MutableSolver:
    """Native-style cumulative counters and a reused root output buffer."""
    def __init__(self, corrupt=None):
        self.actions = (0, 2)
        self.total = 0
        self.calls = []
        self.rows = np.zeros((len(HANDS), 2))
        self.corrupt = corrupt

    def advance(self, count, *, deadline):
        self.calls.append(count)
        self.total += count
        self.rows[:, 0] = self.total / 1024
        self.rows[:, 1] = 1 - self.rows[:, 0]
        result = dict(iterations=self.total, completed_full_sweeps=self.total,
            turn_board_counts={i: self.total for i in range(48)},
            completed_card_evaluations=48 * self.total,
            completed_seat_evaluations=96 * self.total, stopped_reason="iteration_limit")
        if self.corrupt:
            self.corrupt(result)
        return result

    def root_policy(self):
        return self.rows


def test_cumulative_snapshots_copy_mutable_native_rows_and_expand_full_actions():
    solver, published = MutableSolver(), []
    snapshots, records = evaluator.collect_snapshots(solver, (64, 128, 512),
        deadline=time.monotonic() + 10, actions=(0, 1, 2), emit=published.append)
    assert solver.calls == [64, 64, 384]
    assert [item["sweep_budget"] for item in published] == [64, 128, 512]
    for budget in (64, 128, 512):
        assert snapshots[budget][0].tolist() == [budget / 1024, 0., 1 - budget / 1024]
        assert not snapshots[budget].flags.writeable
        assert not np.shares_memory(snapshots[budget], solver.rows)
        assert records[budget]["completed_sweeps"] == budget
    before = snapshots[64].copy()
    solver.rows[:] = .5
    np.testing.assert_array_equal(snapshots[64], before)
    assert len({record["learned_root_sha256"] for record in records.values()}) == 3


@pytest.mark.parametrize("corrupt", [
    lambda d: d.update(completed_full_sweeps=63),
    lambda d: d.update(iterations=63),
    lambda d: d["turn_board_counts"].pop(47),
    lambda d: d["turn_board_counts"].update({0: 63}),
    lambda d: d.update(completed_card_evaluations=48 * 64 - 1),
    lambda d: d.update(completed_seat_evaluations=96 * 64 - 1),
])
def test_partial_sweep_or_unbalanced_coverage_is_rejected_without_fallback(corrupt):
    solver, published = MutableSolver(corrupt), []
    with pytest.raises(evaluator.PositionIncomplete, match="Required 64 complete sweeps"):
        evaluator.collect_snapshots(solver, (64, 128), deadline=time.monotonic() + 10,
            actions=(0, 1, 2), emit=published.append)
    assert solver.calls == [64]
    assert published == []


def test_nonfinite_learning_and_invalid_budget_fail_before_policy_publication():
    solver = MutableSolver(lambda d: d.update(completed_full_sweeps=0, stopped_reason="nonfinite_update"))
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        evaluator.collect_snapshots(solver, (64,), deadline=time.monotonic() + 10, actions=(0, 2))
    solver = MutableSolver()
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluator.collect_snapshots(solver, (64, 64), deadline=time.monotonic() + 10, actions=(0, 2))
    assert solver.calls == [64]


def test_zero_policy_rows_are_allowed_only_for_explicitly_board_blocked_holdings():
    class BlockedRowSolver(MutableSolver):
        def root_policy(self):
            self.rows[0] = 0.
            return self.rows
    valid = np.ones(len(HANDS), dtype=bool)
    valid[0] = False
    snapshots, _ = evaluator.collect_snapshots(BlockedRowSolver(), (64,),
        deadline=time.monotonic() + 10, actions=(0, 2), valid=valid)
    assert snapshots[64][0].sum() == 0.
    with pytest.raises(ValueError, match="Invalid learned root probabilities"):
        evaluator.collect_snapshots(BlockedRowSolver(), (64,),
            deadline=time.monotonic() + 10, actions=(0, 2))
    valid[1], valid[0] = False, True
    with pytest.raises(ValueError, match="Invalid learned root probabilities"):
        evaluator.collect_snapshots(BlockedRowSolver(), (64,),
            deadline=time.monotonic() + 10, actions=(0, 2), valid=valid)


def test_fixed_mixtures_reuse_identical_panel_and_do_not_change_learned_arrays():
    panel = RootActionValues(np.array([0, 1, 2, 3]), (0, 1, 2),
        np.array([[2., -1., 10.], [1., 3., -1.], [7., 1., 12.], [-5., 6., 10.]]),
        dict(draw_sha256="a" * 64))
    prior = np.zeros((len(HANDS), 3))
    prior[:, 1] = 1.
    solver = MutableSolver()
    snapshots, records = evaluator.collect_snapshots(solver, (64, 128, 512),
        deadline=time.monotonic() + 10, actions=panel.actions)
    saved = {budget: value.copy() for budget, value in snapshots.items()}
    rows = evaluator.score_factorial(panel, prior, snapshots, records,
        position_id=7, mixtures=(0., .5, 2 / 3, .875, 1.))
    assert len(rows) == 15
    assert {row["heldout_draw_sha256"] for row in rows} == {"a" * 64}
    for budget in snapshots:
        subset = [row for row in rows if row["sweep_budget"] == budget]
        pure = next(row for row in subset if row["mixture"] == 1.)
        for row in subset:
            assert row["gain_bb_per_position"] == pytest.approx(row["mixture"] * pure["gain_bb_per_position"])
            assert row["mc_standard_error_bb"] == pytest.approx(row["mixture"] * pure["mc_standard_error_bb"])
            assert row["root_policy_tv_from_blueprint"] == pytest.approx(row["mixture"])
            assert row["samples"] == 4 and row["fixed_mixture"]
        assert len({row["learned_root_sha256"] for row in subset}) == 1
        np.testing.assert_array_equal(snapshots[budget], saved[budget])
        assert not snapshots[budget].flags.writeable
    assert np.all(prior[:, 1] == 1.)


@pytest.mark.parametrize("position_id", [0, 1])
def test_real_game_selected_actor_and_public_posterior_discard_original_cards(position_id):
    position = evaluator.sample_turn_position(load_hunl_game(), Uniform(),
        position_id=position_id, seed=2, deadline=time.monotonic() + 30)
    view, metadata = position.public.decision_view(), position.metadata
    assert view.street == 2 and view.actor == position_id % 2
    assert view.stacks[view.actor] > 0 and sum(view.legal_mask) >= 2
    available = [card for card in range(52) if card not in view.board_cards]
    assert list(position.public._cards[:4]) == available[:4]
    assert metadata["original_private_cards_discarded"] and metadata["range_floor"] == 0.
    assert "hole_cards" not in metadata and "private_cards" not in metadata
    blocked = np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    assert np.all(position.reach[:, blocked] == 0.)
    np.testing.assert_allclose(position.reach[:, ~blocked], 1 / np.count_nonzero(~blocked), atol=1e-15)
    assert not position.reach.flags.writeable
    repeated = evaluator.sample_turn_position(load_hunl_game(), Uniform(),
        position_id=position_id, seed=2, deadline=time.monotonic() + 30)
    assert repeated.metadata == metadata


def test_full_root_policy_keeps_legal_minimum_raise_and_double_pot_actions():
    position = evaluator.sample_turn_position(load_hunl_game(), Uniform(),
        position_id=1, seed=2, deadline=time.monotonic() + 30)
    view = position.public.decision_view()
    oracle = evaluator.ParallelBlueprintOracle(Uniform(), 100000, {})
    actions, rows = evaluator.full_root_rows(view, oracle)
    assert actions == tuple(a for a, legal in enumerate(view.legal_mask) if legal)
    assert "min_raise" in {view.action_menu[a] for a in actions}
    np.testing.assert_allclose(rows, 1 / len(actions))


class FakeProcess:
    def __init__(self, *, target=None, args=(), **kwargs):
        self.target, self.args = target, args
        self.alive, self.exitcode, self.terminated, self.killed = False, None, False, False
        self.joins = []

    def start(self):
        self.alive = True
        worker_id, _, _, messages, cpus, _, _ = self.args
        messages.put((worker_id, "ready", dict(cpu_affinity=cpus)))

    def join(self, timeout):
        self.joins.append(timeout)

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive, self.exitcode = False, -15

    def kill(self):
        self.killed = True
        self.alive, self.exitcode = False, -9


class FakeQueue:
    def __init__(self):
        self.items, self.sent, self.closed = deque(), [], False

    def put(self, item):
        self.items.append(item)
        self.sent.append(item)

    def get(self, timeout=None):
        if not self.items:
            raise Empty
        return self.items.popleft()

    def close(self):
        self.closed = True

    def cancel_join_thread(self):
        pass


class FakeContext:
    def __init__(self):
        self.processes, self.queues = [], []

    def Process(self, **kwargs):
        process = FakeProcess(**kwargs)
        self.processes.append(process)
        return process

    def Queue(self):
        queue = FakeQueue()
        self.queues.append(queue)
        return queue


def test_parent_deadline_stops_unresponsive_workers_and_reports_incomplete_without_replacements(tmp_path, monkeypatch):
    from hunl_escher import checkpointing
    context = FakeContext()
    ticks = iter(np.arange(0., 100., .05))
    monkeypatch.setattr(evaluator.time, "monotonic", lambda: float(next(ticks)))
    monkeypatch.setattr(evaluator.mp, "get_context", lambda _: context)
    monkeypatch.setattr(evaluator, "verify_native", lambda *args, **kwargs: dict(status="VERIFIED"))
    monkeypatch.setattr(evaluator, "worker_cpu_sets", lambda *args, **kwargs:
        [list(range(12)), list(range(12, 24))], raising=False)
    monkeypatch.setattr(evaluator.os, "sched_getaffinity", lambda _: set(range(24)), raising=False)
    monkeypatch.setattr(checkpointing, "sha256_file", lambda _: evaluator.benchmark_profile(368)["policy_sha256"])
    result = evaluator.run_experiment(tmp_path / "p368.pkl", tmp_path / "analysis", max_seconds=2.)
    assert result["status"] == "INCOMPLETE" and result["workers_stopped"]
    assert result["independent_observations"] == 0
    assert result["complete_factorial_positions"] == 0
    assert len(context.processes) == 2 and all(p.terminated for p in context.processes)
    assert all(p.joins for p in context.processes)
    assert all(queue.closed for queue in context.queues)
    tasks = [item for queue in context.queues[1:] for item in queue.sent if item is not None]
    assert [item[0] for item in tasks] == [0, 1]
    assert all(record["status"] == "INCOMPLETE" for record in result["position_records"])
    assert (tmp_path / "analysis" / "summary.json").exists()
    assert (tmp_path / "analysis" / "measurements.jsonl").read_text() == ""


def test_stop_escalates_to_kill_and_does_not_claim_stuck_worker_stopped():
    process = FakeProcess()
    process.alive = True
    process.terminate = lambda: None
    assert evaluator._stop([process])
    assert process.killed and process.joins == [2., 5., 5.]
    process.alive = True
    process.kill = lambda: None
    assert not evaluator._stop([process])


def factorial_rows(position_id, samples):
    result = []
    for budget in (64, 128, 512):
        for weight in (0., .5, 2 / 3, .875, 1.):
            gain = weight * budget / 128
            result.append(dict(position_id=position_id, sweep_budget=budget, mixture=weight,
                completed_budget=True, samples=samples, value_bb_per_position=-2 + gain,
                gain_bb_per_position=gain, mc_standard_error_bb=weight * .1,
                root_policy_tv_from_blueprint=weight * .2, solve_seconds=budget / 10,
                heldout_draw_sha256="a" * 64, learned_root_sha256=f"{budget:064x}"))
    return result


@pytest.mark.parametrize("finished_status,expected_status,expected_rows", [
    (None, "INCOMPLETE", 0), ("COMPLETE", "COMPLETE", 15), ("INCOMPLETE", "FAILED", 0),
])
def test_parent_publishes_entire_factorial_only_after_matching_complete_event(
        tmp_path, monkeypatch, finished_status, expected_status, expected_rows):
    """Measurements can reach the parent before the worker's final validation."""
    from hunl_escher import checkpointing

    class ScriptedProcess(FakeProcess):
        def start(self):
            super().start()
            worker_id, _, tasks, messages, _, _, design = self.args
            original_put = tasks.put
            def put(item):
                original_put(item)
                if item is None:
                    return
                position_id, _ = item
                messages.put((worker_id, "position", dict(position_id=position_id, status="SOLVING")))
                messages.put((worker_id, "measurements", factorial_rows(position_id, design["samples"])))
                if finished_status is not None:
                    messages.put((worker_id, "finished", dict(position_id=position_id, status=finished_status)))
            tasks.put = put

    class ScriptedContext(FakeContext):
        def Process(self, **kwargs):
            process = ScriptedProcess(**kwargs)
            self.processes.append(process)
            return process

    context = ScriptedContext()
    ticks = iter(np.arange(0., 100., .02))
    monkeypatch.setattr(evaluator.time, "monotonic", lambda: float(next(ticks)))
    monkeypatch.setattr(evaluator.mp, "get_context", lambda _: context)
    monkeypatch.setattr(evaluator, "verify_native", lambda *args, **kwargs: dict(status="VERIFIED"))
    monkeypatch.setattr(evaluator, "worker_cpu_sets", lambda *args, **kwargs: [list(range(12))])
    monkeypatch.setattr(checkpointing, "sha256_file", lambda _: evaluator.benchmark_profile(368)["policy_sha256"])
    design = dict(evaluator.DIAGNOSTIC_DESIGN, positions=1, samples=4)
    report = evaluator.run_experiment(tmp_path / "p368.pkl", tmp_path / "analysis",
        workers=1, threads=12, max_seconds=3., design=design)
    assert report["status"] == expected_status
    assert report["workers_stopped"]
    assert report["independent_observations"] == int(expected_rows > 0)
    assert len(report["raw_cells"]) == expected_rows
    journal = (tmp_path / "analysis" / "measurements.jsonl").read_text().splitlines()
    assert len(journal) == expected_rows
    if expected_rows:
        assert [json.loads(line) for line in journal] == factorial_rows(0, 4)
        assert report["position_records"][0]["status"] == "COMPLETE"
    else:
        assert report["position_records"][0]["status"] == "INCOMPLETE"
    assert all(process.terminated for process in context.processes)


def test_worker_keeps_completed_checkpoints_when_later_scoring_is_incomplete(monkeypatch):
    from hunl_escher import checkpointing
    import torch
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(checkpointing, "LoadedHUNLPolicy", lambda *args: Uniform())
    monkeypatch.setattr(evaluator.os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(evaluator.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(evaluator, "sample_turn_position", lambda *args, **kwargs:
        evaluator.TurnPosition(None, np.empty((0,)), dict(public_root_sha256="c" * 64)))
    emitted = []
    def interrupted_position(*args, **kwargs):
        for budget in (64, 128):
            checkpoint = dict(sweep_budget=budget, completed_sweeps=budget,
                solve_seconds=budget / 10, learned_root_sha256=f"{budget:064x}")
            emitted.append(checkpoint)
            kwargs["emit"](checkpoint)
        raise evaluator.PositionIncomplete("Held-out panel did not finish")
    monkeypatch.setattr(evaluator, "evaluate_position", interrupted_position)
    tasks, messages = FakeQueue(), FakeQueue()
    tasks.put((0, time.monotonic() + 60))
    tasks.put(None)
    evaluator._worker(0, "unused.pkl", tasks, messages, [0, 1], 2, dict(seed=1))
    assert not any(event == "measurements" for _, event, _ in messages.sent)
    assert not any(event == "fatal" for _, event, _ in messages.sent)
    final = [value for _, event, value in messages.sent if event == "finished"]
    assert len(final) == 1 and final[0]["status"] == "INCOMPLETE"
    assert final[0]["completed_checkpoints"] == {str(item["sweep_budget"]): item for item in emitted}
    assert "Held-out panel did not finish" in final[0]["reason"]
