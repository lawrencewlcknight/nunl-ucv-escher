"""Independent duplicate groups, fixed planning, pilot exclusion and deadlines."""
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.search_evaluate import (
    ProcessGroupRunner, duplicate_group, evaluate_with_runner, freeze_plan, summarize_groups,
)


class ToyGame:
    def __init__(self):
        self.states = []

    def new_initial_state(self):
        state = ToyState()
        self.states.append(state)
        return state

    def max_game_length(self):
        return 12


class ToyState:
    def __init__(self):
        self.cards, self.actions = [], []

    def is_terminal(self):
        return len(self.actions) == 2

    def is_chance_node(self):
        return len(self.cards) < 9

    def current_player(self):
        return len(self.actions)

    def legal_actions(self):
        return [0, 1]

    def decision_view(self):
        return SimpleNamespace(player=self.current_player(), legal_mask=(1, 1))

    def apply_action(self, action):
        (self.cards if self.is_chance_node() else self.actions).append(action)

    def returns(self):
        profit = self.cards[0] - self.cards[1] + 100 * (self.actions[0] - self.actions[1])
        return [profit, -profit]


class Blueprint:
    def action_probabilities_from_view(self, view):
        return {0: 1., 1: 0.}


class Search:
    def __init__(self, seed, probabilities=None, random_draws=0):
        self.seed, self.calls, self.resets = seed, 0, 0
        self.probabilities = probabilities or {0: 0., 1: 1.}
        self.rng, self.random_draws = np.random.default_rng(seed), random_draws

    def reset_hand(self):
        self.resets += 1

    def action_probabilities(self, state):
        self.calls += 1
        self.rng.random(self.random_draws)
        return self.probabilities

    def diagnostics(self):
        return {"searched_decisions": self.calls, "fallback_reasons": {"budget": 0}}


def row(index, mean, phase="confirmatory", *, searched=2):
    return dict(group_id=index, phase=phase, complete=True,
                legs_bb=[mean - 30, mean + 30], mean_bb=mean,
                search_seats=[0, 1], search_decisions=2, baseline_decisions=2,
                diagnostics={"searched_decisions": searched})


def test_duplicate_swaps_seats_but_keeps_ordered_cards_and_search_sign():
    game, policies = ToyGame(), []

    def factory(game, blueprint, config, seed):
        policy = Search(seed)
        policies.append(policy)
        return policy

    snapshots = []
    result = duplicate_group(game, Blueprint(), factory, {}, seed=81,
        phase="confirmatory", group_id=7, progress=snapshots.append)
    assert result["complete"]
    assert result["mean_bb"] == pytest.approx(1)
    assert result["search_seats"] == [0, 1]
    assert game.states[0].cards == game.states[1].cards
    assert len(set(game.states[0].cards)) == 9
    assert game.states[0].actions == [1, 0]
    assert game.states[1].actions == [0, 1]
    assert policies[0].seed != policies[1].seed
    assert all(p.resets == 1 for p in policies)
    assert len(snapshots[0]["legs_bb"]) == 1
    assert result["diagnostics"]["searched_decisions"] == 2


def test_phase_and_group_deals_are_independent_reproducible_streams():
    games = []
    for phase, group in [("pilot", 0), ("confirmatory", 0), ("pilot", 1), ("pilot", 0)]:
        game = ToyGame()
        duplicate_group(game, Blueprint(), lambda g, b, c, s: Search(s), {},
                        seed=1, phase=phase, group_id=group)
        games.append(game)
    decks = [g.states[0].cards for g in games]
    assert decks[0] == decks[3]
    assert decks[0] != decks[1] and decks[0] != decks[2]


def test_search_randomness_does_not_advance_action_sampling_or_deals():
    results = []
    for draws in (0, 10000):
        for group in range(5):
            game = ToyGame()
            result = duplicate_group(game, Blueprint(),
                lambda g, b, c, s: Search(s, {0: .5, 1: .5}, draws), {},
                seed=9, phase="pilot", group_id=group)
            results.append(result["legs_bb"])
    assert results[:5] == results[5:]


def test_incomplete_leg_cannot_be_a_group_observation():
    game = ToyGame()
    ticks = iter([0] * 15 + [10] * 100)
    result = duplicate_group(game, Blueprint(), lambda g, b, c, s: Search(s), {},
        seed=1, phase="pilot", group_id=0, deadline=5, clock=lambda: next(ticks))
    assert not result["complete"]
    assert len(result["legs_bb"]) == 1
    with pytest.raises(ValueError, match="complete duplicate"):
        summarize_groups([result])


def test_summary_uses_group_average_and_between_group_se():
    result = summarize_groups([row(0, 1), row(1, 3)])
    assert result["completed_hands"] == 4
    assert result["result"]["bb_per_100"] == pytest.approx(200)
    assert result["result"]["standard_error_bb100"] == pytest.approx(100)
    assert result["result"]["observations"] == [2]
    assert result["result"]["confidence"] == .95
    with pytest.raises(ValueError, match="Duplicate group"):
        summarize_groups([row(0, 1), row(0, 3)])


def test_plan_depends_on_variance_and_throughput_not_pilot_winrate():
    pilot = np.array([-1, 1] * 8, dtype=float)
    arguments = dict(pilot_seconds=10, remaining_seconds=100000)
    positive = freeze_plan(pilot + 1000, **arguments)
    negative = freeze_plan(pilot - 1000, **arguments)
    assert positive == negative
    assert positive["selected"] == 20000
    assert positive["power_limited"]
    assert positive["cap_reasons"] == ["maximum_groups"]
    assert positive["target_effect_bb100"] == 2
    assert positive["power"] == .8
    assert positive["estimated_detectable_effect_bb100"] > 2
    assert positive["pilot_excluded"]


def test_time_cap_and_infeasible_minimum_are_honest():
    pilot = [-10, 10] * 8
    capped = freeze_plan(pilot, pilot_seconds=16, remaining_seconds=2000)
    assert capped["selected"] == 1600
    assert capped["feasible"] and capped["power_limited"]
    assert capped["cap_reasons"] == ["maximum_groups", "wall_budget"]
    impossible = freeze_plan(pilot, pilot_seconds=16, remaining_seconds=1000)
    assert not impossible["feasible"]
    assert impossible["affordable_groups"] == 800
    assert impossible["selected"] == 0
    assert impossible["label"] == "INFEASIBLE_MINIMUM"


class FakeClock:
    time = 0.

    def __call__(self):
        return self.time


class FakeRunner:
    def __init__(self, output, clock, *, pilot=None, confirmation=None, partial=None,
                 pilot_seconds=1., confirmation_seconds=1.):
        self.output, self.clock = Path(output), clock
        self.pilot = pilot if pilot is not None else [row(i, 10000., "pilot") for i in range(2)]
        self.confirmation = confirmation
        self.partial = partial or []
        self.pilot_seconds, self.confirmation_seconds = pilot_seconds, confirmation_seconds
        self.calls, self.closed = [], False

    def collect(self, phase, count, deadline):
        self.calls.append((phase, count, deadline))
        if phase == "pilot":
            self.clock.time += self.pilot_seconds
            return dict(rows=self.pilot, partial=[], seconds=self.pilot_seconds)
        plan = json.loads((self.output / "plan.json").read_text())
        assert plan["frozen_before_confirmation"]
        assert plan["selected"] == count
        self.clock.time += self.confirmation_seconds
        return dict(rows=self.confirmation if self.confirmation is not None else
                    [row(i, 1 + 2 * i) for i in range(count)],
                    partial=self.partial, seconds=self.confirmation_seconds)

    def close(self):
        self.closed = True


def test_pilot_excluded_plan_saved_before_confirmation_and_matched_identity(tmp_path):
    output, clock = tmp_path / "evaluation", FakeClock()
    runner = FakeRunner(output, clock)
    identity = dict(checkpoint="frozen-P368.pkl", sha256="abcdef")
    report = evaluate_with_runner(runner, output, identity=identity,
        pilot_groups=2, minimum=2, maximum=2, max_seconds=10, clock=clock)
    assert runner.closed
    assert report["status"] == "COMPLETE"
    assert report["pilot"]["result"]["bb_per_100"] == 1000000
    assert not report["pilot"]["result"]["confirmatory"]
    assert report["result"]["bb_per_100"] == pytest.approx(200)
    assert report["completed_groups"] == 2 and report["completed_hands"] == 4
    assert report["missing_groups"] == 0
    assert len(runner.calls) == 2
    design = json.loads((output / "design.json").read_text())
    assert design["arms"]["search"] == design["arms"]["no_search"] == identity
    assert design["effect_bb100"] == 2 and design["confidence"] == .95
    assert {p.name for p in output.iterdir()} == {
        "design.json", "pilot.json", "plan.json", "report.json",
        "confirmatory.json", "pilot.jsonl", "confirmatory.jsonl"}


@pytest.mark.parametrize("mode", ["opponent", "both"])
def test_report_identifies_continuation_game_without_changing_baseline(tmp_path, mode):
    output, clock = tmp_path / "evaluation", FakeClock()
    runner = FakeRunner(output, clock)
    identity = dict(checkpoint="frozen-P368.pkl", sha256="abcdef")
    report = evaluate_with_runner(runner, output, identity=identity,
        config={"continuation_players": mode}, pilot_groups=2, minimum=2,
        maximum=2, max_seconds=10, clock=clock)
    design = json.loads((output / "design.json").read_text())
    saved_report = json.loads((output / "report.json").read_text())
    assert design["arms"]["search"] == design["arms"]["no_search"] == identity
    assert report["comparison"] == design["comparison"] == saved_report["comparison"]
    assert report["comparison"]["continuation_players"] == mode
    assert report["comparison"]["continuation_bias_multiplier"] == 10
    assert report["comparison"]["baseline_arm"] == "same_frozen_blueprint_without_search"
    assert report["search_config"]["continuation_players"] == mode
    assert report["comparison"]["continuation_choice_visibility"] == (
        "simultaneous_hidden" if mode == "both" else "opponent_only")
    assert report["status"] == "COMPLETE" and report["completed_hands"] == 4


def test_invalid_continuation_mode_rejected_before_runner_or_artifacts(tmp_path):
    output, clock = tmp_path / "evaluation", FakeClock()
    runner = FakeRunner(output, clock)
    with pytest.raises(ValueError, match="continuation_players"):
        evaluate_with_runner(runner, output, identity={},
            config={"continuation_players": "public_choices"}, clock=clock)
    assert not output.exists() and not runner.calls


def test_real_search_factory_passes_both_mode_and_per_leg_seed():
    from hunl_escher.game import load_hunl_game
    from hunl_escher.search_evaluate import _search_factory
    blueprint = Blueprint()
    search = _search_factory(load_hunl_game(), blueprint,
        {"continuation_players": "both", "seed": 123}, 456)
    assert search.config.continuation_players == "both"
    assert search.config.seed == 456
    assert search.blueprint is blueprint


def test_incomplete_confirmation_reports_partial_but_ci_uses_only_whole_groups(tmp_path):
    output, clock = tmp_path / "evaluation", FakeClock()
    partial = dict(group_id=2, phase="confirmatory", complete=False, legs_bb=[9999.])
    runner = FakeRunner(output, clock, confirmation=[row(0, 1), row(1, 3)], partial=[partial])
    report = evaluate_with_runner(runner, output, identity={}, pilot_groups=2,
        minimum=3, maximum=3, max_seconds=10, clock=clock)
    assert report["status"] == "INCOMPLETE_TIME_LIMIT"
    assert report["inference_label"] == "INCOMPLETE"
    assert report["missing_groups"] == 1 and report["missing_partial_groups"] == 1
    assert report["partial_groups"] == [partial]
    assert report["completed_groups"] == 2 and report["completed_hands"] == 4
    assert report["result"]["bb_per_100"] == pytest.approx(200)
    assert not report["result"]["confirmatory"]
    assert report["result"]["conclusion"] == "incomplete_or_degenerate"


def test_no_confirmation_when_runtime_cannot_afford_minimum(tmp_path):
    output, clock = tmp_path / "evaluation", FakeClock()
    runner = FakeRunner(output, clock, pilot_seconds=9.)
    report = evaluate_with_runner(runner, output, identity={}, pilot_groups=2,
        minimum=2, maximum=2, max_seconds=10, clock=clock, raw_journals=False)
    assert report["status"] == "INSUFFICIENT_TIME_FOR_MINIMUM"
    assert not report["plan"]["feasible"]
    assert report["result"] is None and report["pilot"]["result"] is not None
    assert [call[0] for call in runner.calls] == ["pilot"]
    assert not list(output.glob("*.jsonl"))


def test_incomplete_pilot_is_not_used_to_freeze_plan(tmp_path):
    output, clock = tmp_path / "evaluation", FakeClock()
    runner = FakeRunner(output, clock, pilot=[row(0, 1, "pilot")])
    report = evaluate_with_runner(runner, output, identity={}, pilot_groups=2,
        minimum=2, maximum=2, max_seconds=10, clock=clock)
    assert report["status"] == "INCOMPLETE_PILOT"
    assert report["missing_pilot_groups"] == 1
    assert report["plan"] is None and report["result"] is None
    assert len(runner.calls) == 1


def test_search_never_applied_pilot_vetoes_confirmation(tmp_path):
    output, clock = tmp_path / "evaluation", FakeClock()
    pilot = [row(i, .1 * i, "pilot", searched=0) for i in range(2)]
    for value in pilot:
        value["diagnostics"]["fallback_decisions"] = 2
    runner = FakeRunner(output, clock, pilot=pilot)
    report = evaluate_with_runner(runner, output, identity={}, pilot_groups=2,
        minimum=2, maximum=2, max_seconds=10, clock=clock)
    assert report["status"] == "SEARCH_NEVER_APPLIED"
    assert report["plan"]["infeasible_reason"] == "search_never_applied"
    assert not report["plan"]["feasible"] and report["plan"]["selected"] == 0
    assert report["pilot"]["search_coverage_percent"] == 0
    assert report["pilot"]["search_fallback_percent"] == 100
    assert not report["pilot"]["comparison_meaningful"]
    assert report["pilot"]["result"]["bb_per_100"] == pytest.approx(5)
    assert len(runner.calls) == 1 and report["result"] is None


def test_real_engine_identical_policies_cancel_duplicate_card_advantage():
    from hunl_escher.game import load_hunl_game

    class CheckCall(Blueprint):
        def action_probabilities_from_view(self, view):
            return {1: 1.}

    for group in range(3):
        result = duplicate_group(load_hunl_game(), CheckCall(),
            lambda g, b, c, s: Search(s, {1: 1.}), {}, seed=31,
            phase="pilot", group_id=group)
        assert result["complete"] and result["mean_bb"] == 0
        assert result["legs_bb"][0] == -result["legs_bb"][1]


def test_stochastic_identical_policies_cancel_every_group_with_seat_action_coupling():
    from hunl_escher.game import load_hunl_game

    class StochasticBlueprint:
        def action_probabilities_from_view(self, view):
            legal = np.flatnonzero(view.legal_mask)
            weights = np.arange(1, len(view.legal_mask) + 1, dtype=float)[legal]
            return dict(zip(legal, weights / weights.sum()))

    class MirrorSearch(Search):
        def __init__(self, blueprint, seed):
            super().__init__(seed)
            self.blueprint = blueprint

        def action_probabilities(self, state):
            self.calls += 1
            # Search RNG consumption is independent of the shared seat draws.
            self.rng.random(100)
            return self.blueprint.action_probabilities_from_view(state.decision_view())

    game, blueprint = load_hunl_game(), StochasticBlueprint()
    first_leg_returns = []
    for group in range(20):
        result = duplicate_group(game, blueprint,
            lambda g, b, c, s: MirrorSearch(b, s), {}, seed=32,
            phase="confirmatory", group_id=group)
        assert result["complete"] and result["mean_bb"] == 0
        assert result["legs_bb"][0] == -result["legs_bb"][1]
        first_leg_returns.append(result["legs_bb"][0])
    assert len(set(first_leg_returns)) > 1


def test_process_collector_preserves_pending_partial_groups(monkeypatch):
    import hunl_escher.search_evaluate as module
    clock = FakeClock()
    monkeypatch.setattr(module.time, "monotonic", clock)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: setattr(clock, "time", clock.time + seconds))

    class Pending:
        def ready(self):
            return False

    class Pool:
        def apply_async(self, function, args):
            return Pending()

    class Queue:
        def __init__(self):
            self.records = [dict(group_id=0, phase="pilot", complete=False, legs_bb=[3.])]

        def get_nowait(self):
            if self.records:
                return self.records.pop(0)
            raise Empty()

    runner = ProcessGroupRunner.__new__(ProcessGroupRunner)
    runner.pool, runner.progress = Pool(), Queue()
    runner.seed, runner.workers = 1, 2
    events = []
    runner.progress_callback = lambda event, row: events.append((event, row))
    result = runner.collect("pilot", 3, deadline=.1)
    assert result["rows"] == []
    assert [r["group_id"] for r in result["partial"]] == [0, 1]
    assert result["partial"][0]["legs_bb"] == [3.]
    assert result["partial"][1]["progress_unavailable"]
    assert events[0][0] == "leg_progress"
    assert clock.time <= .100001


def test_hard_deadline_terminates_a_blocking_worker_without_waiting_for_search():
    context = mp.get_context("spawn")
    runner = ProcessGroupRunner.__new__(ProcessGroupRunner)
    runner.pool, runner.progress = context.Pool(1), context.Queue()
    runner.seed, runner.workers, runner.progress_callback = 1, 1, None
    # Occupy the sole worker with a task far longer than the entire test budget.
    runner.pool.apply_async(time.sleep, (30,))
    started = time.monotonic()
    try:
        result = runner.collect("pilot", 2, deadline=started + .1)
        assert not result["rows"] and len(result["partial"]) == 1
    finally:
        runner.close()
    assert time.monotonic() - started < 3
    runner.close()  # Safe on the exception-cleanup path too.


@pytest.mark.parametrize("options", [dict(pilot_groups=1), dict(workers=0),
    dict(minimum=200, maximum=100), dict(max_seconds=math.inf),
    dict(effect_bb100=0), dict(power=1), dict(alpha=0), dict(seed=-1)])
def test_invalid_design_fails_before_creating_output(tmp_path, options):
    output, clock = tmp_path / "evaluation", FakeClock()
    runner = FakeRunner(output, clock)
    with pytest.raises(ValueError):
        evaluate_with_runner(runner, output, identity={}, clock=clock, **options)
    assert not output.exists() and not runner.calls
def test_zero_pilot_variance_cannot_establish_target_power():
    from hunl_escher.search_evaluate import freeze_plan
    plan = freeze_plan([0.] * 16, pilot_seconds=1, remaining_seconds=1000)
    assert plan["feasible"]
    assert plan["power_limited"]
    assert plan["required"] is None
    assert plan["estimated_detectable_effect_bb100"] is None
    assert plan["estimated_power_at_target"] is None
    assert plan["label"] == "VARIANCE_UNRESOLVED"
