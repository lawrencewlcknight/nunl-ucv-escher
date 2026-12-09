"""Private fixed-sample P368 + advanced-search benchmark against Slumbot.

Reuse the proven serial wire client, exact hand accounting and pinned policy
verification. Only the inference policy changes; no training or live pilot.
"""
import argparse
from bisect import insort
from dataclasses import asdict
import json
from pathlib import Path
import time

from .advanced_search import AdvancedSearchConfig
from .game import load_hunl_game
from .p128_benchmark import run_benchmark as _run_benchmark
from .play import Agent
from .slumbot_search_policy import OPPONENT_ACTION_MODEL, SlumbotSearchPolicy


EXPERIMENT = "hunl_p368_advanced_search_slumbot_v1"
BENCHMARK_SECONDS = 96 * 3600
ACTION_SEED = 3687901
# Search yields to P368 at 30s; allow fallback and commitment to finish before
# the separate 45s experiment-wide guard rejects an unsent action.
DECISION_LIMIT_SECONDS = 45.
DECISION_FINISH_RESERVE_SECONDS = 15.


def search_configuration():
    return asdict(AdvancedSearchConfig(max_decision_seconds=
        DECISION_LIMIT_SECONDS - DECISION_FINISH_RESERVE_SECONDS))


class DecisionTimeLimitExceeded(RuntimeError):
    """Do not send a late action or replace its unresolved hand."""


class DecisionTimings:
    """Exact median and extrema across decisions, not averages of hand means."""
    def __init__(self):
        self.samples = []
        self.total = 0.
        self.returned = self.over_limit = 0

    def add(self, seconds, outcome):
        insort(self.samples, seconds)
        self.total += seconds
        self.returned += outcome == "returned"
        self.over_limit += seconds >= DECISION_LIMIT_SECONDS

    def summary(self):
        count = len(self.samples)
        middle = count // 2
        median = (None if not count else self.samples[middle] if count % 2 else
                  (self.samples[middle - 1] + self.samples[middle]) / 2.)
        return dict(count=count, mean_seconds=self.total / count if count else None,
            median_seconds=median, min_seconds=self.samples[0] if count else None,
            max_seconds=self.samples[-1] if count else None,
            over_limit_count=self.over_limit, returned_count=self.returned,
            failed_count=count - self.returned, limit_seconds=DECISION_LIMIT_SECONDS)


def empty_decision_timing():
    return DecisionTimings().summary()


def experiment_design():
    return dict(experiment=EXPERIMENT, policy_variant="advanced_turn_river_search",
        search_config=search_configuration(), private_slumbot_session=True,
        concurrent_hands=1, automatic_retries=0,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_finish_reserve_seconds=DECISION_FINISH_RESERVE_SECONDS,
        decision_timing_scope="all algorithm decision attempts, including errors and unresolved hands; excludes HTTP and report I/O",
        completed_decision_timing_scope="algorithm decisions through the last completed hand",
        decision_time_limit_policy="30s cooperative deadline from choose entry; commit P368 blueprint fallback and continue; reject any action whose measured choose time reaches 45s",
        search_diagnostics_scope="all attempted decisions, including any unresolved final hand",
        completed_search_diagnostics_scope="completed hands only; same sample as hand_results.jsonl",
        opponent_action_model=OPPONENT_ACTION_MODEL,
        opponent_range_model="frozen P368 with explicit off-menu raise likelihood interpolation",
        off_menu_likelihood_model="neighboring legal raises; log1p(raise increment / pot) interpolation; endpoint clamp",
        public_history_model="exact native bets; no action rounding in game state",
        interpretation="Absolute private Slumbot benchmark of frozen P368 plus advanced turn/river search. "
            "Historical P368 comparisons are unpaired and opponent-version-unverified; "
            "this is not a causal improvement or exploitability test.")


class AdvancedSearchAgent(Agent):
    def __init__(self, kind="checkpoint", *, checkpoint=None, seed=ACTION_SEED, deadline=None):
        if kind != "checkpoint":
            raise ValueError("Advanced Slumbot benchmark requires a frozen checkpoint")
        super().__init__(kind, checkpoint=checkpoint, seed=seed)
        self.policy = SlumbotSearchPolicy(load_hunl_game(self.action_menu), self.policy,
                                         AdvancedSearchConfig(**search_configuration()))
        self.deadline = deadline
        self.on_decision = None
        self._decision_timings = DecisionTimings()
        self._hand_timings = DecisionTimings()

    def reset_hand(self):
        self.policy.reset_hand()
        self._hand_timings = DecisionTimings()

    def diagnostics(self):
        return self.policy.diagnostics()

    def decision_timing(self):
        return self._decision_timings.summary()

    def hand_decision_timing(self):
        return self._hand_timings.summary()

    def choose(self, view):
        started = time.monotonic()
        outcome = "error"
        self.policy.decision_deadline = started + (DECISION_LIMIT_SECONDS - DECISION_FINISH_RESERVE_SECONDS)
        if self.deadline is not None:
            self.policy.decision_deadline = min(self.policy.decision_deadline, self.deadline)
        try:
            if self.deadline is not None and started >= self.deadline:
                raise TimeoutError("Benchmark wall budget exhausted before search")
            action = super().choose(view)
            # A complete solve must not use up the remaining benchmark budget.
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise TimeoutError("Benchmark wall budget exhausted during search")
            outcome = "returned"
            return action
        except TimeoutError:
            outcome = "benchmark_limit_exceeded"
            raise
        except BaseException as exc:
            outcome = "error" if isinstance(exc, Exception) else "interrupted"
            raise
        finally:
            self.policy.decision_deadline = None
            elapsed = time.monotonic() - started
            over_limit = elapsed >= DECISION_LIMIT_SECONDS
            reject = over_limit and outcome == "returned"
            if reject:
                outcome = "decision_limit_exceeded"
            ordinal = len(self._decision_timings.samples)
            self._decision_timings.add(elapsed, outcome)
            self._hand_timings.add(elapsed, outcome)
            if self.on_decision is not None:
                self.on_decision(dict(ordinal=ordinal, elapsed_seconds=elapsed,
                    street=view.street, outcome=outcome, over_limit=over_limit))
            if reject:
                raise DecisionTimeLimitExceeded("Algorithm decision reached the 45-second limit; action was not submitted")


def run_benchmark(experiment, output, *, max_seconds=BENCHMARK_SECONDS, seed=ACTION_SEED,
                  smoke=False, client_factory=None):
    return _run_benchmark(experiment, output, provider="slumbot", policy_hours=368,
        advanced_search=True, max_seconds=max_seconds, seed=seed,
        smoke=smoke, client_factory=client_factory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=BENCHMARK_SECONDS)
    report = run_benchmark(**vars(parser.parse_args(argv)))
    print(json.dumps({key: report[key] for key in ("status", "completed_confirmation_hands",
          "estimate", "search_diagnostics", "decision_timing")}, indent=2))
    if report["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
