"""Independent solver audit, supervised teacher decisions and paired main play."""
from __future__ import annotations

from dataclasses import replace
import random
import time

import numpy as np

from .advanced_search import finalization_reserve
from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .combined_range_search import CombinedRangeSearch
from .evaluation_stats import estimate
from .modicum import HAND_ARRAY, HAND_INDEX, PublicBeliefs, draw, public_context
from .parallel_search import ParallelBlueprintOracle
from .range_dcfr_model import Example, LARGE_POT, SEED, js
from .range_dcfr_search import DiscountedTurn, RangeDCFRPolicy, blueprint_matrix, turn_certificate
from .rebel_belief import PBS
from .sweep_weight_evaluate import sample_turn_position
from .throughput_search_evaluate import decision_guard, duplicate_group

ARMS = ("range_dcfr", "combined")
CONFIG = CombinedSearchConfig(seed=SEED, solver_threads=12)
PAIRS = 1200
AUDIT_SIZE = 32


def audit_position(game, blueprint, index, deadline, config=CONFIG):
    position = sample_turn_position(game, blueprint, position_id=index, seed=SEED+1, deadline=deadline)
    result = dict(index=index, position=position.metadata)
    for name in (ARMS if index % 2 else reversed(ARMS)):
        backend = DiscountedTurn if name == ARMS[0] else CombinedRangeSearch
        cache = {}
        oracle = ParallelBlueprintOracle(blueprint, config.policy_cache_size, cache)
        start = time.monotonic()
        end = start + config.max_decision_seconds
        if end > deadline:
            raise TimeoutError("Insufficient budget for matched audit")
        solve_end = end - finalization_reserve(config.max_decision_seconds)
        oracle.deadline = solve_end
        solver = None
        try:
            with decision_guard(75.):
                solver = backend(game, position.public, position.reach, oracle,
                    max_raises=config.late_max_raises, max_nodes=config.late_max_nodes,
                    average_delay=config.late_average_delay, deadline=solve_end,
                    threads=config.solver_threads, batch_size=48,
                    max_memory_bytes=config.max_memory_bytes, shared_cache=cache)
                initial = solver.advance(32, deadline=solve_end)
                if initial['iterations'] != 32:
                    return dict(result, rejected=name, reason="incomplete_first_32")
                early = solver.root_policy()
                stats = solver.advance(config.late_iterations - 32, deadline=solve_end)
                final = solver.root_policy()
                elapsed = time.monotonic()-start
            if (stats["iterations"] < config.turn_min_iterations or
                    stats["stopped_reason"] not in ("deadline", "iteration_budget") or
                    elapsed > config.max_decision_seconds or not np.isfinite(final).all()):
                return dict(result, rejected=name, reason=stats["stopped_reason"])
            # Cost of independent measurement does not come out of either solve.
            cert = turn_certificate(solver, deadline)
            actor = position.public.current_player()
            movement = float(solver.reach[actor] @ np.abs(early-final).sum(axis=1)) / 2
            result[name] = dict(**cert, sweeps=solver.iterations, seconds=elapsed,
                                root_total_variation_from_32=movement)
        finally:
            if solver is not None:
                solver.close()
    return result


def audit_result(rows):
    matched = [row for row in rows if all(name in row for name in ARMS)]
    means = {name: float(np.mean([row[name]["nashconv_bb"] for row in matched]))
             for name in ARMS} if matched else {}
    passed = (len(matched) == len(rows) == AUDIT_SIZE and
              means[ARMS[0]] <= 1.1 * means[ARMS[1]] + 1e-8)
    return dict(passed=passed, mean_nashconv_bb=means, matched=len(matched), positions=rows)


def sample_teacher_view(game, oracle, index, deadline):
    """Independent P368 deals. Select the public stratum before drawing the deal."""
    rng = random.Random((SEED+2)*100000 + index)
    street = 3 if index % 4 == 3 else 2
    # Every fourth group deliberately requires a large pot. Other positions
    # remain natural, including possible additional large pots.
    require_large = (index // 4) % 4 == 0
    ordinal = rng.choices([0, 1, 2], weights=[4, 4, 2])[0]
    for attempt in range(10000):
        if time.monotonic() >= deadline:
            raise TimeoutError("Teacher generation deadline")
        state = game.new_initial_state()
        seen = 0
        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_action(draw(rng, dict(state.chance_outcomes())))
                continue
            view = state.decision_view()
            if view.street > street:
                break
            if view.street == street:
                if seen == ordinal:
                    if (not require_large or sum(view.contributions) >= LARGE_POT) and sum(view.legal_mask) >= 2:
                        return view, attempt+1
                    break
                seen += 1
            state.apply_action(draw(rng, oracle.probabilities(view)))
    raise RuntimeError("No eligible public position within the generation cap")


def teacher_position(game, blueprint, index, directory, deadline, config=CONFIG):
    oracle = ParallelBlueprintOracle(blueprint, config.policy_cache_size, {})
    oracle.deadline = deadline
    view, attempts = sample_teacher_view(game, oracle, index, deadline)
    policy = CombinedSearchPolicy(game, blueprint, config)
    try:
        start = time.monotonic()
        if start + config.max_decision_seconds > deadline:
            raise TimeoutError("Insufficient time for a teacher solve")
        with decision_guard(75.):
            policy.action_probabilities_from_view(view, decision_deadline=start+config.max_decision_seconds)
        elapsed = time.monotonic()-start
        # Reuse the teacher oracle *after* the timed decision for labelling.
        # Prefix strategies generating the training deal were frozen P368.
        public, reach = PublicBeliefs(game, policy.oracle, floor=0.).at(view)
        pbs = PBS.from_state(public, reach)
        prior = blueprint_matrix(view, policy.oracle)
        # Use the actual mixed policy (including the exact P368 fallback).
        rows = policy.beliefs.committed_policies[public_context(view)]
        target = prior.copy()
        for hand, row in rows.items():
            target[HAND_INDEX[hand]] = [row.get(i, 0.) for i in range(7)]
        if not np.isfinite(target).all() or not np.allclose(target.sum(axis=1), 1.):
            raise ValueError("Invalid teacher probabilities")
        sample = Example(index, pbs, prior, target, HAND_INDEX[tuple(sorted(view.hole_cards))])
        sample.save(directory / f"{index:04}.npz")
        return dict(index=index, street=view.street, large=sample.large, attempts=attempts,
                    seconds=elapsed, rows=int(pbs.valid.sum()),
                    applied=bool(policy.diagnostics().get(f"street_{view.street}_searched")),
                    sweeps=policy.last_solve_diagnostics.get("iterations", 0))
    finally:
        policy.close()


def post_hand_ranges(candidate, control):
    """Evaluator-only. Read both immutable traces only after both legs finish."""
    audit = []
    prior = truth = None
    for context, action, weight, count, base, before, updated in candidate.beliefs.updates:
        actor, board, history = context
        if actor != control.hero:
            raise ValueError("Expected opponent action")
        # Before the first late opponent action, all three models share P368.
        if prior is None:
            prior = truth = before
        rows = control.beliefs.committed_policies[context]
        actual = base.copy()
        for hand, row in rows.items():
            actual[HAND_INDEX[hand]] = row.get(action, 0.)
        valid = ~np.isin(HAND_ARRAY, (*board, *candidate.hand)).any(axis=1)

        def posterior(r, probabilities):
            values = r * probabilities * valid
            if not np.isfinite(values).all() or values.sum() <= 0:
                raise ArithmeticError("Invalid post-hand range")
            return values / values.sum()
        floor = candidate.config.range_floor
        # Same legal-action floor used by the live Combined estimator.
        prior = posterior(prior, (1-floor)*base + floor/count)
        truth = posterior(truth, actual)
        learned = posterior(before, updated)
        h = HAND_INDEX[control.hand]
        audit.append(dict(street=len(board)-2, prefix_length=len(history), weight=weight,
                          baseline_js=float(js(truth, prior)), learned_js=float(js(truth, learned)),
                          dealt_log_gain=float(np.log(learned[h])-np.log(prior[h]))))
    return audit


def match(game, blueprint, predictor, index, deadline, config=CONFIG):
    records = {name: [] for name in ARMS}

    def factory(name, game, blueprint, settings, seed):
        cfg = replace(settings, seed=seed)
        policy = (RangeDCFRPolicy(game, blueprint, cfg, predictor) if name == ARMS[0]
                  else CombinedSearchPolicy(game, blueprint, cfg))
        records[name].append(policy)
        return policy

    row = duplicate_group(game, blueprint, {name: config for name in ARMS}, seed=SEED+3,
                          phase="main", group_id=index, deadline=deadline, arms=ARMS, factory=factory)
    if row["complete"]:
        row["range_audit"] = [entry for leg in zip(*(records[a] for a in ARMS))
                              for entry in post_hand_ranges(*leg)]
    return row


def summarize(rows, *, first_id=0, target=PAIRS):
    completed = [r for r in rows if r["complete"]]
    ids = {r["group_id"] for r in completed}
    if len(ids) != len(completed) or not ids.issubset(range(first_id, first_id + target)):
        raise ValueError("Invalid or repeated paired deal")
    for row in completed:
        if sorted(row["range_dcfr_seats"]) != [0, 1] or len(row["legs_bb"]) != 2:
            raise ValueError("Paired result requires both seats")
    gains = [sum(row["legs_bb"])/2 for row in completed]
    result = estimate(gains, complete=len(gains)==target) if len(gains) >= 2 else None
    if result:
        result['confirmatory'] = False
    audits = [item for r in completed for item in r["range_audit"]]
    ranges = {key: float(np.mean([a[key] for a in audits])) for key in
              ("baseline_js", "learned_js", "dealt_log_gain", "weight")} if audits else {}
    engineering = {}
    for arm in ARMS:
        engineering[arm] = {}
        for street in (2, 3):
            times = [duration for row in completed for s, duration in
                     zip(row["decision_streets"][arm], row["decision_seconds"][arm]) if s == street]
            used = sum(r["diagnostics"][arm].get(f"street_{street}_searched", 0) for r in completed)
            if times:
                engineering[arm][street] = dict(decisions=len(times), applied=used,
                    fallback=len(times)-used, mean_seconds=float(np.mean(times)),
                    median_seconds=float(np.median(times)), min_seconds=min(times), max_seconds=max(times))
                if street == 2:
                    sweeps = [stats.get("river_sweep_turn_update_rounds", 0)
                              for row in completed for s, stats in zip(row["decision_streets"][arm],
                              row["decision_solver_diagnostics"][arm]) if s == 2]
                    engineering[arm][street].update(mean_sweeps=float(np.mean(sweeps)),
                        median_sweeps=float(np.median(sweeps)), mean_deployed_weight=sum(
                            r["diagnostics"][arm].get("river_sweep_turn_deployed_mixture_sum", 0)
                            for r in completed) / len(times))
    return dict(target_pairs=target, completed_pairs=len(gains), completed_hands=2*len(gains),
                missing_pairs=target-len(gains), incomplete_pairs=len(rows)-len(gains),
                candidate_total_bb=2*sum(gains), result=result, engineering=engineering,
                range_updates=len(audits), range_audit=ranges,
                excluded_unpaired_hands=sum(len(r["legs_bb"]) for r in rows if not r["complete"]))
