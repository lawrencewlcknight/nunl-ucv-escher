"""Matched full-game evaluation of late-street and bilateral search against P368.

One observation contains four hands: a seat-swapped duplicate for each search
arm against the frozen blueprint. Arms share deals and seat action uniforms.
Only independent paired group means enter uncertainty and power calculations.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import time

import numpy as np
from scipy.stats import norm

from .evaluation_stats import estimate
from .search_evaluate import (_validate_limits, _write_json,
                              duplicate_group, freeze_plan, summarize_groups)

ARMS = ("advanced", "bilateral")
INFERENCE_CAVEAT = (
    "Confidence intervals cluster all four hands by their shared deal. "
    "The advanced-vs-blueprint and advanced-minus-bilateral tests each use "
    "alpha=0.025 (Bonferroni family alpha=0.05). Incomplete time-limited "
    "samples may select shorter hands and are descriptive only. Pilot-based "
    "power is estimated, not guaranteed."
)


def search_factory(arm, game, blueprint, config, seed):
    if arm == "advanced":
        from .advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy
        return AdvancedSearchPolicy(game, blueprint, AdvancedSearchConfig(**dict(config, seed=seed)))
    if arm == "bilateral":
        from .modicum import ModicumConfig, ModicumPolicy
        return ModicumPolicy(game, blueprint, ModicumConfig(**dict(config, seed=seed)))
    raise ValueError("Unknown search arm")


def paired_group(game, blueprint, configurations, *, seed, phase, group_id,
                 deadline=math.inf, factory=search_factory, clock=time.monotonic,
                 progress=None):
    """No outcomes determine arm order, deals, action streams or sample size."""
    row = dict(group_id=group_id, phase=phase, arms={}, complete=False)
    # Balance possible deadline/thermal/order effects without outcome-dependent
    # scheduling; both arms retain exactly the same per-group RNG identities.
    order = ARMS if group_id % 2 == 0 else ARMS[::-1]
    row["execution_order"] = list(order)
    for arm in order:
        if clock() >= deadline:
            return row
        def update(partial, arm=arm):
            row["arms"][arm] = partial
            if progress:
                progress(json.loads(json.dumps(row)))
        result = duplicate_group(game, blueprint,
            lambda g, b, c, s, arm=arm: factory(arm, g, b, c, s),
            configurations[arm], seed=seed, phase=phase, group_id=group_id,
            deadline=deadline, clock=clock, progress=update)
        row["arms"][arm] = result
        if not result["complete"]:
            return row
    row.update(complete=True,
        advanced_bb=row["arms"]["advanced"]["mean_bb"],
        bilateral_bb=row["arms"]["bilateral"]["mean_bb"])
    row["improvement_bb"] = row["advanced_bb"] - row["bilateral_bb"]
    return row


def summarize(rows, *, complete, family_alpha=.05):
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paired group IDs")
    if any(not r["complete"] or any(not r["arms"][a]["complete"] for a in ARMS) for r in rows):
        raise ValueError("Only fully paired groups enter inference")
    alpha = family_alpha / 2
    arms = {arm: summarize_groups([r["arms"][arm] for r in rows], alpha=alpha,
                                  complete=complete) for arm in ARMS}
    contrast = estimate([r["advanced_bb"] - r["bilateral_bb"] for r in rows],
                        alpha=alpha, complete=complete) if len(rows) >= 2 else None
    return dict(completed_groups=len(rows), completed_hands=4 * len(rows), arms=arms,
        advanced_minus_bilateral=contrast, family_alpha=family_alpha,
        primary_alpha=alpha, inference_caveat=INFERENCE_CAVEAT,
        inference_label="CONFIRMATORY" if complete else "DESCRIPTIVE_INCOMPLETE")


def _set_common_sample(plan, selected, *, unreliable=False):
    """Report each endpoint's planning metrics at the actual common sample size."""
    plan.update(planned_groups=selected, planned_hands=4 * selected)
    for endpoint in plan["endpoints"].values():
        endpoint.setdefault("pilot_based_selected", endpoint["selected"])
        endpoint.update(selected=selected, planned_groups=selected,
                        planned_hands=4 * selected,
                        estimated_confirmatory_seconds=(selected / endpoint["pilot_groups_per_second"]))
        variance = endpoint["pilot_variance_bb2"]
        factor = float(norm.ppf(1 - endpoint["alpha"] / 2) + norm.ppf(endpoint["power"]))
        usable = selected > 0 and variance > 0 and not unreliable
        noncentrality = ((endpoint["target_effect_bb100"] / 100) * math.sqrt(selected / variance)
                         if usable else None)
        endpoint.update(
            estimated_detectable_effect_bb100=(100 * factor * math.sqrt(variance / selected)
                                               if usable else None),
            estimated_power_at_target=(float(norm.sf(norm.ppf(1 - endpoint["alpha"] / 2) - noncentrality)
                + norm.cdf(-norm.ppf(1 - endpoint["alpha"] / 2) - noncentrality)) if usable else None),
            power_estimates_unreliable=unreliable or variance == 0,
            power_limited=(unreliable or endpoint["required"] is None or selected < endpoint["required"]),
            capped=endpoint["required"] is not None and selected < endpoint["required"])
        if unreliable:
            endpoint["label"] = "PILOT_SEARCH_COVERAGE_UNRESOLVED"
        elif endpoint["required"] is not None and selected >= endpoint["required"]:
            endpoint["label"] = "TARGET_POWER_PLANNED"
    plan["power_limited"] = any(p["power_limited"] for p in plan["endpoints"].values())
    plan["power_estimates_unreliable"] = any(p["power_estimates_unreliable"] for p in plan["endpoints"].values())
    return plan


def plan_from_pilot(rows, *, seconds, remaining, minimum=1000, maximum=10000,
                    effect_bb100=2., family_alpha=.05, power=.8):
    """Freeze a common n from two pilot variances; discard all pilot outcomes."""
    if any(not r["complete"] for r in rows):
        raise ValueError("A complete paired pilot is required")
    endpoints = {
        "advanced_vs_blueprint": [r["advanced_bb"] for r in rows],
        "advanced_minus_bilateral": [r["advanced_bb"] - r["bilateral_bb"] for r in rows],
    }
    plans = {name: freeze_plan(values, pilot_seconds=seconds,
        remaining_seconds=remaining, minimum=minimum, maximum=maximum,
        effect_bb100=effect_bb100, alpha=family_alpha / 2, power=power)
        for name, values in endpoints.items()}
    selected = max(p["selected"] for p in plans.values())
    plan = dict(planned_groups=selected, planned_hands=4 * selected,
        feasible=all(p["feasible"] for p in plans.values()),
        endpoints=plans, pilot_groups=len(rows), pilot_seconds=seconds,
        pilot_excluded=True, family_alpha=family_alpha,
        frozen_before_confirmation=True,
        power_limited=any(p["power_limited"] for p in plans.values()),
        stopping_rule="Fixed paired pilot; freeze one common sample size from variance/throughput or use the fixed minimum if no advanced search was observed; no significance stopping")
    return _set_common_sample(plan, selected)


_worker_game = _worker_blueprint = _worker_configs = _worker_progress = None
_worker_error = None


def _initialize(checkpoint, configurations, progress):
    global _worker_game, _worker_blueprint, _worker_configs, _worker_progress, _worker_error
    try:
        import torch
        from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
        from .game import load_hunl_game
        torch.set_num_threads(1)
        payload = load_checkpoint_payload(checkpoint)
        _worker_game = load_hunl_game(payload["game"]["action_menu"])
        _worker_blueprint = LoadedHUNLPolicy(_worker_game, checkpoint)
        _worker_configs, _worker_progress = configurations, progress
        _worker_error = None
    except Exception as exc:
        _worker_error = f"{type(exc).__name__}: {exc}"


def _work(task):
    if _worker_error:
        raise RuntimeError(_worker_error)
    seed, phase, group_id, deadline = task
    return paired_group(_worker_game, _worker_blueprint, _worker_configs,
        seed=seed, phase=phase, group_id=group_id, deadline=deadline,
        progress=lambda row: _worker_progress.put(row))


class PairedRunner:
    def __init__(self, checkpoint, configurations, workers, seed):
        context = mp.get_context("spawn")
        self.progress = context.Queue()
        self.pool = context.Pool(workers, initializer=_initialize,
            initargs=(str(checkpoint), configurations, self.progress))
        self.workers, self.seed = workers, seed
        self.callback = None

    def collect(self, phase, count, deadline):
        started = time.monotonic()
        rows, pending, latest, next_id = [], {}, {}, 0
        error = None
        while (next_id < count or pending) and time.monotonic() < deadline:
            while next_id < count and len(pending) < self.workers:
                pending[next_id] = self.pool.apply_async(_work,
                    ((self.seed, phase, next_id, deadline),))
                next_id += 1
            while True:
                try:
                    partial = self.progress.get_nowait()
                except Empty:
                    break
                if partial["phase"] == phase and partial["group_id"] in pending:
                    latest[partial["group_id"]] = partial
                    if self.callback:
                        self.callback("leg_progress", partial)
            ready = [i for i, job in pending.items() if job.ready()]
            halt = False
            for group_id in ready:
                try:
                    row = pending[group_id].get()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    halt = True
                    break
                if not row["complete"]:
                    latest[group_id] = row
                    halt = True
                    break
                pending.pop(group_id)
                latest.pop(group_id, None)
                rows.append(row)
                if self.callback:
                    self.callback("group_complete", row)
            if halt:
                break
            if not ready:
                time.sleep(min(.02, max(0, deadline - time.monotonic())))
        partial = [latest.get(i, dict(group_id=i, phase=phase, complete=False,
            arms={}, progress_unavailable=True)) for i in sorted(pending)]
        return dict(rows=sorted(rows, key=lambda r: r["group_id"]), partial=partial,
                    seconds=time.monotonic() - started, error=error)

    def close(self):
        if getattr(self, "closed", False):
            return
        self.closed = True
        self.pool.terminate()
        self.pool.join()
        self.progress.close()
        self.progress.cancel_join_thread()


def _save_collection(output, phase, collection, *, family_alpha=.05):
    with (output / f"{phase}.jsonl").open("x") as handle:
        for row in collection["rows"] + collection.get("partial", []):
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    summary = summarize(collection["rows"], complete=False, family_alpha=family_alpha)
    summary.update(seconds=collection["seconds"], partial_groups=collection.get("partial", []),
                   error=collection.get("error"))
    _write_json(output / f"{phase}.json", summary)
    return summary


def evaluate_with_runner(runner, output, *, identity, configurations, workers=16,
                         seed=20261206, pilot_groups=16, minimum=1000, maximum=10000,
                         max_seconds=24 * 3600, effect_bb100=2., family_alpha=.05,
                         power=.8, source_metadata=None, clock=time.monotonic):
    _validate_limits(workers, pilot_groups, minimum, maximum, max_seconds,
                     effect_bb100, family_alpha, power, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("design.json", "report.json", "pilot.jsonl")):
        raise FileExistsError("Evaluation analysis already exists")
    started, rows = clock(), []
    deadline = started + max_seconds
    design = dict(experiment="advanced_search_matched_full_game_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        seed=seed, pilot_groups=pilot_groups, minimum=minimum, maximum=maximum,
        max_seconds=max_seconds, effect_bb100=effect_bb100, family_alpha=family_alpha,
        endpoint_alpha=family_alpha / 2, power=power, pilot_excluded=True,
        primary="advanced_vs_frozen_P368", second_primary="advanced_minus_bilateral_vs_P368",
        arm_descriptions={
            "advanced": ("Frozen P368 on preflop/flop; full-range terminal search on turn/river"
                         if not configurations.get("advanced", {}).get("early_search_enabled", False)
                         else "Optional early-street bilateral MCCFR plus late-street full-range search"),
            "bilateral": "Original bilateral ModicumPolicy search on all streets",
            "opponent": "Same frozen P368 without search in both comparisons"},
        control="original_bilateral_search_with_belief_fix_revision_2",
        observation="independent_four_hand_matched_deal_group",
        common_random_numbers="Same deck, seat action uniforms and search seed identities across arms; arms alternate execution order by group ID",
        stopping_rule="Fixed excluded pilot; freeze n using variance/throughput, or the fixed minimum if advanced search was unobserved; then n or hard deadline",
        inference_caveat=INFERENCE_CAVEAT)
    _write_json(output / "design.json", design)
    def progress(event, row):
        value = dict(event=event, elapsed_seconds=clock() - started, **row)
        _write_json(output / "progress.json", value)
        with (output / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(value, allow_nan=False) + "\n")
    runner.callback = progress
    report = dict(status="INCOMPLETE_PILOT", plan=None, pilot_excluded=True,
                  identity=identity, source_metadata=source_metadata, configurations=configurations,
                  arm_descriptions=design["arm_descriptions"])
    try:
        pilot = runner.collect("pilot", pilot_groups, deadline)
        report["pilot"] = _save_collection(output, "pilot", pilot, family_alpha=family_alpha)
        if pilot.get("error"):
            report.update(status="EVALUATION_ERROR", error=pilot["error"])
        elif len(pilot["rows"]) != pilot_groups:
            report["missing_pilot_groups"] = pilot_groups - len(pilot["rows"])
        else:
            plan = plan_from_pilot(pilot["rows"], seconds=max(1e-9, pilot["seconds"]),
                remaining=max(0, deadline - clock()), minimum=minimum, maximum=maximum,
                effect_bb100=effect_bb100, family_alpha=family_alpha, power=power)
            advanced_coverage = report["pilot"]["arms"]["advanced"]["comparison_meaningful"]
            plan["pilot_no_search_observed"] = not advanced_coverage
            if not advanced_coverage:
                # A short pilot may contain no useful turn/river opportunity.
                # This is not evidence that the algorithm will never search.
                # Use the predeclared minimum, if affordable, and make no power
                # claim from a pilot that observed no actual advanced search.
                _set_common_sample(plan, minimum if plan["feasible"] else 0,
                                   unreliable=True)
                plan["reason"] = "pilot_search_coverage_unresolved_use_fixed_minimum"
            report["plan"] = plan
            _write_json(output / "plan.json", plan)
            if not plan["feasible"]:
                report["status"] = "INSUFFICIENT_TIME_FOR_MINIMUM"
            else:
                confirm = runner.collect("confirmatory", plan["planned_groups"], deadline)
                runner.close()
                rows = confirm["rows"]
                report["confirmation"] = _save_collection(output, "confirmatory", confirm, family_alpha=family_alpha)
                report.update(missing_groups=plan["planned_groups"] - len(rows),
                              partial_groups=confirm.get("partial", []))
                report["status"] = ("EVALUATION_ERROR" if confirm.get("error") else
                    "COMPLETE" if len(rows) == plan["planned_groups"] else "INCOMPLETE_TIME_LIMIT")
                if confirm.get("error"):
                    report["error"] = confirm["error"]
    except KeyboardInterrupt:
        report.update(status="INTERRUPTED", error="Evaluation interrupted")
        raise
    except Exception as exc:
        report.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
    finally:
        runner.close()
        summary = summarize(rows, complete=report["status"] == "COMPLETE", family_alpha=family_alpha)
        if report["status"] == "COMPLETE" and not summary["arms"]["advanced"]["comparison_meaningful"]:
            report.update(status="SEARCH_NEVER_APPLIED", no_search_applied_phase="confirmatory")
            summary = summarize(rows, complete=False, family_alpha=family_alpha)
            summary["inference_label"] = "DESCRIPTIVE_SEARCH_NEVER_APPLIED"
            for endpoint in [summary["arms"]["advanced"]["result"], summary["advanced_minus_bilateral"]]:
                if endpoint:
                    endpoint.update(confirmatory=False, conclusion="advanced_search_never_applied")
        report.update(summary)
        report.update(elapsed_seconds=clock() - started, max_seconds=max_seconds,
                      workers_stopped=True, power_limited=bool(report["plan"] and report["plan"]["power_limited"]))
        _write_json(output / "report.json", report)
    return report


def default_configurations():
    from .advanced_search import AdvancedSearchConfig
    from .modicum import ModicumConfig
    return dict(advanced=asdict(AdvancedSearchConfig()),
                bilateral=asdict(ModicumConfig(continuation_players="both")))


def run_evaluation(checkpoint, output, *, configurations=None, workers=16, **kwargs):
    from .advanced_search import AdvancedSearchConfig
    from .checkpointing import sha256_file
    from .modicum import ModicumConfig
    configurations = default_configurations() if configurations is None else configurations
    if set(configurations) != set(ARMS):
        raise ValueError("Both advanced and original bilateral configurations are required")
    AdvancedSearchConfig(**configurations["advanced"])
    ModicumConfig(**configurations["bilateral"])
    _validate_limits(workers, kwargs.get("pilot_groups", 16), kwargs.get("minimum", 1000),
        kwargs.get("maximum", 10000), kwargs.get("max_seconds", 24 * 3600),
        kwargs.get("effect_bb100", 2.), kwargs.get("family_alpha", .05), kwargs.get("power", .8),
        kwargs.get("seed", 20261206))
    checkpoint = Path(checkpoint).resolve(strict=True)
    identity = dict(checkpoint=str(checkpoint), sha256=sha256_file(checkpoint),
                    frozen=True, policy_hours=368)
    runner = PairedRunner(checkpoint, configurations, workers, kwargs.get("seed", 20261206))
    try:
        return evaluate_with_runner(runner, output, identity=identity,
            configurations=configurations, workers=workers, **kwargs)
    except BaseException:
        runner.close()
        raise
