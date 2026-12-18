"""Paired, position-clustered analysis of fixed sweep counts and fixed mixtures.

The estimand is a root-only intervention under a fixed continuation policy. Its
value is affine in the deployment mixture; it is not a full-game win rate.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math
import re
from statistics import mean, stdev

from scipy.stats import t


UNITS = "bb_per_selected_turn_position"
PRIMARY_FAMILY_ALPHA = .05
PRIMARY_CONTRAST_COUNT = 2
INFERENCE_CAVEAT = (
    "The independent observation is a selected turn position, not a rollout, "
    "private holding, public river card, or sweep. All reported cells and contrasts "
    "use exactly the same complete-factorial positions. The estimand is the change "
    "from a single root intervention followed by full-menu P368 play, conditional "
    "on these selected P368-reachable positions and their exact P368 ranges. It is "
    "not full-game bb/100, repeated search performance, or a Slumbot result. The "
    "two primary contrasts have Bonferroni intervals targeting 95% familywise "
    "coverage; other intervals are descriptive. A time-limited incomplete sample "
    "can overrepresent positions that are faster to solve. No sample size or "
    "significance is guaranteed."
)
AFFINE_CAVEAT = (
    "With the root strategy mixed and all subsequent policies fixed, expected "
    "value is affine in mixture weight by construction. Increasing weight scales "
    "the estimated root search advantage; this diagnostic cannot discover an "
    "interior optimal mixture or test the nonlinear effects of repeated re-solving "
    "and policy-dependent future ranges."
)


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _integer(value, name, minimum=0):
    result = _finite(value, name)
    if result != int(result) or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(result)


def _estimate(values, *, alpha=.05, complete=True):
    n = len(values)
    result = dict(observations=n, mean_bb_per_position=mean(values) if n else None,
                  standard_error_bb_per_position=None, interval_bb_per_position=None,
                  confidence=1 - alpha, degrees_of_freedom=max(0, n - 1),
                  conclusion="insufficient_positions" if n < 2 else "inconclusive")
    if n < 2:
        return result
    se = stdev(values) / math.sqrt(n)
    half = float(t.ppf(1 - alpha / 2, n - 1)) * se
    low, high = result["mean_bb_per_position"] - half, result["mean_bb_per_position"] + half
    result.update(standard_error_bb_per_position=se, interval_bb_per_position=[low, high])
    if not complete:
        result["conclusion"] = "descriptive_incomplete_sample"
    elif se == 0:
        result["conclusion"] = "degenerate_observed_variance"
    else:
        result["conclusion"] = "positive" if low > 0 else "negative" if high < 0 else "inconclusive"
    return result


def _cell_key(row, budgets, weights):
    budget = _integer(row.get("sweep_budget"), "sweep_budget", 1)
    if budget not in budgets:
        raise ValueError("Row sweep budget is outside the declared factorial")
    weight = _finite(row.get("mixture"), "mixture")
    matches = [item for item in weights if math.isclose(item, weight, rel_tol=0., abs_tol=1e-12)]
    if len(matches) != 1:
        raise ValueError("Row mixture is outside the declared factorial")
    return budget, matches[0]


def summarize(rows, position_records, design, *, status):
    """Analyze all complete factorials together; never pool rollout samples.

    Required row fields: position_id, sweep_budget, mixture, completed_budget,
    samples, value_bb_per_position, gain_bb_per_position, mc_standard_error_bb,
    root_policy_tv_from_blueprint, solve_seconds. Incomplete rows need only their
    cell identity and completed_budget=False. Position records need position_id.
    """
    design = asdict(design) if is_dataclass(design) else dict(design)
    budgets = tuple(_integer(x, "sweep_budgets", 1) for x in design.get("sweep_budgets", (64, 128, 512)))
    weights = tuple(_finite(x, "mixtures") for x in design.get("mixtures", (0., .5, 2 / 3, .875, 1.)))
    planned = _integer(design.get("positions", 48), "positions", 1)
    if not budgets or tuple(sorted(set(budgets))) != budgets:
        raise ValueError("Sweep budgets must be distinct and increasing")
    if not weights or tuple(sorted(set(weights))) != weights or weights[0] != 0 or weights[-1] > 1:
        raise ValueError("Mixtures must be distinct, increasing and within [0, 1], including zero")
    if 128 not in budgets or 512 not in budgets or 2 / 3 not in weights or .875 not in weights:
        raise ValueError("The declared factorial must contain both prespecified primary contrasts")
    records = {}
    for record in position_records:
        identifier = record.get("position_id")
        if identifier is None or isinstance(identifier, (dict, list)):
            raise ValueError("Position records require a scalar position_id")
        if identifier in records:
            raise ValueError("Duplicate position record")
        records[identifier] = dict(record)
    if len(records) > planned:
        raise ValueError("More position records than the declared target")
    cells = {identifier: {} for identifier in records}
    expected = {(budget, weight) for budget in budgets for weight in weights}
    fields = ("value_bb_per_position", "gain_bb_per_position", "mc_standard_error_bb",
              "root_policy_tv_from_blueprint", "solve_seconds")
    raw_rows = []
    for original in rows:
        row = dict(original)
        identifier = row.get("position_id")
        if identifier not in records:
            raise ValueError("Each analysis row requires a corresponding position record")
        key = _cell_key(row, budgets, weights)
        if key in cells[identifier]:
            raise ValueError("Duplicate position/budget/mixture cell")
        if not isinstance(row.get("completed_budget"), bool):
            raise ValueError("completed_budget must be boolean")
        if row["completed_budget"]:
            row["samples"] = _integer(row.get("samples"), "samples", 2)
            if "samples" in design and row["samples"] != _integer(design["samples"], "design samples", 2):
                raise ValueError("Completed row sample count differs from the declared design")
            for field in fields:
                row[field] = _finite(row.get(field), field)
            if row["mc_standard_error_bb"] < 0 or row["solve_seconds"] < 0:
                raise ValueError("Monte Carlo standard error and solve time cannot be negative")
            if not 0 <= row["root_policy_tv_from_blueprint"] <= 1 + 1e-9:
                raise ValueError("Root policy total variation must be within [0, 1]")
        cells[identifier][key] = row
        raw_rows.append(row)
    complete_ids, incomplete_ids, exclusions = [], [], []
    for identifier, factorial in cells.items():
        missing = sorted(expected - factorial.keys())
        uncompleted = sorted(key for key, row in factorial.items() if not row["completed_budget"])
        completed_cells = [row for row in factorial.values() if row["completed_budget"]]
        for field in ("heldout_draw_sha256", "learned_root_sha256"):
            if any(field in row for row in completed_cells):
                if any(not isinstance(row.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", row[field])
                       for row in completed_cells):
                    raise ValueError(f"Every completed position cell requires a valid {field}")
                groups = [completed_cells] if field == "heldout_draw_sha256" else [
                    [row for row in completed_cells if row["sweep_budget"] == budget] for budget in budgets]
                if any(len({row[field] for row in group}) > 1 for group in groups):
                    raise ValueError(f"Shared position/budget cells disagree on {field}")
        record_status = records[identifier].get("status")
        if missing or uncompleted or record_status not in (None, "COMPLETE"):
            incomplete_ids.append(identifier)
            exclusions.append(dict(position_id=identifier,
                missing_cells=[dict(sweep_budget=b, mixture=w) for b, w in missing],
                incomplete_cells=[dict(sweep_budget=b, mixture=w) for b, w in uncompleted],
                record_status=record_status, reason=records[identifier].get("reason")))
            continue
        if len({row["samples"] for row in factorial.values()}) != 1:
            raise ValueError("A position must use the same held-out sample for every factorial cell")
        reference = factorial[(budgets[0], 0.)]["value_bb_per_position"]
        for (budget, weight), row in factorial.items():
            if not math.isclose(row["gain_bb_per_position"], row["value_bb_per_position"] - reference,
                                rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Gain does not agree with the common position blueprint reference")
            if weight == 0 and not math.isclose(row["value_bb_per_position"], reference, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Zero-mixture blueprint values differ across sweep budgets")
        complete_ids.append(identifier)
    complete = len(complete_ids) == planned and not incomplete_ids
    def differences(terms):
        return [sum(coefficient * cells[identifier][key]["value_bb_per_position"]
                    for coefficient, key in terms) for identifier in complete_ids]
    def contrast(name, terms, *, primary=False, interpretation=None):
        values = differences(terms)
        result = dict(name=name, units=UNITS, primary=primary,
                      estimate=_estimate(values, complete=complete),
                      paired_position_differences_bb=values, interpretation=interpretation)
        if primary:
            result["familywise_interval"] = _estimate(values,
                alpha=PRIMARY_FAMILY_ALPHA / PRIMARY_CONTRAST_COUNT, complete=complete)
            result["familywise_interval"].update(family_size=PRIMARY_CONTRAST_COUNT,
                familywise_confidence=1 - PRIMARY_FAMILY_ALPHA, method="Bonferroni Student t")
        return result
    primary = [
        contrast("sweeps_512_minus_128_at_weight_two_thirds",
                 [(1, (512, 2 / 3)), (-1, (128, 2 / 3))], primary=True,
                 interpretation="Extra solving at identical two-thirds deployment weight."),
        contrast("weight_seven_eighths_minus_two_thirds_at_512_sweeps",
                 [(1, (512, .875)), (-1, (512, 2 / 3))], primary=True,
                 interpretation="Greater deployment weight for exactly the same 512-sweep strategy."),
    ]
    interaction = contrast("sweep_by_weight_difference_in_differences", [
        (1, (512, .875)), (-1, (128, .875)), (-1, (512, 2 / 3)), (1, (128, 2 / 3))],
        interpretation="An affine rescaling of the sweep effect in this root-only design, not evidence of nonlinear game-play interaction.")
    adjacent = []
    for low, high in zip(budgets, budgets[1:]):
        for weight in weights:
            adjacent.append(contrast(f"sweeps_{high}_minus_{low}_at_weight_{weight:g}",
                [(1, (high, weight)), (-1, (low, weight))]))
    for budget in budgets:
        for low, high in zip(weights, weights[1:]):
            adjacent.append(contrast(f"weight_{high:g}_minus_{low:g}_at_{budget}_sweeps",
                [(1, (budget, high)), (-1, (budget, low))]))
    summary_cells = []
    for budget in budgets:
        for weight in weights:
            selected = [cells[identifier][(budget, weight)] for identifier in complete_ids]
            n = len(selected)
            summary_cells.append(dict(sweep_budget=budget, mixture=weight, positions=n,
                value=_estimate([row["value_bb_per_position"] for row in selected], complete=complete),
                gain=_estimate([row["gain_bb_per_position"] for row in selected], complete=complete),
                mean_root_policy_tv_from_blueprint=mean(row["root_policy_tv_from_blueprint"] for row in selected) if n else None,
                mean_solve_seconds=mean(row["solve_seconds"] for row in selected) if n else None,
                conditional_monte_carlo_standard_error_of_mean_bb=(math.sqrt(sum(
                    row["mc_standard_error_bb"] ** 2 for row in selected)) / n if n else None)))
    return dict(schema="hunl_sweep_weight_analysis_v1", status=status, units=UNITS,
        design=design, planned_positions=planned, recorded_positions=len(records),
        complete_factorial_positions=len(complete_ids), complete_position_ids=complete_ids,
        incomplete_position_ids=incomplete_ids, unrecorded_positions=planned - len(records),
        sample_complete=complete, inference_label="FIXED_POSITION_SAMPLE" if complete else "DESCRIPTIVE_INCOMPLETE",
        independent_observations=len(complete_ids), exclusions=exclusions,
        cells=summary_cells, primary_contrasts=primary, interaction=interaction,
        descriptive_adjacent_contrasts=adjacent, raw_cells=raw_rows,
        position_records=list(records.values()), inference_caveat=INFERENCE_CAVEAT,
        affine_mixture_caveat=AFFINE_CAVEAT,
        monte_carlo_caveat="Within-position Monte Carlo standard errors describe integration noise only. They do not increase the number of independent positions; shared rollout covariance is retained by position-paired contrasts.")


def render_summary(report):
    """Create a concise, self-contained report with the correct conditional units."""
    def number(value):
        return "n/a" if value is None else f"{value:+.4f}"
    def interval(item):
        bounds = item["interval_bb_per_position"]
        return "n/a" if bounds is None else f"[{bounds[0]:+.4f}, {bounds[1]:+.4f}]"
    lines = ["# P368 sweep-count and deployment-weight diagnostic", "",
        f"Status: **{report['status']}**. Complete factorial positions: "
        f"**{report['complete_factorial_positions']}/{report['planned_positions']}**. "
        f"Incomplete recorded positions: {len(report['incomplete_position_ids'])}; "
        f"unrecorded positions: {report['unrecorded_positions']}.", "",
        "All values below are **big blinds per selected turn position**, not bb/100. "
        "Positive differences favor the larger sweep budget or deployment weight. "
        "Every estimate uses the same complete positions.", "",
        "## Prespecified primary comparisons", "",
        "| Comparison | Difference (bb/position) | Descriptive 95% interval | Bonferroni interval (95% familywise) |",
        "| --- | ---: | --- | --- |"]
    labels = ["512 versus 128 sweeps, weight 2/3", "Weight 7/8 versus 2/3, 512 sweeps"]
    for label, contrast in zip(labels, report["primary_contrasts"]):
        result = contrast["estimate"]
        lines.append(f"| {label} | {number(result['mean_bb_per_position'])} | {interval(result)} | {interval(contrast['familywise_interval'])} |")
    lines.extend(["", "## Gain over the unchanged P368 root action", "",
        "| Full sweeps | Search weight | Mean gain (bb/position) | Descriptive 95% interval |",
        "| ---: | ---: | ---: | --- |"])
    for cell in report["cells"]:
        lines.append(f"| {cell['sweep_budget']} | {cell['mixture']:.6g} | {number(cell['gain']['mean_bb_per_position'])} | {interval(cell['gain'])} |")
    interaction = report["interaction"]["estimate"]
    lines.extend(["", "The sweep-by-weight difference in differences is "
        f"{number(interaction['mean_bb_per_position'])} bb/position "
        f"(descriptive 95% interval {interval(interaction)}).", "",
        report["affine_mixture_caveat"], "", report["inference_caveat"], "",
        report["monte_carlo_caveat"], ""])
    return "\n".join(lines)
