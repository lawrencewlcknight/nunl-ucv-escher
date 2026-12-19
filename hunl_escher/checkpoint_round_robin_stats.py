"""Paired, shared-deal analysis for the frozen P200--P368 round robin.

One observation is a vector of 28 *pair-average* payoffs in big blinds.
Each element averages two hands with the same deal and opposite seats.
Keeping the covariance of that vector matters: the same deal is used in all
matchups, so the seven results contributing to a policy's league score are
not independent.  Group identity and exactly-once ingestion are the caller's
responsibility; this accumulator deliberately accepts only complete vectors.
"""
from __future__ import annotations

from itertools import combinations
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import t

from .checkpoint_round_robin_contract import (
    FAMILY_ALPHA, HANDS_PER_GROUP, LABELS, MATCHUPS, TARGET_GROUPS,
)

ALPHA = FAMILY_ALPHA / len(MATCHUPS)


def _league_transform():
    transform = np.zeros((len(LABELS), len(MATCHUPS)), dtype=np.float64)
    for column, (_, a, b) in enumerate(MATCHUPS):
        transform[LABELS.index(a), column] = 1.0 / (len(LABELS) - 1)
        transform[LABELS.index(b), column] = -1.0 / (len(LABELS) - 1)
    return transform


LEAGUE_TRANSFORM = _league_transform()


def _interval(mean_bb100, standard_error_bb100, count, alpha):
    # Zero empirical variance is not evidence of zero population uncertainty.
    if count < 2 or standard_error_bb100 is None or standard_error_bb100 <= 0:
        return None
    radius = float(t.ppf(1.0 - alpha / 2.0, count - 1)) * standard_error_bb100
    if not math.isfinite(radius):
        return None
    return [mean_bb100 - radius, mean_bb100 + radius]


def _direction(interval, confirmatory):
    if interval is None:
        return "insufficient_or_degenerate"
    if not confirmatory:
        return "descriptive_only"
    if interval[0] > 0:
        return "first_policy_ahead"
    if interval[1] < 0:
        return "second_policy_ahead"
    return "unresolved"


def _linear_interval(coefficients, intervals):
    """Propagate the existing simultaneous bounds, spending no second alpha."""
    lower = upper = 0.0
    for coefficient, interval in zip(coefficients, intervals):
        if coefficient == 0:
            continue
        if interval is None:
            return None
        lo, hi = interval
        lower += coefficient * (lo if coefficient > 0 else hi)
        upper += coefficient * (hi if coefficient > 0 else lo)
    return [float(lower), float(upper)]


class ScoreAccumulator:
    """Constant-memory multivariate Welford accumulator for complete deals."""

    def __init__(self):
        self.count = 0
        self._mean = np.zeros(len(MATCHUPS), dtype=np.float64)
        self._scatter = np.zeros((len(MATCHUPS), len(MATCHUPS)), dtype=np.float64)

    @property
    def mean(self):
        return self._mean.copy()

    @property
    def sum(self):
        return self._mean * self.count

    @property
    def scatter(self):
        return self._scatter.copy()

    @property
    def covariance(self):
        return None if self.count < 2 else self._scatter / (self.count - 1)

    def add_batch(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(MATCHUPS):
            raise ValueError(f"Expected complete shared-deal vectors with shape (n, {len(MATCHUPS)})")
        if not np.isfinite(values).all():
            raise ValueError("Shared-deal scores must all be finite; incomplete matchups cannot be scored")
        if not len(values):
            return
        with np.errstate(over="ignore", invalid="ignore"):
            batch_mean = values.mean(axis=0)
            centered = values - batch_mean
            batch_scatter = centered.T @ centered
        if not np.isfinite(batch_mean).all() or not np.isfinite(batch_scatter).all():
            raise ValueError("Shared-deal scores overflow finite accumulator moments")
        self._merge_moments(len(values), batch_mean, batch_scatter)

    def _merge_moments(self, count, mean, scatter):
        if count == 0:
            return
        if self.count == 0:
            self.count = count
            self._mean = mean.copy()
            self._scatter = scatter.copy()
            return
        total = self.count + count
        delta = mean - self._mean
        self._scatter += scatter + np.outer(delta, delta) * (self.count * count / total)
        self._mean += delta * (count / total)
        self.count = total
        # Matrix multiplication and successive merges can introduce tiny asymmetry.
        self._scatter = (self._scatter + self._scatter.T) / 2.0

    def merge(self, other):
        if not isinstance(other, ScoreAccumulator) or other is self:
            raise ValueError("Merge requires a distinct ScoreAccumulator with disjoint deal groups")
        self._merge_moments(other.count, other._mean, other._scatter)

    def state_dict(self):
        return {
            "version": 1,
            "matchup_order": [name for name, _, _ in MATCHUPS],
            "count": self.count,
            "mean_bb": self._mean.tolist(),
            "sum_bb": self.sum.tolist(),
            "scatter_bb2": self._scatter.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state):
        expected = [name for name, _, _ in MATCHUPS]
        if state.get("version") != 1 or state.get("matchup_order") != expected:
            raise ValueError("Incompatible round-robin accumulator state or matchup order")
        count = state.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Invalid accumulated group count")
        mean = np.asarray(state.get("mean_bb"), dtype=np.float64)
        sums = np.asarray(state.get("sum_bb"), dtype=np.float64)
        scatter = np.asarray(state.get("scatter_bb2"), dtype=np.float64)
        if (mean.shape != (len(MATCHUPS),) or sums.shape != mean.shape or
                scatter.shape != (len(MATCHUPS), len(MATCHUPS)) or
                not all(np.isfinite(array).all() for array in (mean, sums, scatter)) or
                not np.allclose(sums, mean * count, rtol=1e-12, atol=1e-9) or
                not np.allclose(scatter, scatter.T, rtol=1e-12, atol=1e-9)):
            raise ValueError("Invalid accumulator moments")
        scale = max(1.0, float(np.max(np.abs(scatter))))
        if float(np.linalg.eigvalsh(scatter).min()) < -1e-10 * scale:
            raise ValueError("Accumulator scatter must be positive semidefinite")
        if (count == 0 and (np.any(mean) or np.any(sums) or np.any(scatter))) or (
                count == 1 and np.any(scatter)):
            raise ValueError("Accumulator moments are inconsistent with its count")
        result = cls()
        result.count, result._mean, result._scatter = count, mean.copy(), scatter.copy()
        return result

    def summarize(self, complete: bool, smoke: bool = False):
        count = self.count
        covariance = self.covariance
        # A caller flag alone must not turn a shortened engineering run into the
        # pre-specified million-pair experiment.
        confirmatory_run = bool(complete and not smoke and count == TARGET_GROUPS)
        means = self._mean * 100.0
        standard_errors = (np.sqrt(np.maximum(0.0, np.diag(covariance) / count)) * 100.0
                           if covariance is not None else None)
        matchups = []
        matrix = {a: {b: (0.0 if a == b else None) for b in LABELS} for a in LABELS}
        adjusted_intervals = []
        for column, (name, a, b) in enumerate(MATCHUPS):
            mean = float(means[column]) if count else None
            se = float(standard_errors[column]) if standard_errors is not None else None
            ordinary = _interval(mean, se, count, FAMILY_ALPHA)
            adjusted = _interval(mean, se, count, ALPHA)
            adjusted_intervals.append(adjusted)
            usable = confirmatory_run and adjusted is not None
            row = {
                "matchup": name, "first_policy": a, "second_policy": b,
                "duplicate_pairs": count, "hands": 2 * count,
                "bb_per_100": mean, "standard_error_bb100": se,
                "interval_95": ordinary,
                "interval_family_95": adjusted,
                "individual_adjusted_confidence": 1.0 - ALPHA,
                "confirmatory": usable, "conclusion": _direction(adjusted, usable),
            }
            matchups.append(row)
            matrix[a][b] = mean
            matrix[b][a] = -mean if mean is not None else None

        league_means = LEAGUE_TRANSFORM @ means
        league_covariance = (LEAGUE_TRANSFORM @ covariance @ LEAGUE_TRANSFORM.T
                             if covariance is not None else None)
        league_ses = (np.sqrt(np.maximum(0.0, np.diag(league_covariance) / count)) * 100.0
                      if league_covariance is not None else None)
        contrasts = []
        contrast_lookup = {}
        for i, j in combinations(range(len(LABELS)), 2):
            bounds = _linear_interval(LEAGUE_TRANSFORM[i] - LEAGUE_TRANSFORM[j], adjusted_intervals)
            contrast_lookup[i, j] = bounds
            contrast_lookup[j, i] = [-bounds[1], -bounds[0]] if bounds is not None else None
            contrasts.append({
                "first_policy": LABELS[i], "second_policy": LABELS[j],
                "league_difference_bb100": float(league_means[i] - league_means[j]) if count else None,
                "conservative_interval_from_direct_family": bounds,
                "confirmatory": confirmatory_run and bounds is not None,
            })
        league = []
        for i, label in enumerate(LABELS):
            mean = float(league_means[i]) if count else None
            se = float(league_ses[i]) if league_ses is not None else None
            better = worse = 0
            for j in range(len(LABELS)):
                if i == j:
                    continue
                bounds = contrast_lookup[i, j]
                if bounds is not None:
                    better += bounds[1] < 0
                    worse += bounds[0] > 0
            league.append({
                "policy": label,
                "observed_rank": 1 + int(sum(value > league_means[i] for value in league_means)) if count else None,
                "mean_vs_other_seven_bb100": mean,
                "standard_error_bb100": se,
                "descriptive_interval_95": _interval(mean, se, count, FAMILY_ALPHA),
                "possible_rank_range": [1 + better, len(LABELS) - worse],
                "rank_range_confirmatory": confirmatory_run and all(
                    contrast_lookup[i, j] is not None for j in range(len(LABELS)) if i != j),
                "shared_deal_groups": count,
                "hands_vs_seven": 14 * count,
            })
        league.sort(key=lambda row: (-row["mean_vs_other_seven_bb100"]
                                    if row["mean_vs_other_seven_bb100"] is not None else 0.0,
                                    LABELS.index(row["policy"])))
        leader = league[0]["policy"] if count else None
        leader_index = LABELS.index(leader) if leader else None
        not_separated = []
        for i, label in enumerate(LABELS):
            bounds = contrast_lookup.get((leader_index, i))
            if label == leader or bounds is None or bounds[0] <= 0:
                not_separated.append(label)

        versus_p368 = []
        for row in matchups:
            if row["second_policy"] == "P368":
                versus_p368.append({**row, "policy": row["first_policy"],
                                    "reference": "P368", "positive_means": "earlier_policy_ahead"})
        return {
            "shared_deal_groups": count,
            "complete_duplicate_pairs": count * len(MATCHUPS),
            "complete_hands": count * HANDS_PER_GROUP,
            "target_shared_deal_groups": TARGET_GROUPS,
            "labels": list(LABELS),
            "matchups": matchups,
            "winrate_matrix": matrix,
            "league_table": league,
            "versus_p368": versus_p368,
            "ranking": {
                "observed_leader": leader,
                "not_separated_from_observed_leader": not_separated,
                "league_contrasts": contrasts,
                "interpretation": "Equal-weight average against these seven opponents; not a transitive skill rating or an external-opponent result.",
                "uncertainty_method": "Conservative linear propagation of the same 28 Bonferroni-adjusted direct-matchup intervals; no second unbudgeted hypothesis family.",
                "confirmatory": confirmatory_run and all(interval is not None for interval in adjusted_intervals),
            },
            "inference": {
                "unit": "complete shared-deal group of 28 seat-swapped duplicate pairs",
                "score_unit": "bb/100 hands",
                "direct_positive_means": "first (earlier) policy wins",
                "ordinary_confidence": 0.95,
                "family_confidence": 1.0 - FAMILY_ALPHA,
                "family_size": len(MATCHUPS),
                "alpha_per_direct_matchup": ALPHA,
                "individual_adjusted_confidence": 1.0 - ALPHA,
                "interval_method": "Student-t standard-error intervals with Bonferroni adjustment across 28 matchups; approximate coverage for non-normal poker payoffs.",
                "league_covariance_retained": True,
                "league_intervals_are_descriptive": True,
                "confirmatory_run": confirmatory_run,
                "incomplete_or_smoke_is_descriptive": not confirmatory_run,
                "zero_variance_intervals": "unavailable; zero observed variance does not establish zero population uncertainty",
                "no_pilot": True,
                "stopping_rule": "fixed one million shared-deal groups or pre-specified wall limit, never observed results",
            },
        }


def _number(value):
    return "not available" if value is None else f"{value:+.3f}"


def _format_interval(value):
    return "not available" if value is None else f"[{value[0]:+.3f}, {value[1]:+.3f}]"


def _atomic_write(path, text):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def render(output, report):
    """Write small analytical artifacts from a summary or its enriched report."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    matrix_document = {
        "labels": report["labels"],
        "unit": "bb/100 hands; row policy versus column policy",
        "shared_deal_groups": report["shared_deal_groups"],
        "matrix": report["winrate_matrix"],
    }
    league_document = {
        "league_table": report["league_table"],
        "ranking": report["ranking"],
        "inference": report["inference"],
    }
    for name, document in (("winrate_matrix.json", matrix_document), ("league_table.json", league_document)):
        _atomic_write(output / name, json.dumps(document, indent=2, allow_nan=False) + "\n")
    inference = report["inference"]
    lines = [
        "# P200–P368 frozen-policy round robin", "",
        f"Status: {report.get('status', 'complete' if inference['confirmatory_run'] else 'descriptive / incomplete')}.",
        f"Scored {report['shared_deal_groups']:,} complete shared-deal groups, "
        f"{report['complete_duplicate_pairs']:,} duplicate pairs and {report['complete_hands']:,} hands.", "",
        "Every matchup reuses the same deal groups, with seats swapped within each pair. "
        "Only full 28-matchup group vectors enter this analysis. Positive direct scores favour the first policy. "
        "Frozen policies play without search; no pilot hands are excluded.", "",
        "## League table", "",
        "The league score equally weights all seven opponents. Its standard error retains covariance "
        "between matchups sharing the same deal. The ordinary 95% intervals are descriptive. "
        "Rank bounds propagate the existing simultaneous direct-matchup intervals; they are conservative "
        "and do not allocate another hypothesis-testing family.", "",
        "| Policy | Observed rank | Mean bb/100 | Descriptive 95% interval | Possible rank |",
        "|---|---:|---:|---|---|",
    ]
    for row in report["league_table"]:
        bounds = row["possible_rank_range"]
        lines.append(f"| {row['policy']} | {row['observed_rank'] or '—'} | "
                     f"{_number(row['mean_vs_other_seven_bb100'])} | "
                     f"{_format_interval(row['descriptive_interval_95'])} | {bounds[0]}–{bounds[1]} |")
    lines += ["", "Not separated from the observed leader: " + ", ".join(report["ranking"]["not_separated_from_observed_leader"]) + ".", "",
              "## Direct matchups", "",
              "| First policy | Second policy | Pairs | First policy bb/100 | Ordinary 95% interval | Family-adjusted interval |",
              "|---|---|---:|---:|---|---|"]
    for row in report["matchups"]:
        lines.append(f"| {row['first_policy']} | {row['second_policy']} | {row['duplicate_pairs']:,} | "
                     f"{_number(row['bb_per_100'])} | {_format_interval(row['interval_95'])} | "
                     f"{_format_interval(row['interval_family_95'])} |")
    lines += ["", "## Interpretation", "",
              "The 28 adjusted intervals use Bonferroni correction (individual confidence "
              f"{100 * inference['individual_adjusted_confidence']:.5f}%; family target 95%). "
              "Student-t coverage is approximate for non-normal poker payoffs. "
              "Zero-variance and insufficient-sample intervals are unavailable.", "",
              "The pre-specified fixed sample is one million shared-deal groups. "
              "Any shortened, wall-limited, failed or smoke run is descriptive only. "
              "A league winner need not beat every other policy: matchup cycles are possible. "
              "These results do not directly establish strength against Slumbot or with forward search.", ""]
    _atomic_write(output / "comparison_report.md", "\n".join(lines))
