import json
import os

import numpy as np
import pytest
from scipy.stats import t

from hunl_escher.checkpoint_round_robin_stats import (
    ALPHA, LABELS, LEAGUE_TRANSFORM, MATCHUPS, TARGET_GROUPS,
    ScoreAccumulator, render,
)


def _scores(n=200, seed=101):
    return np.random.default_rng(seed).normal(size=(n, len(MATCHUPS)))


def test_batched_moments_match_direct_shared_deal_covariance():
    scores = _scores(500)
    # An unequal league workload would be statistically different: each row
    # must contain all 28 matchups for the identical deal group.
    scores[:, 1] += 0.8 * scores[:, 0]
    accumulator = ScoreAccumulator()
    for batch in np.array_split(scores, 13):
        accumulator.add_batch(batch)
    assert accumulator.count == 500
    np.testing.assert_allclose(accumulator.mean, scores.mean(axis=0), atol=1e-14)
    np.testing.assert_allclose(accumulator.sum, scores.sum(axis=0), atol=1e-12)
    np.testing.assert_allclose(accumulator.covariance, np.cov(scores, rowvar=False), atol=1e-14)
    summary = accumulator.summarize(complete=False)
    assert summary["shared_deal_groups"] == 500
    assert summary["complete_duplicate_pairs"] == 14_000
    assert summary["complete_hands"] == 28_000
    by_label = {row["policy"]: row for row in summary["league_table"]}
    league_samples = scores @ LEAGUE_TRANSFORM.T
    for i, label in enumerate(LABELS):
        assert by_label[label]["mean_vs_other_seven_bb100"] == pytest.approx(100 * league_samples[:, i].mean())
        assert by_label[label]["standard_error_bb100"] == pytest.approx(
            100 * league_samples[:, i].std(ddof=1) / np.sqrt(len(scores)))


def test_league_uncertainty_retains_correlations_between_matchups():
    x = np.linspace(-1.0, 1.0, 101)
    scores = np.repeat(x[:, None], len(MATCHUPS), axis=1)
    accumulator = ScoreAccumulator()
    accumulator.add_batch(scores)
    report = accumulator.summarize(False)
    first = next(row for row in report["league_table"] if row["policy"] == LABELS[0])
    actual_se = 100 * x.std(ddof=1) / np.sqrt(len(x))
    incorrect_independent_matchup_se = actual_se / np.sqrt(7)
    assert first["standard_error_bb100"] == pytest.approx(actual_se)
    assert first["standard_error_bb100"] > 2.6 * incorrect_independent_matchup_se


def test_direct_matrix_and_p368_comparisons_have_correct_sign():
    scores = _scores(2000)
    shifts = np.arange(len(MATCHUPS)) / 10.0 + 0.1
    scores += shifts
    accumulator = ScoreAccumulator()
    accumulator.add_batch(scores)
    report = accumulator.summarize(False)
    matrix = report["winrate_matrix"]
    for column, (_, a, b) in enumerate(MATCHUPS):
        assert matrix[a][b] == pytest.approx(scores[:, column].mean() * 100)
        assert matrix[b][a] == -matrix[a][b]
        assert matrix[a][a] == 0.0
    assert len(report["versus_p368"]) == 7
    for row in report["versus_p368"]:
        assert row["bb_per_100"] == matrix[row["policy"]]["P368"]
        assert row["positive_means"] == "earlier_policy_ahead"


def test_family_adjustment_and_rank_bounds_use_only_original_family():
    rng = np.random.default_rng(2)
    merits = np.arange(8, dtype=float)[::-1]
    offsets = np.array([merits[LABELS.index(a)] - merits[LABELS.index(b)] for _, a, b in MATCHUPS])
    accumulator = ScoreAccumulator()
    accumulator.add_batch(rng.normal(0, 0.5, size=(4000, 28)) + offsets)
    report = accumulator.summarize(False)
    first = report["matchups"][0]
    adjusted_radius = t.ppf(1 - ALPHA / 2, 3999) * first["standard_error_bb100"]
    assert first["interval_family_95"][1] - first["bb_per_100"] == pytest.approx(adjusted_radius)
    assert first["interval_family_95"][0] < first["interval_95"][0]
    assert report["inference"]["family_size"] == 28
    assert report["inference"]["alpha_per_direct_matchup"] == pytest.approx(0.05 / 28)
    assert report["ranking"]["not_separated_from_observed_leader"] == ["P200"]
    assert report["league_table"][0]["possible_rank_range"] == [1, 1]
    contrast = report["ranking"]["league_contrasts"][0]
    coefficients = LEAGUE_TRANSFORM[0] - LEAGUE_TRANSFORM[1]
    intervals = [row["interval_family_95"] for row in report["matchups"]]
    lower = sum(c * (bounds[0] if c > 0 else bounds[1]) for c, bounds in zip(coefficients, intervals))
    upper = sum(c * (bounds[1] if c > 0 else bounds[0]) for c, bounds in zip(coefficients, intervals))
    assert contrast["conservative_interval_from_direct_family"] == pytest.approx([lower, upper])
    assert not contrast["confirmatory"]


def test_league_does_not_force_transitive_direct_results():
    scores = _scores(1000) * 0.01
    shifts = {("P200", "P224"): 1.0, ("P224", "P248"): 1.0, ("P200", "P248"): -1.0}
    for column, (_, a, b) in enumerate(MATCHUPS):
        scores[:, column] += shifts.get((a, b), 0.0)
    accumulator = ScoreAccumulator()
    accumulator.add_batch(scores)
    report = accumulator.summarize(False)
    matrix = report["winrate_matrix"]
    assert matrix["P200"]["P224"] > 90
    assert matrix["P224"]["P248"] > 90
    assert matrix["P248"]["P200"] > 90
    for label in ("P200", "P224", "P248"):
        row = next(row for row in report["league_table"] if row["policy"] == label)
        assert abs(row["mean_vs_other_seven_bb100"]) < 0.1


def test_stable_moments_merge_round_trip_and_reject_self_merge():
    scores = _scores(501) + 1e8
    left, right = ScoreAccumulator(), ScoreAccumulator()
    left.add_batch(scores[:200])
    right.add_batch(scores[200:])
    left.merge(right)
    assert left.count == len(scores)
    np.testing.assert_allclose(left.covariance, np.cov(scores, rowvar=False), atol=5e-8)
    restored = ScoreAccumulator.from_state_dict(json.loads(json.dumps(left.state_dict(), allow_nan=False)))
    np.testing.assert_array_equal(restored.mean, left.mean)
    np.testing.assert_array_equal(restored.scatter, left.scatter)
    assert restored.count == left.count
    with pytest.raises(ValueError, match="distinct"):
        left.merge(left)
    bad = left.state_dict()
    bad["matchup_order"] = list(reversed(bad["matchup_order"]))
    with pytest.raises(ValueError, match="matchup order"):
        ScoreAccumulator.from_state_dict(bad)


@pytest.mark.parametrize("values", [
    np.zeros(28), np.zeros((2, 27)), np.zeros((2, 29)),
    np.full((2, 28), np.nan), np.full((2, 28), np.inf),
    np.full((2, 28), 1e308),
])
def test_incomplete_or_nonfinite_group_vectors_are_not_scored(values):
    accumulator = ScoreAccumulator()
    with pytest.raises(ValueError):
        accumulator.add_batch(values)
    assert accumulator.count == 0


@pytest.mark.parametrize("n", [0, 1, 10])
def test_empty_singleton_and_zero_variance_are_finite_json_and_not_inference(n, tmp_path):
    accumulator = ScoreAccumulator()
    accumulator.add_batch(np.full((n, 28), 0.25))
    report = accumulator.summarize(True)
    assert not report["inference"]["confirmatory_run"]
    assert not report["ranking"]["confirmatory"]
    assert all(row["interval_family_95"] is None for row in report["matchups"])
    assert all(row["possible_rank_range"] == [1, 8] for row in report["league_table"])
    json.dumps(report, allow_nan=False)
    render(tmp_path, report)
    assert {p.name for p in tmp_path.iterdir()} == {
        "comparison_report.md", "winrate_matrix.json", "league_table.json"}
    assert "not available" in (tmp_path / "comparison_report.md").read_text()


def test_smoke_and_incomplete_cannot_claim_confirmatory_results():
    state = ScoreAccumulator().state_dict()
    state.update(count=TARGET_GROUPS, mean_bb=[0.1] * 28,
                 sum_bb=[TARGET_GROUPS * 0.1] * 28,
                 scatter_bb2=(np.eye(28) * (TARGET_GROUPS - 1)).tolist())
    accumulator = ScoreAccumulator.from_state_dict(state)
    complete = accumulator.summarize(True)
    assert complete["inference"]["confirmatory_run"]
    assert complete["ranking"]["confirmatory"]
    assert all(row["confirmatory"] for row in complete["matchups"])
    for report in (accumulator.summarize(False), accumulator.summarize(True, smoke=True)):
        assert not report["inference"]["confirmatory_run"]
        assert not any(row["confirmatory"] for row in report["matchups"])
        assert not any(row["rank_range_confirmatory"] for row in report["league_table"])


def test_render_atomically_replaces_each_report(tmp_path, monkeypatch):
    accumulator = ScoreAccumulator()
    accumulator.add_batch(_scores())
    report = accumulator.summarize(False)
    targets = ["comparison_report.md", "winrate_matrix.json", "league_table.json"]
    for name in targets:
        (tmp_path / name).write_text("old complete report")
    replaced = []
    real_replace = os.replace

    def replace(source, destination):
        assert source.parent == destination.parent == tmp_path
        assert source.suffix == ".tmp"
        assert destination.read_text() == "old complete report"
        assert source.read_text() != "old complete report"
        replaced.append(destination.name)
        real_replace(source, destination)

    monkeypatch.setattr("hunl_escher.checkpoint_round_robin_stats.os.replace", replace)
    render(tmp_path, report)
    assert set(replaced) == set(targets)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(targets)


@pytest.mark.parametrize("mutation", ["count", "sum", "negative_scatter", "asymmetric_scatter"])
def test_rejects_corrupt_saved_moments(mutation):
    accumulator = ScoreAccumulator()
    accumulator.add_batch(_scores())
    state = accumulator.state_dict()
    if mutation == "count":
        state["count"] = True
    elif mutation == "sum":
        state["sum_bb"][0] += 1
    elif mutation == "negative_scatter":
        state["scatter_bb2"][0][0] = -1e6
    else:
        state["scatter_bb2"][0][1] += 1
    with pytest.raises(ValueError):
        ScoreAccumulator.from_state_dict(state)
