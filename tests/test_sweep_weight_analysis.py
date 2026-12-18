"""Inference uses independent positions and one shared complete factorial."""
from copy import deepcopy
import math

import pytest
from scipy.stats import t

from hunl_escher.sweep_weight_analysis import render_summary, summarize


DESIGN = dict(positions=3, sweep_budgets=[64, 128, 512], mixtures=[0., .5, 2 / 3, .875, 1.])


def fixture(positions=3):
    records = [dict(position_id=i, status="COMPLETE") for i in range(positions)]
    rows = []
    for i in range(positions):
        for budget in DESIGN["sweep_budgets"]:
            advantage = (i + 1) * budget / 128
            for weight in DESIGN["mixtures"]:
                gain = weight * advantage
                rows.append(dict(position_id=i, sweep_budget=budget, mixture=weight,
                    completed_budget=True, samples=4096, value_bb_per_position=-10 + i + gain,
                    gain_bb_per_position=gain, mc_standard_error_bb=weight * .1,
                    root_policy_tv_from_blueprint=weight * .2, solve_seconds=budget / 10))
    return rows, records


def test_primary_contrasts_are_paired_by_position_and_familywise_adjusted():
    rows, records = fixture()
    report = summarize(rows, records, DESIGN, status="COMPLETE")
    assert report["sample_complete"] and report["independent_observations"] == 3
    sweep, weight = report["primary_contrasts"]
    assert sweep["paired_position_differences_bb"] == pytest.approx([2., 4., 6.])
    assert weight["paired_position_differences_bb"] == pytest.approx([5 / 6, 10 / 6, 15 / 6])
    estimate = sweep["estimate"]
    assert estimate["mean_bb_per_position"] == 4.
    assert estimate["standard_error_bb_per_position"] == pytest.approx(2 / math.sqrt(3))
    assert estimate["observations"] == 3 and estimate["degrees_of_freedom"] == 2
    half = t.ppf(.9875, 2) * 2 / math.sqrt(3)
    assert sweep["familywise_interval"]["interval_bb_per_position"] == pytest.approx([4 - half, 4 + half])
    assert sweep["familywise_interval"]["confidence"] == .975
    assert sweep["familywise_interval"]["familywise_confidence"] == .95
    assert report["interaction"]["estimate"]["mean_bb_per_position"] == pytest.approx(1.25)


def test_rollout_count_does_not_inflate_independent_sample_size_or_shrink_interval():
    rows, records = fixture()
    first = summarize(rows, records, DESIGN, status="COMPLETE")
    for row in rows:
        row["samples"] *= 1000
    second = summarize(rows, records, DESIGN, status="COMPLETE")
    assert first["primary_contrasts"] == second["primary_contrasts"]
    assert second["primary_contrasts"][0]["estimate"]["observations"] == 3


def test_missing_cell_excludes_position_from_every_cell_and_contrast():
    rows, records = fixture()
    rows.pop()
    report = summarize(rows, records, DESIGN, status="TIME_LIMIT")
    assert report["complete_position_ids"] == [0, 1]
    assert report["incomplete_position_ids"] == [2]
    assert all(cell["positions"] == 2 for cell in report["cells"])
    assert all(contrast["estimate"]["observations"] == 2 for contrast in report["primary_contrasts"])
    assert len(report["raw_cells"]) == 44
    assert not report["sample_complete"]
    assert report["primary_contrasts"][0]["estimate"]["conclusion"] == "descriptive_incomplete_sample"
    assert report["exclusions"][0]["missing_cells"] == [dict(sweep_budget=512, mixture=1.)]


def test_uncompleted_budget_never_enters_inference_even_if_other_fields_present():
    rows, records = fixture()
    rows[0]["completed_budget"] = False
    report = summarize(rows, records, DESIGN, status="INCOMPLETE")
    assert report["complete_position_ids"] == [1, 2]
    assert report["exclusions"][0]["incomplete_cells"] == [dict(sweep_budget=64, mixture=0.)]


@pytest.mark.parametrize("field,value", [
    ("value_bb_per_position", float("nan")), ("gain_bb_per_position", float("inf")),
    ("mc_standard_error_bb", -1), ("solve_seconds", -1), ("root_policy_tv_from_blueprint", 1.1),
    ("samples", 0), ("samples", 1.5), ("completed_budget", 1), ("mixture", .123),
    ("sweep_budget", 17),
])
def test_invalid_completed_cells_fail_closed(field, value):
    rows, records = fixture()
    rows[0][field] = value
    with pytest.raises(ValueError):
        summarize(rows, records, DESIGN, status="COMPLETE")


def test_duplicates_unknown_positions_and_mismatched_reference_rejected():
    rows, records = fixture()
    with pytest.raises(ValueError, match="Duplicate position/budget/mixture"):
        summarize(rows + [rows[0]], records, DESIGN, status="COMPLETE")
    with pytest.raises(ValueError, match="Duplicate position record"):
        summarize(rows, records + [records[0]], DESIGN, status="COMPLETE")
    bad = deepcopy(rows)
    bad[0]["position_id"] = 8
    with pytest.raises(ValueError, match="corresponding position record"):
        summarize(bad, records, DESIGN, status="COMPLETE")
    bad = deepcopy(rows)
    bad[1]["gain_bb_per_position"] += 1
    with pytest.raises(ValueError, match="Gain does not agree"):
        summarize(bad, records, DESIGN, status="COMPLETE")
    bad = deepcopy(rows)
    bad[1]["samples"] += 1
    with pytest.raises(ValueError, match="same held-out sample"):
        summarize(bad, records, DESIGN, status="COMPLETE")


def test_insufficient_and_unrecorded_positions_are_reported_without_fake_precision():
    rows, records = fixture(1)
    report = summarize(rows, records, DESIGN, status="TIME_LIMIT")
    assert report["unrecorded_positions"] == 2
    assert report["primary_contrasts"][0]["estimate"]["interval_bb_per_position"] is None
    assert report["primary_contrasts"][0]["estimate"]["conclusion"] == "insufficient_positions"
    empty = summarize([], [], DESIGN, status="FAILED")
    assert empty["independent_observations"] == 0
    assert empty["primary_contrasts"][0]["estimate"]["mean_bb_per_position"] is None


def test_summary_states_conditional_units_affine_limit_and_incomplete_sample():
    rows, records = fixture()
    report = summarize(rows, records, DESIGN, status="COMPLETE")
    text = render_summary(report)
    assert "3/3" in text
    assert "not bb/100" in text and "affine in mixture weight" in text
    assert "Bonferroni" in text and "95% familywise" in text
    assert "Slumbot" in text and "re-solving" in text
    assert len(report["descriptive_adjacent_contrasts"]) == 22
    assert report["cells"][0]["gain"]["conclusion"] == "degenerate_observed_variance"


def test_partial_or_failed_position_record_excludes_even_complete_measurements():
    rows, records = fixture()
    records[1].update(status="FAILED", reason="Final validation failed")
    report = summarize(rows, records, DESIGN, status="FAILED")
    assert report["complete_position_ids"] == [0, 2]
    assert report["exclusions"][0]["reason"] == "Final validation failed"
    assert report["primary_contrasts"][0]["estimate"]["observations"] == 2


@pytest.mark.parametrize("field", ["heldout_draw_sha256", "learned_root_sha256"])
def test_hash_metadata_requires_complete_valid_shared_identity(field):
    rows, records = fixture()
    for row in rows:
        row["heldout_draw_sha256"] = f"{row['position_id']:064x}"
        row["learned_root_sha256"] = f"{row['sweep_budget']:064x}"
    summarize(rows, records, DESIGN, status="COMPLETE")
    bad = deepcopy(rows)
    del bad[1][field]
    with pytest.raises(ValueError, match="valid"):
        summarize(bad, records, DESIGN, status="COMPLETE")
    bad = deepcopy(rows)
    bad[1][field] = "malformed"
    with pytest.raises(ValueError, match="valid"):
        summarize(bad, records, DESIGN, status="COMPLETE")
    bad = deepcopy(rows)
    bad[1][field] = "f" * 64
    with pytest.raises(ValueError, match="disagree"):
        summarize(bad, records, DESIGN, status="COMPLETE")


def test_completed_sample_must_match_prespecified_design():
    rows, records = fixture()
    with pytest.raises(ValueError, match="declared design"):
        summarize(rows, records, dict(DESIGN, samples=8192), status="COMPLETE")
