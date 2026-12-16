"""Pinned provenance, nonoverlapping deals and honest post-hoc pooling."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hunl_escher import parallel_search_extension as extension
from hunl_escher.parallel_search_evaluate import summarize


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def row(group_id, mean, *, complete=True):
    order = [0, 1] if group_id % 2 == 0 else [1, 0]
    result = dict(group_id=group_id, phase="main", complete=complete,
        legs_bb=[mean - 1, mean + 1] if complete else [mean],
        parallel_seats=order if complete else order[:1], execution_order=order,
        diagnostics={arm: {"searched_decisions": 2} for arm in ("parallel", "advanced")},
        decision_seconds={arm: [1., 3.] for arm in ("parallel", "advanced")},
        decision_cpu_seconds={arm: [1.5, 4.] for arm in ("parallel", "advanced")},
        decision_streets={arm: [2, 3] for arm in ("parallel", "advanced")},
        worker_peak_rss_bytes=100)
    if complete:
        result["mean_bb"] = mean
    else:
        result["partial_leg"] = dict(parallel_seat=order[1], dealt_cards=5)
    return result


def save_sample(root, design, rows, *, status="COMPLETE"):
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "design.json", design)
    complete_rows = [r for r in rows if r["complete"]]
    summary = summarize(complete_rows, complete=status == "COMPLETE", alpha=.05)
    report = dict(summary, status=status, workers_stopped=True,
        missing_groups=design["plan"]["planned_groups"] - len(complete_rows),
        partial_groups=[r for r in rows if not r["complete"]],
        **{key: deepcopy(design[key]) for key in ("identity", "configurations", "source_metadata", "plan")})
    report["main"] = deepcopy(summary)
    write_json(root / "report.json", report)
    (root / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return report


def repin(root, monkeypatch):
    files = {}
    for name in extension.PRIOR_FILES:
        value = (root / name).read_bytes()
        files[name] = dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest(), generation="123")
    monkeypatch.setattr(extension, "PRIOR_FILES", files)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(extension, "PRIOR_GROUPS", 3)
    monkeypatch.setattr(extension, "NEW_GROUPS", 2)
    monkeypatch.setattr(extension, "TOTAL_GROUPS", 5)
    design = dict(identity=dict(checkpoint_sha256=extension.POLICY_SHA256, frozen=True),
        seed=extension.SEED, alpha=.05, workers=3, native_threads_per_worker=16,
        torch_threads_per_worker=1, blas_threads_per_worker=1, decision_limit_seconds=60.,
        hard_guard_seconds=75., shared_deadline_finalization_revision=2,
        configurations={arm: dict(seed=extension.SEED, max_decision_seconds=60.)
                        for arm in ("parallel", "advanced")},
        source_metadata=dict(status="VERIFIED", policy="P368", policy_sha256=extension.POLICY_SHA256,
            final_recovery_verified=True, source_manifest_sha256="a" * 64,
            source_uri="gs://test/p368", outer_iteration=17331, training_seed=20261115,
            group_sampling="objective_mass", policy_sampling_seed=[20261115, 17331]),
        primary="parallel_vs_corrected_advanced_direct_bb100", control="corrected_advanced",
        observation="independent_two_hand_duplicate_deal_group", native_actions="fixed-menu",
        plan=dict(planned_groups=3, planned_hands=6, all_hands_main=True, sample_adaptation=False))
    prior, new, output = tmp_path / "prior", tmp_path / "new", tmp_path / "pooled"
    original_rows = [row(0, 1), row(1, -3), row(2, 8)]
    save_sample(prior, design, original_rows)
    repin(prior, monkeypatch)
    new_design = deepcopy(design)
    new_design["plan"].update(planned_groups=2, planned_hands=4, group_start=3)
    new_design["source_metadata"]["download_uri"] = "gs://new/inputs"
    new_rows = [row(3, -1), row(4, 4)]
    save_sample(new, new_design, new_rows)
    return dict(prior=prior, new=new, output=output, prior_design=design,
                design=new_design, rows=new_rows, original_rows=original_rows)


def test_pinned_full_protocol_and_lightweight_import():
    assert extension.PRIOR_GROUPS == 864 and extension.NEW_GROUPS == 1136
    assert extension.TOTAL_GROUPS == 2000 and 2 * extension.TOTAL_GROUPS == 4000
    assert set(extension.PRIOR_FILES) == {"design.json", "report.json", "main.jsonl"}
    assert all(set(value) == {"sha256", "bytes", "generation"} for value in extension.PRIOR_FILES.values())
    code = ("import sys; from hunl_escher import parallel_search_extension as e; "
            "assert e.NEW_GROUPS == 1136; assert 'numpy' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'scipy' not in sys.modules")
    subprocess.run([sys.executable, "-S", "-c", code], check=True,
                   cwd=Path(__file__).resolve().parents[1])


def test_validates_prior_hashes_and_recomputes_statistics(sample):
    actual = extension.validate_prior(sample["prior"])
    assert actual["status"] == "VERIFIED"
    assert actual["summary"]["completed_hands"] == 6
    assert actual["summary"]["result"]["bb_per_100"] == 200
    assert actual["files"]["design.json"]["generation"] == "123"


def test_changed_original_file_is_rejected_before_reading_analysis(sample):
    with (sample["prior"] / "main.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum/size"):
        extension.validate_prior(sample["prior"])


def test_recomputed_original_score_must_match_report(sample, monkeypatch):
    path = sample["prior"] / "report.json"
    report = json.loads(path.read_text())
    report["result"]["bb_per_100"] += 1
    write_json(path, report)
    repin(sample["prior"], monkeypatch)
    with pytest.raises(ValueError, match="report.result.bb_per_100"):
        extension.validate_prior(sample["prior"])


def test_pools_all_pairs_once_and_reports_fresh_sample_separately(sample):
    original_bytes = {name: (sample["prior"] / name).read_bytes() for name in extension.PRIOR_FILES}
    new_bytes = {name: (sample["new"] / name).read_bytes() for name in extension.PRIOR_FILES}
    pooled = extension.aggregate(sample["prior"], sample["new"], sample["output"])
    assert pooled["status"] == "COMPLETE"
    assert pooled["completed_hands"] == pooled["planned_hands"] == 10
    assert pooled["completed_groups"] == 5 and pooled["missing_groups"] == 0
    assert pooled["result"]["bb_per_100"] == 180
    assert pooled["components"]["fresh_extension"]["result"]["bb_per_100"] == 150
    assert pooled["components"]["original"]["result"]["bb_per_100"] == 200
    assert pooled["components"]["fresh_extension"]["group_start"] == 3
    assert pooled["post_hoc_extension"] and not pooled["confirmatory"]
    assert not pooled["result"]["confirmatory"]
    assert "post-hoc" in pooled["inference_caveat"]
    assert pooled["inference_label"] == "EXPLORATORY_POST_HOC_EXTENSION"
    assert pooled["workers_stopped"]
    saved_rows = [json.loads(line) for line in (sample["output"] / "pooled.jsonl").read_text().splitlines()]
    assert [r["group_id"] for r in saved_rows] == list(range(5))
    assert [r["sample_component"] for r in saved_rows] == ["original"] * 3 + ["fresh_extension"] * 2
    assert json.loads((sample["output"] / "pooled.json").read_text()) == pooled
    assert original_bytes == {name: (sample["prior"] / name).read_bytes() for name in extension.PRIOR_FILES}
    assert new_bytes == {name: (sample["new"] / name).read_bytes() for name in extension.PRIOR_FILES}
    with pytest.raises(FileExistsError, match="never overwrite"):
        extension.aggregate(sample["prior"], sample["new"], sample["output"])


def test_partial_new_pair_is_preserved_but_never_enters_estimate(sample):
    rows = [row(3, -1), row(4, 200, complete=False)]
    save_sample(sample["new"], sample["design"], rows, status="INCOMPLETE_TIME_LIMIT")
    pooled = extension.aggregate(sample["prior"], sample["new"], sample["output"])
    assert pooled["status"] == "INCOMPLETE_TIME_LIMIT"
    assert pooled["completed_hands"] == 8 and pooled["missing_groups"] == 1
    assert pooled["result"]["bb_per_100"] == 125
    assert pooled["result"]["conclusion"] == "incomplete_or_degenerate"
    assert pooled["inference_label"] == "DESCRIPTIVE_INCOMPLETE_EXTENSION"
    assert pooled["partial_groups"][0]["legs_bb"] == [200]
    assert pooled["components"]["fresh_extension"]["result"] is None
    saved_rows = [json.loads(line) for line in (sample["output"] / "pooled.jsonl").read_text().splitlines()]
    assert len(saved_rows) == 5 and saved_rows[-1]["complete"] is False


@pytest.mark.parametrize("mutate,match", [
    (lambda rows: rows.__setitem__(1, deepcopy(rows[0])), "Duplicate pair"),
    (lambda rows: rows[0].update(group_id=2), "outside"),
    (lambda rows: rows[0].update(group_id=5), "outside"),
    (lambda rows: rows[0].update(mean_bb=9), "pair.mean_bb"),
    (lambda rows: rows[0].update(parallel_seats=[0, 0]), "seat-swapped"),
    (lambda rows: rows[0].update(phase="pilot"), "main-study"),
    (lambda rows: rows[0].update(legs_bb=[-201., 0.]), "payoffs"),
    (lambda rows: rows[0].update(legs_bb=[0., 201.]), "payoffs"),
])
def test_invalid_new_journal_cannot_be_pooled(sample, mutate, match):
    mutate(sample["rows"])
    (sample["new"] / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sample["rows"]))
    with pytest.raises(ValueError, match=match):
        extension.aggregate(sample["prior"], sample["new"], sample["output"])
    assert not sample["output"].exists()


@pytest.mark.parametrize("mutate,match", [
    (lambda design: design.update(seed=20261217), "seed"),
    (lambda design: design["identity"].update(checkpoint_sha256="0" * 64), "identity"),
    (lambda design: design["configurations"]["parallel"].update(max_decision_seconds=30), "configurations"),
    (lambda design: design["source_metadata"].update(outer_iteration=17332), "provenance"),
    (lambda design: design["plan"].update(group_start=0), "interval"),
    (lambda design: design.update(native_threads_per_worker=8), "compute"),
])
def test_changed_experiment_cannot_be_pooled(sample, mutate, match):
    mutate(sample["design"])
    save_sample(sample["new"], sample["design"], sample["rows"])
    with pytest.raises(ValueError, match=match):
        extension.aggregate(sample["prior"], sample["new"], sample["output"])


def test_workers_must_stop_before_pooling(sample):
    path = sample["new"] / "report.json"
    report = json.loads(path.read_text())
    report["workers_stopped"] = False
    write_json(path, report)
    with pytest.raises(ValueError, match="workers"):
        extension.aggregate(sample["prior"], sample["new"], sample["output"])


def test_complete_report_cannot_hide_missing_pair(sample):
    (sample["new"] / "main.jsonl").write_text(json.dumps(sample["rows"][0]) + "\n")
    with pytest.raises(ValueError, match="every planned pair"):
        extension.aggregate(sample["prior"], sample["new"], sample["output"])


@pytest.mark.parametrize("suffix", ["", "pooled"])
def test_pooling_cannot_write_inside_protected_prior(sample, suffix):
    original_bytes = {name: (sample["prior"] / name).read_bytes() for name in extension.PRIOR_FILES}
    with pytest.raises(ValueError, match="protected prior"):
        extension.aggregate(sample["prior"], sample["new"], sample["prior"] / suffix)
    assert original_bytes == {name: (sample["prior"] / name).read_bytes() for name in extension.PRIOR_FILES}
    assert not (sample["prior"] / "pooled.json").exists()
    assert not (sample["prior"] / "pooled").exists()


def test_cloud_layout_can_write_beside_nested_prior_directory(sample):
    output = sample["prior"].parent
    result = extension.aggregate(sample["prior"], sample["new"], output)
    assert result["status"] == "COMPLETE" and (output / "pooled.json").exists()
    assert extension.verify_prior_files(sample["prior"])


def test_unterminated_journal_record_is_not_accepted_as_complete(sample):
    path = sample["new"] / "main.jsonl"
    path.write_text(path.read_text().rstrip("\n"))
    with pytest.raises(ValueError, match="final newline"):
        extension.aggregate(sample["prior"], sample["new"], sample["output"])
    assert not sample["output"].exists()
