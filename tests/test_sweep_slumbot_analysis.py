import hashlib
import json

import pytest

from hunl_escher import sweep_slumbot_analysis as analysis


def fixture(tmp_path, monkeypatch, count=4):
    directory = tmp_path / "benchmark"
    directory.mkdir()
    history = tmp_path / "history"
    history.mkdir()
    def write(folder, n, old=False):
        rows = [dict(event="hand_result", ordinal=i, worker_id=i % 4,
                     session_hand_id=i // 4 + 1, raw_bb=1. if i % 2 else -2.) for i in range(n)]
        report = dict(variant="combined", workers_stopped=True, policy_sha256="policy",
            source_manifest_sha256="manifest", search_config={"solver_threads":12},
            tested_source_sha256={"combined_kernel.cpp":"frozen"},
            completed_confirmation_hands=n, completed_pilot_hands=0,
            raw={"main":[row["raw_bb"] for row in rows]},
            total_winnings_bb=sum(row["raw_bb"] for row in rows),
            status="COMPLETE" if n == 4000 else "INCOMPLETE_TIME_LIMIT", unresolved_hands=[],
            worker_seeds=list(range(10 if old else 20, 14 if old else 24)))
        (folder / "report.json").write_text(json.dumps(report))
        (folder / "hand_results.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        return report
    old = write(history, 4000, True)
    current = write(directory, count)
    pins = {name:hashlib.sha256((history/name).read_bytes()).hexdigest()
            for name in ("report.json", "hand_results.jsonl")}
    monkeypatch.setattr(analysis.config, "HISTORICAL_FILES", pins)
    return directory, history, current


def run(directory, history):
    return analysis.write_cumulative_report(directory, history/"report.json", history/"hand_results.jsonl")


def test_complete_pool_preserves_new_report_and_uses_hand_level_variance(tmp_path, monkeypatch):
    directory, history, _ = fixture(tmp_path, monkeypatch, 4000)
    original = (directory / "report.json").read_bytes()
    result = run(directory, history)
    assert result["completed_hands"] == 8000
    assert result["total_winnings_bb"] == -4000
    assert result["estimate"]["bb_per_100"] == -50
    assert result["estimate"]["observations"] == [8000]
    assert result["estimate"]["confirmatory"] is False
    assert result["status"] == "COMPLETE"
    assert (directory / "report.json").read_bytes() == original


def test_incomplete_extension_is_explicit_not_reported_as_8000(tmp_path, monkeypatch):
    directory, history, _ = fixture(tmp_path, monkeypatch)
    result = run(directory, history)
    assert result["completed_hands"] == 4004
    assert result["status"] == "INCOMPLETE_EXTENSION"
    assert result["incomplete_sample_warning"]


@pytest.mark.parametrize("field,value", [("variant","river_sweep"), ("policy_sha256","other"),
    ("search_config",{"solver_threads":16}), ("tested_source_sha256",{}),
    ("workers_stopped",False), ("worker_seeds",[10,11,12,13]), ("total_winnings_bb",99)])
def test_incompatible_or_inconsistent_cohorts_rejected(tmp_path, monkeypatch, field, value):
    directory, history, current = fixture(tmp_path, monkeypatch)
    current[field] = value
    (directory/"report.json").write_text(json.dumps(current))
    with pytest.raises(ValueError):
        run(directory, history)


def test_duplicate_hand_rejected_even_if_winnings_unchanged(tmp_path, monkeypatch):
    directory, history, _ = fixture(tmp_path, monkeypatch)
    path = directory/"hand_results.jsonl"
    rows = path.read_text().splitlines()
    rows[2] = rows[0]
    path.write_text("\n".join(rows)+"\n")
    with pytest.raises(ValueError, match="duplicate"):
        run(directory, history)


def test_historical_tampering_rejected(tmp_path, monkeypatch):
    directory, history, _ = fixture(tmp_path, monkeypatch)
    with (history/"report.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        run(directory, history)


@pytest.mark.parametrize("count", [8000, 30])
def test_two_historical_cohorts_and_fresh_sample(tmp_path, monkeypatch, count):
    directory, history, current = fixture(tmp_path, monkeypatch, count)
    current.update(status="COMPLETE" if count == 8000 else "INCOMPLETE_TIME_LIMIT")
    (directory / "report.json").write_text(json.dumps(current))
    previous = json.loads((history / "report.json").read_text())
    previous.update(worker_seeds=[30, 31, 32, 33])
    (history / "extension_report.json").write_text(json.dumps(previous))
    (history / "extension_hand_results.jsonl").write_bytes((history / "hand_results.jsonl").read_bytes())
    monkeypatch.setattr(analysis.config, "EXTEND_16K", True)
    monkeypatch.setattr(analysis.config, "TOTAL_HANDS", 8000)
    for path in history.glob("extension_*"):
        monkeypatch.setitem(analysis.config.HISTORICAL_FILES, path.name,
                            hashlib.sha256(path.read_bytes()).hexdigest())
    result = run(directory, history)
    assert result["planned_hands"] == 16000
    assert [c["completed_hands"] for c in result["cohorts"]] == [4000, 4000, count]
    assert result["estimate"]["observations"] == [8000 + count]
    assert (result["status"] == "COMPLETE") == (count == 8000)
    current["worker_seeds"] = previous["worker_seeds"]
    (directory / "report.json").write_text(json.dumps(current))
    with pytest.raises(ValueError, match="reused"):
        run(directory, history)


@pytest.mark.parametrize("count", [2550, 25])
def test_recovery_keeps_prior_gaps_and_counts_only_settled_hands(tmp_path, monkeypatch, count):
    directory, history, current = fixture(tmp_path, monkeypatch, count)
    cfg = analysis.config
    monkeypatch.setattr(cfg, "RESUME_16K", True)
    monkeypatch.setattr(cfg, "EXTEND_16K", True)
    monkeypatch.setattr(cfg, "TOTAL_HANDS", 2550)
    monkeypatch.setattr(cfg, "search_configuration", lambda: current["search_config"])
    previous = json.loads((history / "report.json").read_text())
    previous["fresh_hand_attempts"] = 4000
    (history / "report.json").write_text(json.dumps(previous))
    (history / "extension_report.json").write_text(json.dumps(dict(previous, worker_seeds=[30,31,32,33])))
    (history / "extension_hand_results.jsonl").write_bytes((history / "hand_results.jsonl").read_bytes())
    gaps = [5443, 5444, 5445, 5449]
    partial = dict(previous, fresh_hand_attempts=5450, completed_confirmation_hands=5446,
        unresolved_hands=[dict(ordinal=i) for i in gaps], total_hand_cap=8000,
        status="INCOMPLETE_PROVIDER_ERROR", error_type="AmbiguousOutcome",
        worker_seeds=list(range(36822101, 36822105)), total_winnings_bb=5446, raw={"main":[1]*5446})
    (history / "partial_report.json").write_text(json.dumps(partial))
    (history / "partial_hand_results.jsonl").write_text("".join(json.dumps(dict(
        event="hand_result", ordinal=i, worker_id=i % 4, session_hand_id=i // 4 + 1,
        raw_bb=1)) + "\n" for i in range(5450) if i not in gaps))
    for path in history.iterdir():
        monkeypatch.setitem(cfg.HISTORICAL_FILES, path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    current.update(fresh_hand_attempts=count, status="COMPLETE" if count == 2550 else "INCOMPLETE_TIME_LIMIT")
    (directory / "report.json").write_text(json.dumps(current))
    pooled = run(directory, history)
    assert pooled["status"] == "INCOMPLETE_EXTENSION"
    assert pooled["planned_hands"] == 16000 and pooled["completed_hands"] == 13446 + count
    assert pooled["estimate"]["full_fixed_sample"] is False
    extension = pooled["resumed_extension"]
    assert extension["completed_hands"] == 5446 + count
    assert extension["attempts"] == 5450 + count
    assert extension["total_winnings_bb"] == 5446 + current["total_winnings_bb"]
    assert extension["continuation_complete"] == (count == 2550)
    partial["fresh_hand_attempts"] = 5446
    with pytest.raises(ValueError, match="remaining attempt budget"):
        cfg.validate_interrupted_report(partial)
