"""Independent-pair inference, fail-closed aggregation, and archive-only spawn."""
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from experiments.p368_advanced_replication import evaluate, protocol


def pair(group_id, mean=None, searched=1):
    mean = float((group_id % 3) + 1 if mean is None else mean)
    return dict(group_id=group_id, phase="confirmatory", complete=True,
        search_seats=[0, 1], legs_bb=[mean + 1, mean - 1], mean_bb=mean,
        search_decisions=4, baseline_decisions=4,
        diagnostics=dict(decisions=4, searched_decisions=searched))


@pytest.fixture
def small_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(protocol, "TOTAL_GROUPS", 12)
    monkeypatch.setattr(protocol, "GROUPS_PER_SHARD", 3)
    monkeypatch.setattr(protocol, "verify_reference", lambda root: {})
    monkeypatch.setattr(evaluate, "_runtime_versions", lambda: dict(protocol.RUNTIME_VERSIONS))
    checkpoint = tmp_path / "checkpoint.pkl"
    checkpoint.write_bytes(b"synthetic verification fixture; never deserialized")
    monkeypatch.setattr(protocol, "POLICY_SHA256", protocol.sha256(checkpoint))
    return checkpoint


class FakeRunner:
    def __init__(self, *_):
        self.closed = False
        self.calls = []

    def collect(self, group_ids, deadline, callback):
        self.calls.append(list(group_ids))
        for group_id in reversed(group_ids):
            callback("leg_progress", dict(group_id=group_id, phase="confirmatory",
                complete=False, legs_bb=[1.]))
            callback("group_complete", pair(group_id))
        return dict(error=None, partial=[], submitted_group_ids=list(group_ids))

    def close(self):
        self.closed = True


def run_fake(tmp_path, checkpoint, index=0, runner=None):
    runner = runner or FakeRunner()
    output = tmp_path / "shards" / str(index)
    report = evaluate.run_shard(tmp_path / "reference", checkpoint, output,
        index, 60., runner_factory=lambda *_: runner)
    return output, report, runner


def test_shard_uses_global_ids_and_pair_level_uncertainty(tmp_path, small_protocol):
    output, report, runner = run_fake(tmp_path, small_protocol, index=2)
    assert runner.calls == [[6, 7, 8]] and runner.closed
    assert report["status"] == "COMPLETE" and report["complete_fixed_sample"]
    assert report["result"]["conclusion"] == "descriptive_shard_only"
    assert not report["result"]["confirmatory"]
    assert report["result"]["observations"] == [3]
    assert report["completed_hands"] == 6
    assert report["result"]["standard_error_bb100"] == pytest.approx(100 / 3 ** .5)
    assert report["result"]["bb_per_100"] == 200.
    assert report["binding"]["seed"] == 20261213
    assert report["binding"]["search_config"] == protocol.SEARCH_CONFIG
    assert (output / "pairs.jsonl").read_bytes().endswith(b"\n")
    assert len(evaluate._read_pairs(output / "pairs.jsonl")) == 3
    assert json.loads((output / "partial.json").read_text())["missing_group_ids"] == []
    with pytest.raises(FileExistsError, match="resumption and pooling"):
        run_fake(tmp_path, small_protocol, index=2)


@pytest.mark.parametrize("failure", ["deadline", "error", "duplicate", "shutdown"])
def test_incomplete_error_and_shutdown_never_confirm(tmp_path, small_protocol, failure):
    class Interrupted(FakeRunner):
        def collect(self, ids, deadline, callback):
            self.calls.append(list(ids))
            callback("group_complete", pair(ids[0]))
            if failure == "error":
                raise RuntimeError("worker broke")
            if failure == "duplicate":
                callback("group_complete", pair(ids[0]))
            if failure == "shutdown":
                callback("group_complete", pair(ids[1]))
                callback("group_complete", pair(ids[2]))
            return dict(error=None, submitted_group_ids=ids,
                partial=[dict(group_id=ids[1], complete=False, legs_bb=[200.])])

        def close(self):
            self.closed = True
            if failure == "shutdown":
                raise RuntimeError("cannot join")

    output, report, runner = run_fake(tmp_path, small_protocol, runner=Interrupted())
    assert runner.closed and len(runner.calls) == 1
    assert report["status"] != "COMPLETE"
    assert not report["complete_fixed_sample"]
    assert report["inference_label"] == "DESCRIPTIVE"
    assert not (report["result"] or {}).get("confirmatory", False)
    assert report["completed_groups"] == (3 if failure == "shutdown" else 1)
    assert len(evaluate._read_pairs(output / "pairs.jsonl")) == report["completed_groups"]


def test_search_never_applied_has_explicit_nonconfirmatory_status(tmp_path, small_protocol):
    class NoSearch(FakeRunner):
        def collect(self, ids, deadline, callback):
            for group_id in ids:
                callback("group_complete", pair(group_id, mean=0., searched=0))
            return dict(error=None, partial=[], submitted_group_ids=ids)

    _, report, runner = run_fake(tmp_path, small_protocol, runner=NoSearch())
    assert runner.closed and report["complete_fixed_sample"]
    assert report["status"] == "SEARCH_NEVER_APPLIED"
    assert report["result"]["conclusion"] == "advanced_search_never_applied"
    assert not report["result"]["confirmatory"]


def four_shards(tmp_path, checkpoint):
    return [run_fake(tmp_path, checkpoint, index=index)[0] for index in range(4)]


def test_aggregate_recomputes_from_all_unique_global_pairs(tmp_path, small_protocol):
    roots = four_shards(tmp_path, small_protocol)
    result = evaluate.aggregate(list(reversed(roots)), tmp_path / "combined")
    assert result["status"] == "COMPLETE"
    assert result["completed_groups"] == 12 and result["completed_hands"] == 24
    assert result["result"]["observations"] == [12]
    assert result["result"]["bb_per_100"] == 200.
    assert result["result"]["confirmatory"]
    assert [row["group_id"] for row in evaluate._read_pairs(tmp_path / "combined/pairs.jsonl")] == list(range(12))
    with pytest.raises(ValueError, match="distinct shard"):
        evaluate.aggregate([roots[0]] * 4, tmp_path / "bad")


@pytest.mark.parametrize("mutation", ["identity", "report", "raw", "duplicate", "truncated"])
def test_aggregate_rejects_source_mismatch_and_tampering(tmp_path, small_protocol, mutation):
    roots = four_shards(tmp_path, small_protocol)
    root = roots[0]
    report = json.loads((root / "report.json").read_text())
    if mutation == "identity":
        report["binding"]["reference_sha256"] = "wrong source"
    elif mutation == "report":
        report["result"]["bb_per_100"] = 999999.
    else:
        rows = evaluate._read_pairs(root / "pairs.jsonl")
        if mutation == "raw":
            rows[0]["mean_bb"] += 1
        elif mutation == "duplicate":
            rows.append(rows[0])
        data = "".join(json.dumps(row) + "\n" for row in rows)
        if mutation == "truncated":
            data = data.rstrip("\n")
        (root / "pairs.jsonl").write_text(data)
        report["pairs_sha256"] = protocol.sha256(root / "pairs.jsonl")
    protocol.write_json(root / "report.json", report)
    with pytest.raises(ValueError):
        evaluate.aggregate(roots, tmp_path / "combined")


def test_valid_incomplete_shard_makes_entire_aggregate_descriptive(tmp_path, small_protocol):
    class Partial(FakeRunner):
        def collect(self, ids, deadline, callback):
            callback("group_complete", pair(ids[0]))
            return dict(error=None, partial=[], submitted_group_ids=[ids[0]])

    roots = [run_fake(tmp_path, small_protocol, index=index,
                     runner=Partial() if index == 3 else FakeRunner())[0] for index in range(4)]
    report = evaluate.aggregate(roots, tmp_path / "combined")
    assert report["status"] == "INCOMPLETE"
    assert report["missing_group_ids"] == [10, 11]
    assert not report["result"]["confirmatory"]


def test_preflight_rejects_wrong_checkpoint_and_runtime_before_start(tmp_path, small_protocol, monkeypatch):
    wrong = tmp_path / "wrong.pkl"
    wrong.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="Checkpoint fingerprint"):
        run_fake(tmp_path, wrong)
    monkeypatch.setattr(evaluate, "_runtime_versions", lambda: {})
    with pytest.raises(ValueError, match="Runtime versions"):
        run_fake(tmp_path, small_protocol)
    assert not (tmp_path / "shards/0/design.json").exists()


@pytest.mark.parametrize("max_seconds", [0., -1., float("inf"), 86401.])
def test_evaluation_budget_cannot_exceed_frozen_limit(tmp_path, small_protocol, max_seconds):
    with pytest.raises(ValueError, match="frozen evaluation budget"):
        evaluate.run_shard(tmp_path, small_protocol, tmp_path / "output", 0, max_seconds)


def test_spawned_worker_runs_verified_archive_in_fresh_process(tmp_path):
    """Actual native game/checkpoint/old search imports, never the current package.

    A fresh test-only main module changes worker constants for a tiny synthetic
    checkpoint. Production entry points expose no such configuration override.
    """
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "spawn_smoke.py"
    script.write_text(textwrap.dedent(f'''\
        from pathlib import Path
        import sys
        import time
        sys.path.insert(0, {str(root)!r})
        from experiments.p368_advanced_replication import evaluate, protocol
        root = Path({str(tmp_path)!r})
        reference = root / "reference"
        checkpoint = root / "synthetic.pkl"
        protocol.WORKERS = 1
        if checkpoint.exists():
            protocol.POLICY_SHA256 = protocol.sha256(checkpoint)
        if __name__ == "__main__":
            protocol.extract_reference(reference)
            protocol.activate_reference(reference)
            import pickle
            import torch
            from hunl_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION
            from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
            from hunl_escher.game import load_hunl_game
            torch.set_num_threads(1)
            encoder = HUNLFeatureEncoder()
            model = StructuredHUNLMLP(encoder.policy_layout, [8], 7, branch_width=4)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.output.bias[0] = 1000.  # End both real-engine legs preflop.
            checkpoint.write_bytes(pickle.dumps(dict(type=CHECKPOINT_TYPE,
                version=CHECKPOINT_VERSION, game=load_hunl_game().definition(),
                feature_encoder=encoder.metadata(), policy_model=model.checkpoint_metadata(),
                policy_state_dict=model.state_dict())))
            protocol.POLICY_SHA256 = protocol.sha256(checkpoint)
            runner = evaluate.SpawnRunner(reference, checkpoint)
            completed = []
            try:
                collection = runner.collect([0, 1], time.monotonic() + 60,
                    lambda event, row: completed.append(row) if event == "group_complete" else None)
            finally:
                runner.close()
            assert collection["error"] is None, collection
            assert len(completed) == 2 and runner.closed, collection
            for row in completed:
                evaluate._validate_row(row, {{0, 1}})
            assert protocol.sha256(checkpoint) == protocol.POLICY_SHA256
            interrupted = evaluate.SpawnRunner(reference, checkpoint)
            workers = list(interrupted.pool._pool)
            try:
                incomplete = interrupted.collect([0, 1], time.monotonic() + .02,
                    lambda *_: None)
            finally:
                interrupted.close()
            assert incomplete["submitted_group_ids"] == [0], incomplete
            assert incomplete["partial"] and interrupted.closed
            assert all(not worker.is_alive() for worker in workers)
            print("ARCHIVE_SPAWN_OK")
        '''))
    result = subprocess.run([sys.executable, str(script)], cwd=root,
        capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ARCHIVE_SPAWN_OK" in result.stdout
