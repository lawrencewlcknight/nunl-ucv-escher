"""No cloud writes. Reconstruct the non-contiguous failure and the release gates."""
import hashlib
import json
import subprocess
import time

import numpy as np
import pytest

from test_range_dcfr import launch
import launch_range_v2_recovery as group
from hunl_escher import combined_affinity, full_root_evaluate, range_dcfr_cloud
from hunl_escher import range_v2_cloud as cloud, range_v2_recovery as recovery
from hunl_escher.range_v2_model import PredictorV2, RangeNet


def pair(index):
    return dict(group_id=index, phase="main", complete=True, general_seats=[0, 1],
                legs_bb=[2., 1.], mean_bb=1.5, range_audit=[])


def echo_worker(pipe, *_):
    while True:
        index = pipe.recv()
        if index is None:
            return
        pipe.send(("row", pair(index)))


def test_sparse_dispatch(monkeypatch):
    monkeypatch.setattr(combined_affinity, "allocate_cpu_sets", lambda *a: [[0], [1]])
    report, seen = {}, []
    def run(indices):
        range_dcfr_cloud.parallel("main", len(indices), None, None, time.monotonic()+30,
                                  seen.append, report, indices=indices, worker=echo_worker)
    run([8, 16, 17, 18, 19])
    assert report["workers_stopped"]
    assert sorted(r["group_id"] for r in seen) == [8, 16, 17, 18, 19]
    with pytest.raises(ValueError, match="indices"):
        run([8, 8])
    with pytest.raises(ValueError, match="pair"):
        recovery.validate_rows([pair(0), pair(0)], [0, 1])
    with pytest.raises(ValueError, match="pair"):
        recovery.validate_rows([dict(pair(0), complete=False)], [0])


def test_recover_model_and_match(tmp_path, monkeypatch):
    cfg = recovery.cfg
    weights = np.full((16, 2), .25)
    model = PredictorV2(RangeNet(), None, weights)
    model.save(tmp_path/"general.npz")
    PredictorV2(model.net, None, weights, np.zeros((16, 2, 7))).save(tmp_path/"private.npz")
    marker = dict(status="FAILED", stage="MAIN", workers_stopped=True, teacher_deals=4800,
                  completed_pairs=15)
    blobs = {"model.npz": b"v1", "report.json": b"{}"}
    def add(name, data):
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        blobs["recovery/"+name] = raw
        monkeypatch.setitem(recovery.FILES, name, ("123", len(raw), hashlib.sha256(raw).hexdigest()))
    add("launch.json", dict(plan_sha256=recovery.ORIGINAL_PLAN, source_sha256=recovery.ORIGINAL_SOURCE,
                             job_name=cloud.RUN, evaluation_design=cloud.design()))
    add("cloud_status.json", marker)
    add("report.json", dict(marker, target_pairs=1200, interrupted_indices=[8, 16],
                            teacher_positions=20869, private_gain=.7, encoded_n4d=4000, encoded_c4=4000))
    add("main.jsonl", b"".join(json.dumps(pair(i)).encode()+b"\n" for i in reversed(recovery.RETAINED)))
    add("validation.json", dict(tuning=dict(weights=weights.tolist())))
    add("private_validation.json", dict(mean_gain_nats_per_hand=.7))
    for name in ("general.npz", "private.npz"):
        add("artifacts/"+name, (tmp_path/name).read_bytes())
    add("artifacts.json", recovery.manifest())
    monkeypatch.setattr(cfg, "pins", lambda _: {name: dict(size=len(data),
        sha256=hashlib.sha256(data).hexdigest()) for name, data in blobs.items() if "/" not in name})
    monkeypatch.setattr(cfg, "verify_reference", lambda *a: None)
    monkeypatch.setattr(cfg, "load_predictor", lambda *a: None)
    monkeypatch.setattr(recovery, "storage", lambda cmd, uri, path:
                        path.write_bytes(blobs[uri.split("/inputs/range-dcfr/")[1]]))
    monkeypatch.setenv("RANGE_DCFR_STARTED", str(int(time.time())))
    monkeypatch.setattr(cloud, "verify_source_integrity", lambda: {})
    monkeypatch.setattr(cloud, "storage", lambda *a: None)
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **kw: (tmp_path/"inputs/P368.pkl", {}))
    monkeypatch.setattr(full_root_evaluate, "_initialize", lambda *a: (None, None))

    def simulate(stage, count, checkpoint, assets, deadline, consume, report, *, worker, indices):
        assert stage == "main" and count == len(indices) == 1185
        assert list(indices) == [8, *range(16, 1200)]
        assert report["completed_pairs"] == 15 and worker is cloud._worker
        assert PredictorV2.load(assets/"general.npz", None).offsets is None
        for index in indices:
            consume(pair(index))
    monkeypatch.setattr(cloud, "parallel", simulate)
    uri = cfg.ROOT+recovery.RUN
    r = cloud.run_worker(tmp_path, cloud.benchmark_profile(368)["uri"], uri, recover=True)
    assert r["new_pairs"] == 1185 and r["completed_pairs"] == 1200 and r["status"] == "COMPLETE"
    assert r["completed_hands"] == 2400 and r["live_slumbot_hands"] == 0 and r["private_gain"] == .7
    assert r["result"]["observations"] == [1200] and r["candidate_total_bb"] == 3600
    records = (tmp_path/"analytics/main.jsonl").read_text().splitlines()
    recovery.validate_rows([json.loads(s) for s in records], range(1200))
    blobs["recovery/artifacts/general.npz"] += b"!"
    with pytest.raises(ValueError, match="differs"):
        recovery.restore(tmp_path/"other", tmp_path/"analytics", uri)


def test_recovery_chain(tmp_path, monkeypatch):
    jobs = group.bundles(tmp_path)
    assert jobs == group.bundles(tmp_path)
    parent_dir, parent = jobs[0]
    assert parent["job_name"] == recovery.RUN and parent["training"] is False
    assert not parent["slumbot"] and parent["fresh_groups"] == 1185
    assert "--recover" in (parent_dir/"run.sh").read_text()
    assert not any("hands.jsonl" in str(cmd) for cmd in parent["commands"])
    binding = [parent["plan_sha256"], parent["source_sha256"]]
    for directory, plan in jobs:
        subprocess.run(["bash", "-n", str(directory/"run.sh")], check=True)
        assert plan["machine"] == "c4-highcpu-24" and plan["region"] == "us-central1"
        assert plan["bucket_location"] == "EUROPE-WEST1" and plan["max_retry_count"] == 0
        if directory == parent_dir:
            continue
        assert plan["recovered_v2"] == binding
        assert plan["evaluation_design"]["source"] == recovery.RUN
        assert "--recovered-v2 " + " ".join(binding) in (directory/"run.sh").read_text()
        assert "private.npz" not in json.dumps(plan)
    marker = dict(status="COMPLETE", workers_stopped=True, completed_pairs=1200, teacher_deals=4800)
    report = dict(marker, experiment=cloud.design()["experiment"], recovery=recovery.provenance(),
                  completed_hands=2400, new_pairs=1185, unscored_pairs=0, partial_pairs=0)
    validation = dict(held_out=dict(overall=dict(positions=1970, learned_js=.01, baseline_js=.02,
                      expected_log_gain=.04, dealt_log_gain=.05)), tuning=dict(weights=[[.25, .5]]*16))
    records = dict(zip(launch.multi.RECORDS, [parent, report, marker, validation, recovery.manifest()]))
    assert launch.multi.check_records(records, binding) == recovery.manifest()["general.npz"]
    for name, change in [("report.json", dict(new_pairs=1184)), ("cloud_status.json", dict(status="FAILED")),
                         ("report.json", dict(workers_stopped=False)), ("artifacts.json", {"general.npz": {}})]:
        with pytest.raises(ValueError):
            launch.multi.check_records({**records, name: dict(records[name], **change)}, binding)
    with pytest.raises(ValueError):
        launch.multi.check_records(records, ["0"*64, binding[1]])

    submitted = []
    def run(cmd, **kwargs):
        if cmd[1:4] == ["batch", "jobs", "list"]:
            response = [dict(name=parent["job_name"], status=dict(state="RUNNING"))]
        elif cmd[1:3] == ["storage", "cat"]:
            assert cmd[3] == parent["uri"]+"/launch.json"
            response = parent
        else:
            assert cmd[1:4] == ["batch", "jobs", "describe"] and cmd[4] == recovery.RUN
            return subprocess.CompletedProcess(cmd, 0, stdout=next(states))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(response))
    def submit(directory, *, wait_for_v2):
        assert wait_for_v2
        launch.await_v2(launch.validate_prepared(directory), True)
        submitted.append(directory.name)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(launch.time, "sleep", lambda *_: None)
    monkeypatch.setattr(launch, "submit_prepared", submit)
    states = iter(["RUNNING", "FAILED"])
    with pytest.raises(RuntimeError, match="FAILED"):
        group.submit(jobs)
    assert not submitted
    states = iter(["RUNNING", "SUCCEEDED", "SUCCEEDED"])
    group.submit(jobs)
    assert submitted == ["multi-range", "continual"]
