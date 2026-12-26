"""Single-task offline replay of the five private Combined cohorts. No provider traffic."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import time

from . import range_dcfr_followup as reference
from .parallel_search_cloud import download_policy, storage, write_json

RUN = "hunl-p368-full-stack-audit-20261226"
ORIGINAL = "hunl-p368-combined-slumbot-20261218-r2"
FROZEN = {
    "combined_range_search.py": "57ed6593089f892eb014c68365d05339bc9c058dcc717a9acb7d54299baa02ff",
    "combined_kernel.cpp": "71c867c4a1d492d4aa4f699804313eab5f45b93a22aa61159f41fe1a6895fd4a",
}
TASK_SECONDS = 8 * 3600
RESERVE = 600
SEED = 36826129
ANALYTICS = ("design.json", "source_verification.json", "progress.json", "opportunities.jsonl",
             "cases.jsonl", "decisions.jsonl", "report.json", "summary.md", "status.json")


def inputs():
    data = json.loads(Path(__file__).with_name("full_stack_inputs.json").read_text())
    if data["cohorts"][0]["run"] != ORIGINAL or len(data["cohorts"]) != 5:
        raise ValueError("Unexpected history")
    return data


def pins():
    files = {"reference/" + k: v for k, v in reference.pins("slumbot").items()}
    for cohort in inputs()["cohorts"]:
        for name, pin in cohort["files"].items():
            relative = cohort["run"] + "/" + name
            files[relative] = dict(pin, uri=reference.ROOT + cohort["run"] + "/benchmark/" + name)
    return files


def design():
    return dict(experiment="hunl_p368_full_stack_audit_v1", hands=16000, cases=129, late_decisions=183,
                excluded_unsettled=8, policy_sha256=inputs()["policy_sha256"], original=FROZEN,
                control="Combined with recorded iteration ceiling", challenger="Range/DCFR",
                challenger_reference=reference.REFERENCE, challenger_model_weight=reference.WEIGHT,
                reference="Frozen P368", seconds_per_decision=60, workers=2, threads=12, seed=SEED,
                preflop_samples_per_holding=2048, postflop="exact all-in runouts",
                range_odds_log_tilts=dict(stronger=1., much_stronger=2., bluff_heavy=-1.),
                primary="Realised call versus fold differences across all settled calls",
                secondary="Conditional frozen-profile comparisons on historical full-stack paths",
                training=False, new_hands=0, inputs=pins())


def fetch(directory, uri):
    for name, pin in pins().items():
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        storage("cp", uri + "/inputs/audit/" + name, dest)
        if dest.stat().st_size != pin["size"] or hashlib.sha256(dest.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError("Replay input checksum mismatch " + name)
    report = json.loads((directory/"reference/report.json").read_text())
    if (report["status"] != "COMPLETE" or not report["workers_stopped"]
            or report["completed_pairs"] != reference.ORIGINAL_PAIRS or not report["solver_gate"]["passed"]
            or not report["model_gate"]["passed"] or report["model_gate"]["weight"] != reference.WEIGHT):
        raise ValueError("Unqualified predictor reference")
    return directory / "reference/model.npz"


def replay(hands, checkpoint, model, deadline, completed, publish, status):
    from .combined_affinity import allocate_cpu_sets
    from .full_stack_replay import worker
    from .sweep_weight_evaluate import _stop
    ctx = mp.get_context("spawn")
    cpus = allocate_cpu_sets(2, 12)
    tasks, messages = ctx.Queue(), ctx.Queue()
    processes = []
    ready = set()
    status["workers_stopped"] = False
    try:
        for i in range(2):
            p = ctx.Process(target=worker, args=(i, tasks, messages, cpus[i], checkpoint,
                                                model, inputs()["search_config"]))
            p.start()
            processes.append(p)
        # Schedule the largest observed cases first. Seeds are independent of
        # worker assignment. Outcomes are kept in the coordinator.
        pending = sorted(enumerate(hands.items()), key=lambda item:
                         sum(d.view.street >= 2 for d in item[1][1]))
        outstanding = set()
        def dispatch():
            if pending:
                idx, (key, ds) = pending.pop()
                outstanding.add(key)
                tasks.put((key, ds, SEED + idx))

        last = time.monotonic()
        while len(completed) < len(hands):
            if time.monotonic() >= deadline:
                raise TimeoutError("Audit stopped for publication")
            try:
                event, key, payload = messages.get(timeout=2)
            except queue.Empty:
                if any(p.exitcode is not None for p in processes):
                    raise RuntimeError("Replay worker exited early")
                if time.monotonic() - last > 1800:
                    raise TimeoutError("No replay progress for 30 minutes")
                continue
            if event == "ready" and key not in ready and payload == cpus[key]:
                ready.add(key)
                if len(ready) == 2:
                    dispatch()
                    dispatch()
            elif event == "case" and key in outstanding and len(payload) == len(hands[key]):
                completed[key] = payload
                outstanding.remove(key)
                dispatch()
                if len(completed) % 8 == 0 or time.monotonic()-last >= 900:
                    publish()
                    last = time.monotonic()
            elif event == "error":
                raise RuntimeError(payload)
            else:
                raise ValueError("Unexpected replay message")
        for _ in processes:
            tasks.put(None)
        for p in processes:
            p.join(30)
            if p.exitcode != 0:
                raise RuntimeError("Replay worker did not exit normally")
    finally:
        status["workers_stopped"] = _stop(processes)
        if not status["workers_stopped"]:
            raise RuntimeError("Failed to stop replay workers")
        tasks.cancel_join_thread()
        tasks.close()
        messages.close()


def run(workspace, source_uri, output_uri):
    from .full_root_cloud import verify_source_integrity
    from .full_stack_history import census
    from .full_stack_report import write_analysis
    from .full_stack_replay import original_engine
    from .benchmark_sources import benchmark_profile
    if source_uri != benchmark_profile(368)["uri"] or output_uri != reference.ROOT + RUN:
        raise ValueError("Unexpected audit destination or P368 source")
    start = float(os.environ["FULL_STACK_STARTED"])
    deadline = time.monotonic() + TASK_SECONDS - RESERVE - max(0., time.time()-start)
    output = Path(workspace)/"analysis"
    output.mkdir(parents=True, exist_ok=False)
    completed, data = {}, None
    status = dict(status="RUNNING", workers_stopped=None, completed_cases=0)
    def publish():
        status["completed_cases"] = len(completed)
        write_json(output/"progress.json", dict(completed_cases=len(completed), target=129,
                    elapsed_seconds=time.time()-start, status=status["status"]))
        if data is not None:
            write_analysis(output, data, completed, status["status"])
        write_json(output/"status.json", status)
        # Publish the completion marker last. Never sync the workspace.
        files = [output/name for name in ANALYTICS[:-1] if (output/name).is_file()]
        storage("cp", *files, output_uri + "/")
        storage("cp", output/"status.json", output_uri + "/status.json")

    try:
        integrity = verify_source_integrity()
        sources = reference.verify_sources()
        original_engine().warmup_compiled()
        native = original_engine().verify_backend()
        if native["status"] != "VERIFIED":
            raise ValueError("Historical solver failed numerical verification")
        write_json(output/"design.json", design())
        root = Path(workspace)/"history"
        model = fetch(root, output_uri)
        checkpoint, policy = download_policy(source_uri, Path(workspace)/"policy",
                                            download_uri=output_uri + "/inputs")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != inputs()["policy_sha256"]:
            raise ValueError("Historical P368 mismatch")
        write_json(output/"source_verification.json", dict(integrity=integrity, frozen=sources,
                   policy=policy, archived_combined=FROZEN, historical_backend=native,
                   history_checksums_verified=True))
        data, hands = census(root, inputs())
        publish()
        replay(hands, checkpoint, model, deadline, completed, publish, status)
        status["status"] = "COMPLETE"
    except BaseException as exc:
        status.update(status="INCOMPLETE", reason=str(exc)[:2000])
        raise
    finally:
        publish()


def main():
    def interrupt(signum, frame):
        raise KeyboardInterrupt("Batch termination requested")
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
