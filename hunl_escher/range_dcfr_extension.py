"""Additional independent duplicate deals for the frozen P368 range/DCFR match."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

from . import range_dcfr_followup as cfg
from .benchmark_sources import benchmark_profile
from .full_root_cloud import verify_source_integrity
from .parallel_search_cloud import download_policy, storage, write_json
from .range_dcfr_cloud import parallel, RESERVE

TASK_SECONDS = 56 * 3600
ANALYTICS = ("design.json", "report.json", "cumulative_report.json", "summary.md",
             "main.jsonl", "source_verification.json", "cloud_status.json")


def verify_previous(directory, report):
    from .range_dcfr_evaluate import summarize
    with (directory / "main.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != cfg.ORIGINAL_PAIRS or not all(row["complete"] and row["phase"] == "main" for row in rows)
            or sorted(row["group_id"] for row in rows) != list(range(cfg.ORIGINAL_PAIRS))):
        raise ValueError("Original paired sample is incomplete or duplicated")
    checked = summarize(rows)
    if (checked["candidate_total_bb"] != report["candidate_total_bb"]
            or not math.isclose(checked["result"]["bb_per_100"], report["result"]["bb_per_100"])):
        raise ValueError("Original score does not match the original paired journal")
    return rows


def summarize_followup(previous, fresh):
    from .range_dcfr_evaluate import summarize
    ids = [row["group_id"] for row in fresh]
    if (len(set(ids)) != len(ids) or any(type(i) is not int or not cfg.ORIGINAL_PAIRS <= i < cfg.TARGET_PAIRS
                                        for i in ids) or any(row["phase"] != "main" for row in fresh)):
        raise ValueError("Overlapping, duplicate or invalid extension deal")
    new = summarize(fresh, first_id=cfg.ORIGINAL_PAIRS, target=cfg.FRESH_PAIRS)
    pooled = summarize(previous + fresh, target=cfg.TARGET_PAIRS)
    pooled.update(reference_run=cfg.REFERENCE, historical_pairs=len(previous),
                  fresh_pairs=new["completed_pairs"], exploratory=True,
                  status="COMPLETE" if not pooled["missing_pairs"] else "INCOMPLETE",
                  interpretation="Descriptive pooled result. The extension followed inspection of the first 1,200 pairs.")
    return new, pooled


def summary(report, pooled):
    lines = ["# P368 range/DCFR versus Combined", "", f"Status **{report['status']}**.", ""]
    for label, sample in (("Fresh deals", report), ("Pooled sample", pooled)):
        if sample is None:
            continue
        lines.append(f"## {label}")
        lines.append(f"{sample['completed_pairs']:,} of {sample['target_pairs']:,} seat-swapped pairs completed.")
        if sample["result"]:
            result = sample["result"]
            lo, hi = result["interval"]
            lines.append(f"Candidate return **{result['bb_per_100']:+.2f} bb/100** "
                         f"with a paired 95% interval of [{lo:+.2f}, {hi:+.2f}].")
        lines.append("")
    lines.append("Only complete pairs count. The pooled estimate includes the original 1,200 pairs once "
                 "and is descriptive because the original result informed the extension decision.")
    return "\n".join(lines) + "\n"


def run_worker(workspace, source_uri, output_uri):
    if (source_uri != benchmark_profile(368)["uri"]
            or output_uri != cfg.ROOT + cfg.RUNS["extension"]):
        raise ValueError("Unpinned range/DCFR extension destination or source")
    started = int(os.environ["RANGE_DCFR_STARTED"])
    elapsed = time.time() - started
    if not 0 <= elapsed < TASK_SECONDS - RESERVE:
        raise TimeoutError("Invalid or exhausted Batch clock")
    deadline = time.monotonic() + TASK_SECONDS - RESERVE - elapsed
    root = Path(workspace)
    output = root / "analytics"
    output.mkdir(parents=True, exist_ok=False)
    design = cfg.design("extension")
    write_json(output / "design.json", design)
    report = dict(experiment=design["experiment"], status="PREPARING", workers_stopped=True,
                  started_unix=started, reference_run=cfg.REFERENCE, target_pairs=cfg.FRESH_PAIRS,
                  completed_pairs=0, completed_hands=0, result=None)
    fresh, previous, pooled = [], None, None

    def publish():
        count = sum(bool(row["complete"]) for row in fresh)
        report.update(completed_pairs=count, completed_hands=2*count, elapsed_seconds=time.time()-started)
        write_json(output / "report.json", report)
        storage("rsync", "--recursive", output, output_uri)
        marker = root / "cloud_status.json"
        write_json(marker, dict(status=report["status"], completed_pairs=count,
                                workers_stopped=report["workers_stopped"], updated_unix=time.time()))
        storage("cp", marker, output_uri + "/cloud_status.json")

    def consume(row):
        fresh.append(row)
        with (output / "main.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        if len(fresh) % 64 == 0:
            publish()

    try:
        integrity = verify_source_integrity()
        cfg.verify_sources()
        checkpoint, metadata = download_policy(source_uri, root / "inputs", download_uri=output_uri + "/inputs")
        original = cfg.download_inputs("extension", output_uri, checkpoint.parent)
        previous = verify_previous(checkpoint.parent, original)
        write_json(output / "source_verification.json",
                   dict(archive=integrity, policy=metadata, range_dcfr_inputs=cfg.pins("extension")))
        report["status"] = "RUNNING"
        publish()
        parallel("main", cfg.FRESH_PAIRS, checkpoint, checkpoint.parent, deadline,
                 consume, report, first_id=cfg.ORIGINAL_PAIRS)
        report["status"] = ("COMPLETE" if len(fresh) == cfg.FRESH_PAIRS and all(x["complete"] for x in fresh)
                            and report["workers_stopped"] else "INCOMPLETE")
    except TimeoutError as exc:
        report.update(status="INCOMPLETE_TIMEOUT", reason=str(exc))
    except BaseException as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        try:
            if previous is not None:
                new, pooled = summarize_followup(previous, fresh)
                report.update(new)
                write_json(output / "cumulative_report.json", pooled)
            (output / "summary.md").write_text(summary(report, pooled))
        except Exception:
            report["status"] = "FAILED_ANALYSIS"
            raise
        finally:
            publish()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("workspace", "source-uri", "output-uri"):
        parser.add_argument("--" + flag, required=True)
    def interrupt(*_):
        raise KeyboardInterrupt("Batch task terminated")
    signal.signal(signal.SIGTERM, interrupt)
    if run_worker(**vars(parser.parse_args()))["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
