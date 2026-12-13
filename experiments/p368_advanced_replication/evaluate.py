"""Fixed-sample replication using only the verified December 6 policy source.

The independent observation is the average of two seat-swapped hands.  This
module deliberately has no module-level imports from ``hunl_escher``: spawned
workers activate the archived package before importing any policy or game code.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
from queue import Empty
import statistics
import sys
import time

if __package__:
    from . import protocol
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.p368_advanced_replication import protocol


_worker_game = _worker_blueprint = _worker_queue = None
_worker_duplicate = _worker_factory = None
_worker_error = None


def _initialize(reference_root, checkpoint, progress):
    """Capture initialization failures instead of endlessly respawning workers."""
    global _worker_game, _worker_blueprint, _worker_queue
    global _worker_duplicate, _worker_factory, _worker_error
    try:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = "1"
        protocol.activate_reference(reference_root)
        import torch
        from hunl_escher.advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy
        from hunl_escher.checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
        from hunl_escher.game import load_hunl_game
        from hunl_escher.search_evaluate import duplicate_group

        torch.set_num_threads(1)
        if protocol.sha256(checkpoint) != protocol.POLICY_SHA256:
            raise ValueError("Worker checkpoint fingerprint differs from the protocol")
        if asdict(AdvancedSearchConfig(**protocol.SEARCH_CONFIG)) != protocol.SEARCH_CONFIG:
            raise ValueError("Archived search configuration differs from the frozen configuration")
        payload = load_checkpoint_payload(checkpoint)
        _worker_game = load_hunl_game(payload["game"]["action_menu"])
        _worker_blueprint = LoadedHUNLPolicy(_worker_game, checkpoint)
        protocol.activate_reference(reference_root)  # Check every imported package origin.
        _worker_duplicate = duplicate_group

        def factory(game, blueprint, config, seed):
            return AdvancedSearchPolicy(game, blueprint,
                AdvancedSearchConfig(**dict(config, seed=seed)))

        _worker_factory = factory
        _worker_queue, _worker_error = progress, None
    except Exception as exc:
        _worker_error = f"{type(exc).__name__}: {exc}"


def _work(task):
    if _worker_error:
        raise RuntimeError(_worker_error)
    group_id, deadline = task
    return _worker_duplicate(_worker_game, _worker_blueprint, _worker_factory,
        protocol.SEARCH_CONFIG, seed=protocol.SEED, phase="confirmatory",
        group_id=group_id, deadline=deadline,
        progress=lambda row: _worker_queue.put(row))


class SpawnRunner:
    """At most WORKERS outstanding pairs; never retry a failed pair."""
    def __init__(self, reference_root, checkpoint):
        context = mp.get_context("spawn")
        self.progress = context.Queue()
        self.pool = context.Pool(protocol.WORKERS, initializer=_initialize,
            initargs=(str(reference_root), str(checkpoint), self.progress))
        self.worker_pids = {worker.pid for worker in self.pool._pool}
        self.closed = False

    def collect(self, group_ids, deadline, callback):
        ids = list(group_ids)
        next_index, pending, latest, submitted = 0, {}, {}, []
        error = None
        try:
            while (next_index < len(ids) or pending) and time.monotonic() < deadline:
                if {worker.pid for worker in self.pool._pool} != self.worker_pids:
                    raise RuntimeError("A worker exited unexpectedly; automatic replacement is not accepted")
                while next_index < len(ids) and len(pending) < protocol.WORKERS:
                    group_id = ids[next_index]
                    pending[group_id] = self.pool.apply_async(_work, ((group_id, deadline),))
                    submitted.append(group_id)
                    next_index += 1
                while True:
                    try:
                        partial = self.progress.get_nowait()
                    except Empty:
                        break
                    if partial.get("group_id") in pending:
                        latest[partial["group_id"]] = partial
                        callback("leg_progress", partial)
                ready = [group_id for group_id, job in pending.items() if job.ready()]
                halt = False
                for group_id in ready:
                    row = pending[group_id].get()
                    if row.get("group_id") != group_id:
                        raise ValueError("Worker returned a different group ID")
                    if not row.get("complete"):
                        latest[group_id] = row
                        halt = True
                        break
                    callback("group_complete", row)
                    del pending[group_id]
                    latest.pop(group_id, None)
                if halt:
                    break
                if not ready:
                    time.sleep(min(.02, max(0., deadline - time.monotonic())))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return dict(error=error, submitted_group_ids=submitted,
            partial=[latest.get(group_id, dict(group_id=group_id, phase="confirmatory",
                complete=False, progress_unavailable=True)) for group_id in sorted(pending)])

    def close(self):
        if self.closed:
            return
        self.pool.terminate()
        self.pool.join()
        self.progress.close()
        self.progress.cancel_join_thread()
        self.closed = True


def _binding():
    return dict(experiment=protocol.EXPERIMENT, revision=protocol.REVISION,
        protocol_fingerprint=protocol.fingerprint(), policy_sha256=protocol.POLICY_SHA256,
        source_manifest_sha256=protocol.MANIFEST_SHA256,
        reference_sha256=protocol.REFERENCE_SHA256, seed=protocol.SEED,
        search_config=dict(protocol.SEARCH_CONFIG), alpha=protocol.ALPHA,
        total_groups=protocol.TOTAL_GROUPS, shard_count=protocol.SHARD_COUNT,
        groups_per_shard=protocol.GROUPS_PER_SHARD, workers=protocol.WORKERS,
        threads_per_worker=1)


def _runtime_versions():
    return dict(python=platform.python_version(), torch=version("torch"),
        numpy=version("numpy"), scipy=version("scipy"), open_spiel=version("open_spiel"))


def _prepare_output(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reserved = ("design.json", "report.json", "pairs.jsonl", "progress.json",
                "progress.jsonl", "partial.json")
    if any((output / name).exists() for name in reserved):
        raise FileExistsError("Evaluation output already contains results; resumption and pooling are prohibited")
    return output


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_row(row, expected_ids):
    group_id = row.get("group_id")
    if type(group_id) is not int or group_id not in expected_ids:
        raise ValueError("Pair has an unexpected global group ID")
    if row.get("phase") != "confirmatory" or row.get("complete") is not True:
        raise ValueError("Only complete confirmatory pairs enter the primary analysis")
    if row.get("search_seats") != [0, 1]:
        raise ValueError("Pair does not contain the prescribed seat swap")
    legs = row.get("legs_bb")
    if not isinstance(legs, list) or len(legs) != 2 or any(
            not _number(value) or abs(value) > 200 for value in legs):
        raise ValueError("Pair must contain two finite 200BB-bounded settlements")
    if not _number(row.get("mean_bb")) or row["mean_bb"] != sum(legs) / 2:
        raise ValueError("Pair mean does not match its two settlements")
    diagnostics = row.get("diagnostics")
    if not isinstance(diagnostics, dict) or any(not _number(value) for value in diagnostics.values()):
        raise ValueError("Pair diagnostics must contain finite numeric values")
    for key in ("search_decisions", "baseline_decisions"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError("Pair decision counts must be nonnegative integers")
    if diagnostics.get("searched_decisions", 0) < 0:
        raise ValueError("Searched decision count cannot be negative")
    return group_id


def _estimate(values, *, confirmatory):
    """Student interval over independent pair means, matching archived stats."""
    if len(values) < 2:
        return None
    from scipy.stats import t
    mean = statistics.mean(values)
    standard_error = math.sqrt(statistics.variance(values) / len(values))
    half = float(t.ppf(1 - protocol.ALPHA / 2, len(values) - 1)) * standard_error
    low, high = 100 * (mean - half), 100 * (mean + half)
    usable = bool(confirmatory and standard_error > 0)
    conclusion = ("improved" if low > 0 else "regressed" if high < 0 else "inconclusive")
    return dict(bb_per_100=100 * mean, interval=[low, high],
        confidence=1 - protocol.ALPHA, observations=[len(values)],
        standard_error_bb100=100 * standard_error, confirmatory=usable,
        conclusion=conclusion if usable else "descriptive_incomplete_or_degenerate")


def _summarize(rows, expected_ids, *, error=None, workers_stopped=True, final_analysis=False):
    ids = set(expected_ids)
    seen, diagnostics = set(), {}
    for row in rows:
        group_id = _validate_row(row, ids)
        if group_id in seen:
            raise ValueError("Duplicate global group ID")
        seen.add(group_id)
        for key, value in row["diagnostics"].items():
            diagnostics[key] = diagnostics.get(key, 0) + value
    all_complete = seen == ids and error is None and workers_stopped
    searched = diagnostics.get("searched_decisions", 0)
    meaningful = searched > 0
    confirmatory = all_complete and meaningful and final_analysis
    status = ("EVALUATION_ERROR" if error else "INCOMPLETE" if not all_complete
              else "SEARCH_NEVER_APPLIED" if not meaningful else "COMPLETE")
    estimate = _estimate([row["mean_bb"] for row in rows], confirmatory=confirmatory)
    if estimate and all_complete and not meaningful:
        estimate.update(confirmatory=False, conclusion="advanced_search_never_applied")
    elif estimate and all_complete and not final_analysis:
        estimate.update(confirmatory=False, conclusion="descriptive_shard_only")
    return dict(status=status, planned_groups=len(ids), planned_hands=2 * len(ids),
        completed_groups=len(rows), completed_hands=2 * len(rows),
        missing_groups=len(ids - seen), missing_group_ids=sorted(ids - seen),
        complete_fixed_sample=all_complete, search_applied=meaningful,
        inference_label="CONFIRMATORY" if estimate and estimate["confirmatory"] else "DESCRIPTIVE",
        result=estimate, total_winnings_bb=sum(sum(row["legs_bb"]) for row in rows),
        diagnostics=diagnostics, error=error, workers_stopped=workers_stopped,
        primary="advanced_vs_frozen_P368", observation="independent_seat_swapped_pair_mean",
        no_pooling=True, automatic_retries=0, pilot_groups=0,
        inference_caveat="One predeclared primary endpoint; a two-sided 95% Student interval over independent pair means. Shard summaries are descriptive; only aggregation of the complete prespecified fresh sample can confirm an effect. Historical variance provides estimated power, not guaranteed power.")


def _append(handle, value):
    handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()


def run_shard(reference_root, checkpoint, output, shard_index, max_seconds,
              *, runner_factory=None, clock=time.monotonic):
    if type(shard_index) is not int or not 0 <= shard_index < protocol.SHARD_COUNT:
        raise ValueError("Invalid shard index")
    if not _number(max_seconds) or not 0 < max_seconds <= protocol.EVALUATION_MAX_SECONDS:
        raise ValueError("max_seconds must be finite, positive, and within the frozen evaluation budget")
    reference_root, checkpoint = Path(reference_root).resolve(), Path(checkpoint).resolve()
    protocol.verify_reference(reference_root)
    if protocol.sha256(checkpoint) != protocol.POLICY_SHA256:
        raise ValueError("Checkpoint fingerprint differs from the frozen P368 protocol")
    runtime_versions = _runtime_versions()
    if runtime_versions != protocol.RUNTIME_VERSIONS:
        raise ValueError("Runtime versions differ from the frozen replication protocol")
    output = _prepare_output(output)
    ids = list(protocol.group_ids(shard_index))
    expected_ids = set(ids)
    binding = _binding()
    design = dict(binding=binding, specification=protocol.specification(),
        shard_index=shard_index, group_ids=ids, max_seconds=float(max_seconds),
        runtime_versions=runtime_versions,
        reference_root=str(reference_root), checkpoint=str(checkpoint),
        stopping_rule="Complete every prespecified global pair ID; operational deadline or error makes the shard incomplete. No retries, adaptive sample size, or outcome stopping.")
    protocol.write_json(output / "design.json", design)
    started, rows, runner = clock(), {}, None
    collection = dict(error=None, partial=[], submitted_group_ids=[])
    workers_stopped = False
    with (output / "pairs.jsonl").open("x") as journal, (output / "progress.jsonl").open("x") as progress:
        def snapshot(event, row=None):
            value = dict(binding=binding, shard_index=shard_index, event=event,
                completed_groups=len(rows), completed_hands=2 * len(rows),
                planned_groups=len(ids), elapsed_seconds=clock() - started)
            if row is not None:
                value["group_id"] = row["group_id"]
                value["row"] = row
            _append(progress, value)
            protocol.write_json(output / "progress.json", value)

        def callback(event, row):
            if event == "group_complete":
                group_id = _validate_row(row, expected_ids)
                if group_id in rows:
                    raise ValueError("Duplicate completed group ID")
                _append(journal, row)
                rows[group_id] = row
            elif event != "leg_progress" or row.get("group_id") not in expected_ids:
                raise ValueError("Unexpected progress event")
            snapshot(event, row)

        snapshot("started")
        try:
            runner = (runner_factory or SpawnRunner)(reference_root, checkpoint)
            collection = runner.collect(ids, started + max_seconds, callback)
        except Exception as exc:
            collection["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if runner is not None:
                    runner.close()
                workers_stopped = True
            except Exception as exc:
                collection["error"] = f"Worker shutdown failed: {type(exc).__name__}: {exc}"
            snapshot("workers_stopped" if workers_stopped else "worker_shutdown_failed")
    protocol.write_json(output / "partial.json", dict(binding=binding,
        shard_index=shard_index, partial_groups=collection.get("partial", []),
        submitted_group_ids=collection.get("submitted_group_ids", []),
        missing_group_ids=sorted(expected_ids - rows.keys())))
    ordered = [rows[group_id] for group_id in sorted(rows)]
    report = _summarize(ordered, ids, error=collection.get("error"), workers_stopped=workers_stopped)
    report.update(binding=binding, shard_index=shard_index,
        runtime_versions=runtime_versions,
        elapsed_seconds=clock() - started, max_seconds=float(max_seconds),
        pairs_sha256=protocol.sha256(output / "pairs.jsonl"),
        design_sha256=protocol.sha256(output / "design.json"))
    protocol.write_json(output / "report.json", report)
    return report


def _read_json(path):
    return json.loads(Path(path).read_text())


def _read_pairs(path):
    data = Path(path).read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError("Pair journal has an incomplete final line")
    return [json.loads(line) for line in data.splitlines()]


def _equal(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if _number(left) and _number(right):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)
    return left == right


def aggregate(shard_roots, output):
    runtime_versions = _runtime_versions()
    if runtime_versions != protocol.RUNTIME_VERSIONS:
        raise ValueError("Aggregation runtime versions differ from the frozen replication protocol")
    roots = [Path(root) for root in shard_roots]
    if len(roots) != protocol.SHARD_COUNT or len({root.resolve() for root in roots}) != len(roots):
        raise ValueError("Exactly four distinct shard roots are required")
    binding, rows, seen_shards, provenance, errors = _binding(), [], set(), [], []
    for root in roots:
        design, report = _read_json(root / "design.json"), _read_json(root / "report.json")
        if design.get("binding") != binding or report.get("binding") != binding:
            raise ValueError("Shard protocol/source/checkpoint identity does not match the frozen protocol")
        if design.get("specification") != protocol.specification():
            raise ValueError("Shard specification differs from the frozen protocol")
        if (design.get("runtime_versions") != protocol.RUNTIME_VERSIONS
                or report.get("runtime_versions") != protocol.RUNTIME_VERSIONS):
            raise ValueError("Shard runtime differs from the frozen protocol")
        index = design.get("shard_index")
        if type(index) is not int or not 0 <= index < protocol.SHARD_COUNT or index in seen_shards:
            raise ValueError("Missing, invalid, or duplicate shard index")
        if report.get("shard_index") != index:
            raise ValueError("Shard design and report indices disagree")
        seen_shards.add(index)
        ids = list(protocol.group_ids(index))
        if design.get("group_ids") != ids:
            raise ValueError("Shard global ID assignment differs from the frozen protocol")
        if report.get("pairs_sha256") != protocol.sha256(root / "pairs.jsonl"):
            raise ValueError("Shard pair journal fingerprint does not match its report")
        if report.get("design_sha256") != protocol.sha256(root / "design.json"):
            raise ValueError("Shard design fingerprint does not match its report")
        pairs = _read_pairs(root / "pairs.jsonl")
        expected = _summarize(sorted(pairs, key=lambda row: row["group_id"]), ids,
            error=report.get("error"), workers_stopped=report.get("workers_stopped") is True)
        if any(not _equal(report.get(key), value) for key, value in expected.items()):
            raise ValueError("Shard report does not agree with its raw pair records")
        if report["error"]:
            errors.append(f"shard {index}: {report['error']}")
        rows.extend(pairs)
        provenance.append(dict(shard_index=index, completed_groups=len(pairs),
            status=report["status"], pairs_sha256=report["pairs_sha256"],
            report_sha256=protocol.sha256(root / "report.json")))
    ordered = sorted(rows, key=lambda row: row["group_id"])
    report = _summarize(ordered, range(protocol.TOTAL_GROUPS),
        error="; ".join(errors) or None,
        workers_stopped=all(_read_json(root / "report.json").get("workers_stopped") is True for root in roots),
        final_analysis=True)
    output = _prepare_output(output)
    design = dict(binding=binding, specification=protocol.specification(),
        aggregation="All prespecified independent pairs from all four shards; no historical or pilot observations",
        shards=sorted(provenance, key=lambda item: item["shard_index"]))
    protocol.write_json(output / "design.json", design)
    with (output / "pairs.jsonl").open("x") as handle:
        for row in ordered:
            _append(handle, row)
    report.update(binding=binding, shards=design["shards"],
        runtime_versions=runtime_versions,
        pairs_sha256=protocol.sha256(output / "pairs.jsonl"),
        design_sha256=protocol.sha256(output / "design.json"))
    protocol.write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--reference-root", required=True)
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--shard-index", type=int, required=True)
    run.add_argument("--max-seconds", type=float, required=True)
    combine = subparsers.add_parser("aggregate")
    combine.add_argument("--reference-root")
    source = combine.add_mutually_exclusive_group(required=True)
    source.add_argument("--shard-roots", nargs="+")
    source.add_argument("--input-root")
    combine.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        report = run_shard(args.reference_root, args.checkpoint, args.output,
            args.shard_index, args.max_seconds)
    else:
        if args.reference_root:
            protocol.verify_reference(args.reference_root)
        roots = args.shard_roots or [Path(args.input_root) / "shards" / str(index)
                                    for index in range(protocol.SHARD_COUNT)]
        report = aggregate(roots, args.output)
    print(json.dumps({key: report[key] for key in
        ("status", "completed_groups", "planned_groups", "inference_label", "result")}, allow_nan=False))
    return 0 if report["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
