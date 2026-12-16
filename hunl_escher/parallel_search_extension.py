"""Pinned, nonoverlapping extension of the completed parallel-search study.

Only protocol constants and the checksum helper require the standard library.
Statistics are imported lazily so the cloud launcher remains usable offline.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PRIOR_RUN = "hunl-p368-parallel-advanced-search-20261216"
PRIOR_URI = "gs://praxis-citron-391817-fhp-escher-results/hunl/" + PRIOR_RUN
PRIOR_GROUPS = 864
NEW_GROUPS = 1136
TOTAL_GROUPS = 2000
SEED = 20261216
EXPERIMENT = "hunl_p368_parallel_advanced_search_extension_v1"
POLICY_SHA256 = "7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98"
PRIOR_FILES = {
    "design.json": dict(bytes=4075, sha256="33bf54ef842560fc35731b645060f7eb785c7106b6a432adba1a293e2a70e125",
                        generation="1797410206132161"),
    "report.json": dict(bytes=39226, sha256="ce8a0421e7834adb900517557274cb61f1982a4d697e4ab724b67c2589a8cbac",
                        generation="1797410206217234"),
    "main.jsonl": dict(bytes=1524454, sha256="90c4114a765f972c0ccf7759440166675e8abaf41c963383513d56a2dc011a6f",
                       generation="1797410207005700"),
}
INFERENCE_CAVEAT = (
    "The extension was chosen after viewing the original 864-pair result. The pooled "
    "2,000-pair analysis is exploratory, not a prospectively fixed confirmatory trial. "
    "Its nominal Student interval has no adjustment for this post-hoc extension. "
    "The fresh 1,136 pairs are reported separately and were fixed before their play. "
    "Only complete seat-swapped duplicate pairs enter either estimate. An incomplete, "
    "time-censored sample can favour shorter hands and is descriptive. Positive bb/100 "
    "means parallel search beats corrected advanced search."
)


def _metadata(path):
    data = Path(path).read_bytes()
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def verify_prior_files(root):
    """Verify the immutable original analysis without importing numerical packages."""
    root = Path(root)
    verified = {}
    for name, expected in PRIOR_FILES.items():
        actual = _metadata(root / name)
        if actual != {key: expected[key] for key in ("bytes", "sha256")}:
            raise ValueError(f"Original analysis checksum/size mismatch: {name}")
        verified[name] = dict(expected)
    return verified


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _loads(value):
    return json.loads(value, parse_constant=_reject_constant, object_pairs_hook=_unique_object)


def _read(root, name):
    return _loads((Path(root) / name).read_text())


def _close(actual, expected, path):
    """Recompute report values, tolerating only floating-point summation noise."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"Analysis mismatch: {path}")
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"Missing analysis field: {path}.{key}")
            _close(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Analysis mismatch: {path}")
        for index, value in enumerate(expected):
            _close(actual[index], value, f"{path}[{index}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if (not isinstance(actual, (int, float)) or isinstance(actual, bool)
                or not math.isfinite(actual)
                or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9)):
            raise ValueError(f"Analysis mismatch: {path}")
    elif actual != expected:
        raise ValueError(f"Analysis mismatch: {path}")


def _rows(root, *, start, count, require_complete):
    rows, ids = [], set()
    journal = (Path(root) / "main.jsonl").read_text()
    if journal and not journal.endswith("\n"):
        raise ValueError("Pair journal lacks its final newline; possible truncated record")
    for line in journal.splitlines():
        if not line.strip():
            continue
        row = _loads(line)
        group_id = row.get("group_id")
        if type(group_id) is not int or not start <= group_id < start + count:
            raise ValueError("Pair ID outside the declared nonoverlapping stream")
        if group_id in ids:
            raise ValueError("Duplicate pair ID")
        ids.add(group_id)
        if row.get("phase") != "main" or type(row.get("complete")) is not bool:
            raise ValueError("Invalid main-study pair record")
        complete = row["complete"]
        legs = row.get("legs_bb", [])
        if (not isinstance(legs, list) or len(legs) > 2
                or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 200
                       for value in legs)):
            raise ValueError("Invalid duplicate-pair payoffs")
        order = [0, 1] if group_id % 2 == 0 else [1, 0]
        # A worker stopped before publishing any progress has no seat metadata.
        if not row.get("progress_unavailable"):
            if row.get("execution_order") != order or row.get("parallel_seats") != order[:len(legs)]:
                raise ValueError("Invalid seat-swapped pair or execution order")
        elif complete or legs:
            raise ValueError("Unavailable progress cannot contain completed play")
        if complete:
            if len(legs) != 2 or "mean_bb" not in row or row.get("error"):
                raise ValueError("A complete pair must contain two valid seat-swapped hands")
            _close(row["mean_bb"], sum(legs) / 2, "pair.mean_bb")
        elif require_complete:
            raise ValueError("Original analysis contains an incomplete pair")
        if not row.get("progress_unavailable"):
            for arm in ("parallel", "advanced"):
                times = row.get("decision_seconds", {}).get(arm)
                streets = row.get("decision_streets", {}).get(arm)
                cpu = row.get("decision_cpu_seconds", {}).get(arm)
                if (not isinstance(times, list) or not isinstance(streets, list)
                        or not isinstance(cpu, list) or len(times) != len(streets) or len(times) != len(cpu)
                        or any(type(s) is not int or s not in range(4) for s in streets)
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for v in times + cpu)):
                    raise ValueError("Invalid decision timing/CPU/street records")
        rows.append(row)
    if require_complete and ids != set(range(start, start + count)):
        raise ValueError("Original analysis does not contain the complete pinned sample")
    return sorted(rows, key=lambda row: row["group_id"])


def _validate_design(design, *, count, start):
    identity = design.get("identity", {})
    if identity != dict(checkpoint_sha256=POLICY_SHA256, frozen=True):
        raise ValueError("Wrong frozen P368 policy identity")
    if design.get("seed") != SEED or design.get("alpha") != .05:
        raise ValueError("Wrong deal stream seed or confidence level")
    fixed = dict(workers=3, native_threads_per_worker=16, torch_threads_per_worker=1,
                 blas_threads_per_worker=1, decision_limit_seconds=60., hard_guard_seconds=75.,
                 shared_deadline_finalization_revision=2)
    if any(design.get(key) != value for key, value in fixed.items()):
        raise ValueError("Changed compute allocation or decision protocol")
    plan = design.get("plan", {})
    if (plan.get("planned_groups") != count or plan.get("planned_hands") != 2 * count
            or plan.get("group_start", 0) != start or plan.get("all_hands_main") is not True
            or plan.get("sample_adaptation") is not False):
        raise ValueError("Wrong fixed, main-only pair interval")
    metadata = design.get("source_metadata", {})
    if (metadata.get("status") != "VERIFIED" or metadata.get("policy") != "P368"
            or metadata.get("policy_sha256") != POLICY_SHA256
            or metadata.get("final_recovery_verified") is not True):
        raise ValueError("Unverified P368 source provenance")


def _validate_report(report, design, rows, *, count, require_complete):
    from .parallel_search_evaluate import summarize
    if report.get("workers_stopped") is not True:
        raise ValueError("Evaluation workers are not confirmed stopped")
    if report.get("status") not in ("COMPLETE", "INCOMPLETE_TIME_LIMIT", "EVALUATION_ERROR"):
        raise ValueError("Unknown evaluation completion status")
    if require_complete and report["status"] != "COMPLETE":
        raise ValueError("Original evaluation did not complete")
    for key in ("identity", "configurations", "source_metadata", "plan"):
        if report.get(key) != design.get(key):
            raise ValueError(f"Report/design mismatch: {key}")
    complete_rows = [row for row in rows if row["complete"]]
    partial_rows = [row for row in rows if not row["complete"]]
    complete = report["status"] == "COMPLETE"
    if complete and (len(complete_rows) != count or partial_rows):
        raise ValueError("COMPLETE report does not contain every planned pair")
    if report.get("missing_groups") != count - len(complete_rows):
        raise ValueError("Incorrect missing pair count")
    if report.get("partial_groups", []) != partial_rows:
        raise ValueError("Partial report/journal records differ")
    summary = summarize(complete_rows, complete=complete, alpha=design["alpha"])
    # Labels may evolve between protocols; numerical results and telemetry must not.
    fields = ("completed_groups", "completed_hands", "result", "search_diagnostics",
              "decision_cpu_seconds", "peak_worker_rss_bytes", "decision_timing",
              "decision_timing_by_street", "comparison_meaningful", "alpha")
    for name in fields:
        _close(report.get(name), summary[name], f"report.{name}")
        if "main" in report:
            _close(report["main"].get(name), summary[name], f"report.main.{name}")
    return summary


def validate_prior(root):
    """Verify hashes, provenance, all 864 pairs and independently recomputed results."""
    files = verify_prior_files(root)
    design, report = _read(root, "design.json"), _read(root, "report.json")
    _validate_design(design, count=PRIOR_GROUPS, start=0)
    rows = _rows(root, start=0, count=PRIOR_GROUPS, require_complete=True)
    summary = _validate_report(report, design, rows, count=PRIOR_GROUPS, require_complete=True)
    return dict(status="VERIFIED", run_name=PRIOR_RUN, files=files, design=design,
                report=report, rows=rows, summary=summary)


def aggregate(prior_root, new_root, output):
    """Write a new pooled analysis, retaining fresh-extension evidence separately."""
    from .parallel_search_evaluate import summarize
    output = Path(output)
    if output.resolve().is_relative_to(Path(prior_root).resolve()):
        raise ValueError("Pooled output must not equal or descend from the protected prior analysis")
    if any((output / name).exists() for name in ("pooled.json", "pooled.jsonl")):
        raise FileExistsError("Pooled analysis already exists; never overwrite historical analysis")
    prior = validate_prior(prior_root)
    design, report = _read(new_root, "design.json"), _read(new_root, "report.json")
    _validate_design(design, count=NEW_GROUPS, start=PRIOR_GROUPS)
    for key in ("identity", "configurations", "primary", "control", "observation", "native_actions"):
        if design.get(key) != prior["design"].get(key):
            raise ValueError(f"Extension changes the original comparison: {key}")
    for key in ("policy_sha256", "source_manifest_sha256", "source_uri", "outer_iteration",
                "training_seed", "group_sampling", "policy_sampling_seed"):
        if design["source_metadata"].get(key) != prior["design"]["source_metadata"].get(key):
            raise ValueError(f"Extension changes policy provenance: {key}")
    rows = _rows(new_root, start=PRIOR_GROUPS, count=NEW_GROUPS, require_complete=False)
    fresh = _validate_report(report, design, rows, count=NEW_GROUPS, require_complete=False)
    complete_rows = [row for row in rows if row["complete"]]
    complete = report["status"] == "COMPLETE"
    pooled = summarize(prior["rows"] + complete_rows, complete=complete, alpha=.05)
    pooled.update(experiment=EXPERIMENT, status="COMPLETE" if complete else report["status"],
        planned_groups=TOTAL_GROUPS, planned_hands=2 * TOTAL_GROUPS,
        missing_groups=NEW_GROUPS - len(complete_rows),
        partial_groups=[row for row in rows if not row["complete"]],
        workers_stopped=True, post_hoc_extension=True, confirmatory=False, exploratory=True,
        all_hands_main=True, seed=SEED, identity=design["identity"],
        configurations=design["configurations"], prior_run=PRIOR_RUN,
        prior_files=prior["files"],
        extension_files={name: _metadata(Path(new_root) / name) for name in PRIOR_FILES},
        inference_caveat=INFERENCE_CAVEAT,
        inference_label="EXPLORATORY_POST_HOC_EXTENSION" if complete else "DESCRIPTIVE_INCOMPLETE_EXTENSION",
        interval_interpretation="Nominal 95% Student interval; no sequential or selection adjustment",
        components=dict(original=prior["summary"], fresh_extension=fresh))
    pooled["components"]["original"]["group_start"] = 0
    fresh.update(group_start=PRIOR_GROUPS, planned_groups=NEW_GROUPS, planned_hands=2 * NEW_GROUPS,
                 status=report["status"], confirmatory=False, exploratory=True,
                 sample_target_fixed_before_extension_play=True)
    if pooled.get("result"):
        pooled["result"].update(confirmatory=False, exploratory=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pooled.jsonl").open("x") as handle:
        for component, component_rows in (("original", prior["rows"]), ("fresh_extension", rows)):
            for row in component_rows:
                handle.write(json.dumps(dict(row, sample_component=component), allow_nan=False) + "\n")
    with (output / "pooled.json").open("x") as handle:
        json.dump(pooled, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return pooled
