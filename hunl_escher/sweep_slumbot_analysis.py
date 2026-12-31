"""Descriptive Slumbot pooling within each frozen agent's own cohorts."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from . import range_dcfr_followup as dcfr
from . import sweep_slumbot_config as config
from .evaluation_stats import estimate


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scores(report, path, target):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ordinals, sessions, scores = set(), set(), []
    for row in rows:
        ordinal = row.get("ordinal")
        # A new anonymous session restarts the client hand counter at one.
        session = (row.get("worker_id"), row.get("session_index", 0), row.get("session_hand_id"))
        value = row.get("raw_bb")
        if (row.get("event") != "hand_result" or type(ordinal) is not int
                or ordinal < 0 or ordinal in ordinals
                or any(type(item) is not int or item < 0 for item in session)
                or session in sessions or isinstance(value, bool)
                or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError("Invalid or duplicate completed hand in cumulative analysis")
        ordinals.add(ordinal)
        sessions.add(session)
        scores.append(float(value))
    raw = report.get("raw", {}).get("main", [])
    if (len(scores) != report.get("completed_confirmation_hands")
            or report.get("completed_pilot_hands") != 0
            or not isinstance(raw, list) or Counter(scores) != Counter(raw)
            or not math.isclose(sum(scores), report.get("total_winnings_bb", 0.), abs_tol=1e-8)):
        raise ValueError("Completed hand journal and report disagree")
    # Ordinals identify attempts, including discarded hands. They may exceed
    # the settled target, but every ordinal must be accounted for exactly once.
    unresolved = [row["ordinal"] for row in report.get("unresolved_hands", [])]
    attempted = report.get("fresh_hand_attempts", len(scores))
    if (type(attempted) is not int or len(scores) > target
            or any(type(i) is not int for i in unresolved)
            or len(scores) + len(unresolved) != attempted
            or ordinals.union(unresolved) != set(range(attempted))):
        raise ValueError("Settled and unresolved hands do not match reservations")
    if report.get("status") == "COMPLETE_WITH_DISCARDS":
        dropped = [row["ordinal"] for row in report["discarded_hands"]]
        if not dropped or len(scores) != target or sorted(dropped) != sorted(unresolved):
            raise ValueError("Discarded hands must account for every missing reservation")
    elif report.get("status") == "COMPLETE" and (unresolved or len(scores) != target):
        raise ValueError("Completed run does not match its settled hand target")
    return scores


def _descriptive(scores, complete):
    if len(scores) < 2:
        return None
    result = estimate(scores, complete=complete)
    result.update(confirmatory=False, conclusion="descriptive_absolute_benchmark",
                  full_fixed_sample=complete)
    return result


def write_n4d_dcfr_report(benchmark_directory, history, *, extension=dcfr.N4D_EXTENSION):
    """Reconcile every N4D journal for one agent. The fresh report remains the primary result."""
    directory, history = Path(benchmark_directory), Path(history)
    if extension in config.v2.EXTENSIONS:
        original = config.v2.EXTENSIONS[extension]
        pins, runs = config.v2.history_files(extension), config.v2.RUNS
        prior = config.v2.prior_samples(extension)
        # The v2 runner records its live scorer and qualification code in the
        # report. The v2 predictor and preflop code are checked at worker startup.
        frozen = config.v2.FINAL_FROZEN if extension in config.v2.FINAL_PAIR else config.v2.FROZEN
        required = {name: frozen[name] for name in dcfr.N4D_SLUMBOT_FILES}
    elif extension == dcfr.N4D_EXTENSION:
        original, pins, runs = "slumbot", dcfr.N4D_HISTORY, dcfr.RUNS
        required = dcfr.N4D_SLUMBOT_FILES
        prior = {"": original}
    else:
        raise ValueError("Unknown Range/DCFR extension")
    for name, pin in pins.items():
        if _sha(history / name) != pin["sha256"]:
            raise ValueError("Historical N4D Range/DCFR checksum mismatch: " + name)
    cohorts, pooled = [], []
    samples = [(study, history, prefix) for prefix, study in prior.items()]
    samples.append((extension, directory, ""))
    seen_seeds = set()
    for study, folder, prefix in samples:
        report = json.loads((folder / (prefix+"report.json")).read_text())
        design = config.experiment_design("range_dcfr", range_study=study)
        # The scorer expands the assignment description when opening its journal.
        for key, expected in design.items():
            if key != "assignment" and report.get(key) != expected:
                raise ValueError("N4D Range/DCFR report mismatch: " + key)
        if (report.get("workers_stopped") is not True or report.get("smoke") is not False
                or report.get("source_manifest_sha256") != dcfr.benchmark_profile(368)["manifest_sha256"]
                or any(report["implementation_sha256"].get(name) != digest
                       for name, digest in required.items())):
            raise ValueError("Unverified N4D Range/DCFR benchmark")
        if study == original:
            reference_files = report["implementation_sha256"]
        elif extension in config.v2.EXTENSIONS and report["implementation_sha256"] != reference_files:
            raise ValueError("Range/DCFR v2 scoring code differs between matches")
        target = design["total_hand_cap"]
        if seen_seeds.intersection(design["worker_seeds"]):
            raise ValueError("Range/DCFR samples reuse action seeds")
        seen_seeds.update(design["worker_seeds"])
        scores = _scores(report, folder / (prefix+"hand_results.jsonl"), target)
        complete = report["status"] in ("COMPLETE", "COMPLETE_WITH_DISCARDS") and len(scores) == target
        if study != extension and not complete:
            raise ValueError("Incomplete N4D Range/DCFR reference")
        pooled.extend(scores)
        cohorts.append(dict(name=runs[study], status=report["status"], complete=complete,
            planned_hands=target, completed_hands=len(scores), attempts=report["fresh_hand_attempts"],
            total_winnings_bb=sum(scores), estimate=_descriptive(scores, complete),
            machine=design["machine"], worker_seeds=design["worker_seeds"]))
    attempts = sum(c["attempts"] for c in cohorts)
    complete = all(c["complete"] for c in cohorts)
    result = dict(status="COMPLETE" if complete else "INCOMPLETE_EXTENSION", variant="range_dcfr",
        primary_result="Fresh N4D hands in report.json", historical_objects=pins,
        historical_hands=sum(c["completed_hands"] for c in cohorts[:-1]),
        new_hands=cohorts[-1]["completed_hands"],
        planned_hands=sum(c["planned_hands"] for c in cohorts), completed_hands=len(pooled),
        attempts=attempts, unresolved_attempts=attempts - len(pooled), cohorts=cohorts,
        total_winnings_bb=sum(pooled), estimate=_descriptive(pooled, complete),
        extension_report_sha256=_sha(directory / "report.json"),
        extension_hands_sha256=_sha(directory / "hand_results.jsonl"),
        discard_warning="Unsettled outcomes may bias returns." if attempts > len(pooled) else None,
        incomplete_sample_warning=None if complete else "Incomplete N4D extension. Only settled hands are scored.",
        confirmatory=False, opponent_version_verified=False, interval_unit="Individual settled hand",
        interpretation="Descriptive N4D result. Earlier results informed the extension. Slumbot may change between sessions.")
    return _publish(directory, result)


def write_cumulative_report(benchmark_directory, historical_report_path, historical_hands_path):
    """Never pool the sweep-only agent; preserve the independent new report."""
    directory = Path(benchmark_directory)
    paths = {"report.json": Path(historical_report_path),
             "hand_results.jsonl": Path(historical_hands_path)}
    history = [(config.REFERENCE_RUN, "")]
    if config.EXTEND_16K:
        history.append((config.FIRST_EXTENSION, "extension_"))
    if config.RESUME_16K:
        history.extend((row["run"], prefix) for prefix, row in config.INTERRUPTED.items())
    for _, prefix in history[1:]:
        for name in ("report.json", "hand_results.jsonl"):
            paths[prefix + name] = paths[name].with_name(prefix + name)
    for name, path in paths.items():
        if _sha(path) != config.HISTORICAL_FILES[name]:
            raise ValueError("Historical Combined analytical checksum mismatch: " + name)
    current = json.loads((directory / "report.json").read_text())
    if current.get("variant") != "combined" or current.get("workers_stopped") is not True:
        raise ValueError("Only a stopped combined run can extend the reference")
    used_seeds = set()
    cohorts, all_scores, partial_scores = [], [], []

    def add_cohort(name, source, scores, planned, complete):
        seeds = source.get("worker_seeds", [])
        if (len(seeds) != config.WORKERS or len(set(seeds)) != config.WORKERS
                or used_seeds.intersection(seeds)):
            raise ValueError("Missing or reused action-sampling streams")
        used_seeds.update(seeds)
        all_scores.extend(scores)
        cohorts.append(dict(name=name, completed_hands=len(scores), planned_hands=planned,
            attempts=source.get("fresh_hand_attempts", len(scores)),
            total_winnings_bb=sum(scores), complete=complete, status=source.get("status"),
            estimate=_descriptive(scores, complete), machine=source.get("machine"),
            memory_mib=source.get("memory_mib"), worker_seeds=seeds))

    for name, prefix in history:
        previous = json.loads(paths[prefix + "report.json"].read_text())
        for field in ("policy_sha256", "source_manifest_sha256", "search_config", "tested_source_sha256"):
            if not previous.get(field) or current.get(field) != previous[field]:
                raise ValueError("Combined cohort identity differs: " + field)
        if prefix in config.INTERRUPTED:
            prior = config.INTERRUPTED[prefix]
            config.validate_interrupted_report(previous, prefix)
            scores = _scores(previous, paths[prefix + "hand_results.jsonl"], prior["settled"])
            partial_scores.extend(scores)
            add_cohort(name, previous, scores, prior["cap"], False)
            continue
        scores = _scores(previous, paths[prefix + "hand_results.jsonl"], 4000)
        if previous.get("status") != "COMPLETE" or len(scores) != 4000 or previous.get("unresolved_hands"):
            raise ValueError("Each historical cohort must contain 4000 settled hands")
        add_cohort(name, previous, scores, 4000, True)
    # The interrupted runs share one extension target, not additive quotas.
    planned = len(all_scores) + config.TOTAL_HANDS
    new_scores = _scores(current, directory / "hand_results.jsonl", config.TOTAL_HANDS)
    new_complete = (len(new_scores) == config.TOTAL_HANDS and current.get("status") in
                    ("COMPLETE", "COMPLETE_WITH_DISCARDS"))
    add_cohort("fresh_combined_extension", current, new_scores, config.TOTAL_HANDS, new_complete)

    complete = new_complete and len(all_scores) == planned
    attempts = sum(row["attempts"] for row in cohorts)
    result = dict(status="COMPLETE" if complete else "INCOMPLETE_EXTENSION",
        variant="combined", primary_result=f"The fresh {config.TOTAL_HANDS}-hand report.json remains separate",
        historical_source=config.HISTORICAL_OUTPUT_URI + "/benchmark",
        historical_sources=dict(config.HISTORY_SOURCES),
        historical_sha256=dict(config.HISTORICAL_FILES),
        historical_generations=dict(config.HISTORICAL_GENERATIONS),
        extension_report_sha256=_sha(directory / "report.json"),
        extension_hands_sha256=_sha(directory / "hand_results.jsonl"),
        policy_sha256=current["policy_sha256"], search_config=current["search_config"],
        cohorts=cohorts, completed_hands=len(all_scores), planned_hands=planned,
        attempts=attempts, unresolved_attempts=attempts - len(all_scores),
        discard_warning=("Only settled hands are scored. Missing outcomes may bias returns."
                         if attempts > len(all_scores) else None),
        total_winnings_bb=sum(all_scores), estimate=_descriptive(all_scores, complete),
        incomplete_sample_warning=(None if complete else
            "Extension incomplete. Only settled hands are included."),
        interval_unit="Individual settled hands; independent deals across cohorts, not duplicate pairs",
        confirmatory=False, opponent_version_verified=False,
        interpretation="Descriptive pooled performance of the same frozen policy/search configuration; different anonymous sessions, unverified opponent version and different VM types across cohorts. Extensions were selected after observing earlier outcomes.")
    if config.RESUME_16K:
        extension = partial_scores + new_scores
        result["resumed_extension"] = dict(
            planned_hands=config.EXTENSION_CAP, completed_hands=len(extension),
            attempts=config.PRIOR_ATTEMPTS + current["fresh_hand_attempts"],
            prior_unresolved=config.PRIOR_ATTEMPTS - config.PRIOR_SETTLED,
            continuation_complete=new_complete, total_winnings_bb=sum(extension),
            estimate=_descriptive(extension, complete))
    return _publish(directory, result)


def _publish(directory, result):
    target = directory / "cumulative_report.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    return result
