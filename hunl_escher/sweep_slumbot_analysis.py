"""Audited descriptive pooling of the original Combined cohort and its extension."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from . import sweep_slumbot_config as config
from .evaluation_stats import estimate


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scores(report, path, target):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ordinals, sessions, scores = set(), set(), []
    for row in rows:
        ordinal = row.get("ordinal")
        session = (row.get("worker_id"), row.get("session_hand_id"))
        value = row.get("raw_bb")
        if (row.get("event") != "hand_result" or type(ordinal) is not int
                or not 0 <= ordinal < target or ordinal in ordinals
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
    if len(scores) == target and ordinals != set(range(target)):
        raise ValueError("Full sample must contain every reserved hand exactly once")
    if config.RESUME_16K:
        attempted = report.get("fresh_hand_attempts")
        unresolved = [row["ordinal"] for row in report.get("unresolved_hands", [])]
        if (type(attempted) is not int or not 0 <= attempted <= target
                or len(scores) + len(unresolved) != attempted
                or ordinals.union(unresolved) != set(range(attempted))):
            raise ValueError("Settled and unresolved hands do not match reservations")
    return scores


def _descriptive(scores, complete):
    if len(scores) < 2:
        return None
    result = estimate(scores, complete=complete)
    result.update(confirmatory=False, conclusion="descriptive_absolute_benchmark",
                  full_fixed_sample=complete)
    return result


def write_cumulative_report(benchmark_directory, historical_report_path, historical_hands_path):
    """Never pool the sweep-only agent; preserve the independent new report."""
    directory = Path(benchmark_directory)
    paths = {"report.json": Path(historical_report_path),
             "hand_results.jsonl": Path(historical_hands_path)}
    history = [(config.REFERENCE_RUN, "")]
    if config.EXTEND_16K:
        history.append((config.FIRST_EXTENSION, "extension_"))
    if config.RESUME_16K:
        history.append((config.INTERRUPTED_RUN, "partial_"))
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
    cohorts, all_scores = [], []

    def add_cohort(name, source, scores, planned, complete):
        seeds = source.get("worker_seeds", [])
        if (len(seeds) != config.WORKERS or len(set(seeds)) != config.WORKERS
                or used_seeds.intersection(seeds)):
            raise ValueError("Missing or reused action-sampling streams")
        used_seeds.update(seeds)
        all_scores.extend(scores)
        cohorts.append(dict(name=name, completed_hands=len(scores), planned_hands=planned,
            total_winnings_bb=sum(scores), complete=complete, status=source.get("status"),
            estimate=_descriptive(scores, complete), machine=source.get("machine"),
            memory_mib=source.get("memory_mib"), worker_seeds=seeds))

    for name, prefix in history:
        previous = json.loads(paths[prefix + "report.json"].read_text())
        for field in ("policy_sha256", "source_manifest_sha256", "search_config", "tested_source_sha256"):
            if not previous.get(field) or current.get(field) != previous[field]:
                raise ValueError("Combined cohort identity differs: " + field)
        if prefix == "partial_":
            config.validate_interrupted_report(previous)
            partial_scores = _scores(previous, paths[prefix + "hand_results.jsonl"], config.INTERRUPTED_ATTEMPTS)
            add_cohort(name, previous, partial_scores, config.INTERRUPTED_ATTEMPTS, False)
            continue
        scores = _scores(previous, paths[prefix + "hand_results.jsonl"], 4000)
        if previous.get("status") != "COMPLETE" or len(scores) != 4000 or previous.get("unresolved_hands"):
            raise ValueError("Each historical cohort must contain 4000 settled hands")
        add_cohort(name, previous, scores, 4000, True)
    planned = sum(row["planned_hands"] for row in cohorts) + config.TOTAL_HANDS
    new_scores = _scores(current, directory / "hand_results.jsonl", config.TOTAL_HANDS)
    new_complete = (len(new_scores) == config.TOTAL_HANDS and current.get("status") == "COMPLETE"
                    and not current.get("unresolved_hands"))
    add_cohort("fresh_combined_extension", current, new_scores, config.TOTAL_HANDS, new_complete)

    complete = all(row["complete"] for row in cohorts)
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
            attempts=config.INTERRUPTED_ATTEMPTS + current["fresh_hand_attempts"],
            prior_unresolved=config.INTERRUPTED_ATTEMPTS - config.INTERRUPTED_SETTLED,
            continuation_complete=new_complete, total_winnings_bb=sum(extension),
            estimate=_descriptive(extension, False))
    target = directory / "cumulative_report.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    return result
