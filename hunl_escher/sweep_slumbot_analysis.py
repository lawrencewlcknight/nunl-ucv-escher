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


def _scores(report, path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ordinals, sessions, scores = set(), set(), []
    for row in rows:
        ordinal = row.get("ordinal")
        session = (row.get("worker_id"), row.get("session_hand_id"))
        value = row.get("raw_bb")
        if (row.get("event") != "hand_result" or type(ordinal) is not int
                or not 0 <= ordinal < config.TOTAL_HANDS or ordinal in ordinals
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
    if len(scores) == config.TOTAL_HANDS and ordinals != set(range(config.TOTAL_HANDS)):
        raise ValueError("Full sample must contain every reserved hand exactly once")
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
    for name, path in paths.items():
        if _sha(path) != config.HISTORICAL_FILES[name]:
            raise ValueError("Historical Combined analytical checksum mismatch: " + name)
    history = json.loads(paths["report.json"].read_text())
    current = json.loads((directory / "report.json").read_text())
    if current.get("variant") != "combined":
        raise ValueError("Only the original Combined agent can extend its historical cohort")
    if current.get("workers_stopped") is not True:
        raise ValueError("Cumulative analysis requires stopped scoring workers")
    for field in ("policy_sha256", "source_manifest_sha256", "search_config", "tested_source_sha256"):
        if not history.get(field) or current.get(field) != history[field]:
            raise ValueError("Combined cohort identity differs: " + field)
    if set(current.get("worker_seeds", [])).intersection(history.get("worker_seeds", [])):
        raise ValueError("Extension must use fresh action-sampling streams")
    if len(current.get("worker_seeds", [])) != config.WORKERS:
        raise ValueError("Extension action-stream provenance is missing")
    old_scores = _scores(history, paths["hand_results.jsonl"])
    new_scores = _scores(current, directory / "hand_results.jsonl")
    if history.get("status") != "COMPLETE" or len(old_scores) != config.TOTAL_HANDS:
        raise ValueError("The historical cohort must be the completed 4000-hand reference")
    new_complete = (len(new_scores) == config.TOTAL_HANDS and current.get("status") == "COMPLETE"
                    and not current.get("unresolved_hands"))
    all_scores = old_scores + new_scores

    def cohort(name, source, scores, complete):
        return dict(name=name, completed_hands=len(scores), planned_hands=config.TOTAL_HANDS,
                    total_winnings_bb=sum(scores), complete=complete, status=source.get("status"),
                    estimate=_descriptive(scores, complete), machine=source.get("machine"),
                    memory_mib=source.get("memory_mib"), worker_seeds=source.get("worker_seeds"))

    result = dict(status="COMPLETE" if new_complete else "INCOMPLETE_EXTENSION",
        variant="combined", primary_result="The fresh 4000-hand report.json remains separate",
        historical_source=config.HISTORICAL_OUTPUT_URI + "/benchmark",
        historical_sha256=dict(config.HISTORICAL_FILES),
        historical_generations=dict(config.HISTORICAL_GENERATIONS),
        extension_report_sha256=_sha(directory / "report.json"),
        extension_hands_sha256=_sha(directory / "hand_results.jsonl"),
        policy_sha256=current["policy_sha256"], search_config=current["search_config"],
        cohorts=[cohort(config.REFERENCE_RUN, history, old_scores, True),
                 cohort("fresh_combined_extension", current, new_scores, new_complete)],
        completed_hands=len(all_scores), planned_hands=2 * config.TOTAL_HANDS,
        total_winnings_bb=sum(all_scores), estimate=_descriptive(all_scores, new_complete),
        incomplete_sample_warning=(None if new_complete else
            "Extension incomplete: cumulative result includes only settled new hands, not an 8000-hand completed sample"),
        interval_unit="Individual settled hands; independent deals across cohorts, not duplicate pairs",
        confirmatory=False, opponent_version_verified=False,
        interpretation="Descriptive pooled performance of the same frozen policy/search configuration; different anonymous sessions, unverified opponent version and changed standard-to-highcpu hardware. Extension was selected after observing the first cohort; no prespecified 8000-hand confirmatory claim.")
    target = directory / "cumulative_report.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    return result
