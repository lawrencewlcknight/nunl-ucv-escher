"""Frozen combined/sweep-only Slumbot replication contracts; stdlib imports only.

The agent difference is the native backend. Search parameters, including the
sweep-dependent deployment mixture, are identical. Fresh action streams do not
change the frozen search seed or reuse the original benchmark's random stream.
"""
from __future__ import annotations

import os

from . import combined_slumbot_config as reference
from . import range_dcfr_followup as dcfr
from . import range_v2_slumbot as v2
from .card_parallel_slumbot_config import verify_source_integrity

EXPERIMENT = "hunl_p368_sweep_slumbot_replication_4000_v1"
VARIANTS = ("combined", "river_sweep")
REFERENCE_RUN = "hunl-p368-combined-slumbot-20261218-r2"
RUN_NAMES = {
    "combined": "hunl-p368-combined-slumbot-extension-20261221",
    "river_sweep": "hunl-p368-river-sweep-slumbot-20261221",
}
HISTORICAL_OUTPUT_URI = "gs://praxis-citron-391817-fhp-escher-results/hunl/" + REFERENCE_RUN
HISTORICAL_FILES = {
    "report.json": "81d43ae377bf3563a03385ee7b919b3493378eae62316c06e258008ccadf7cee",
    "hand_results.jsonl": "2e86e3a59ff6ad05bc876faaf2396ded984f2d0e0231ef90a9f553826e5eb9ef",
}
HISTORICAL_GENERATIONS = {"report.json": 1797637054535708,
                          "hand_results.jsonl": 1797637056265232}
HISTORICAL_SIZES = {"report.json": 330329, "hand_results.jsonl": 17866429}
WORKERS = 4
SOLVER_THREADS = 12
MACHINE_TYPE = "c4-highcpu-48"
MACHINE_VCPUS = 48
CPU_MILLI = 48000
MEMORY_MIB = 90000
CPU_AFFINITY_MODE = "disjoint_12_vcpu_per_worker"
TOTAL_HANDS = 4000
ACTION_SEEDS = {"combined": 36821101, "river_sweep": 36821201}

DECISION_SOFT_LIMIT_SECONDS = reference.DECISION_SOFT_LIMIT_SECONDS
DECISION_LIMIT_SECONDS = reference.DECISION_LIMIT_SECONDS
STARTUP_SECONDS = reference.STARTUP_SECONDS
REQUEST_TIMEOUT_SECONDS = reference.REQUEST_TIMEOUT_SECONDS
SETUP_MAX_SECONDS = reference.SETUP_MAX_SECONDS
PREFLIGHT_MAX_SECONDS = reference.PREFLIGHT_MAX_SECONDS
BENCHMARK_SECONDS = reference.BENCHMARK_SECONDS
TASK_MAX_SECONDS = reference.TASK_MAX_SECONDS
PUBLICATION_RESERVE_SECONDS = reference.PUBLICATION_RESERVE_SECONDS
# The launcher and all spawned scoring processes use the same immutable profile.
EXTENSION_PROFILE = os.environ.get("HUNL_COMBINED_EXTENSION", "")
if EXTENSION_PROFILE not in ("", "16k", "resume-496", "c4-return"):
    raise ValueError("Unknown HUNL_COMBINED_EXTENSION profile")
C4_RETURN = EXTENSION_PROFILE == "c4-return"
RESUME_16K = EXTENSION_PROFILE == "resume-496"
EXTEND_16K = EXTENSION_PROFILE == "16k" or RESUME_16K
FIRST_EXTENSION = RUN_NAMES["combined"]
FIRST_EXTENSION_URI = HISTORICAL_OUTPUT_URI.rsplit("/", 1)[0] + "/" + FIRST_EXTENSION
INTERRUPTED_RUN = "hunl-p368-combined-slumbot-extension-8k-20261222"
INTERRUPTED_URI = HISTORICAL_OUTPUT_URI.rsplit("/", 1)[0] + "/" + INTERRUPTED_RUN
EXTENSION_CAP = 8000
# Historical caps and attempts are audit fields. Only settled results
# contribute to the new target, including when continuing a failed job.
INTERRUPTED = {
    "partial_": dict(run=INTERRUPTED_RUN, cap=8000, attempts=5450, settled=5446, seed=36822101),
    "retry_": dict(run=INTERRUPTED_RUN + "-r2", cap=2550, attempts=2062, settled=2058, seed=36824101),
}
PRIOR_SETTLED = sum(row["settled"] for row in INTERRUPTED.values())
PRIOR_ATTEMPTS = sum(row["attempts"] for row in INTERRUPTED.values())
HISTORY_SOURCES = {name: HISTORICAL_OUTPUT_URI + "/benchmark/" + name
                   for name in HISTORICAL_FILES}
if C4_RETURN:
    from . import c4_slumbot as c4
    EXPERIMENT = "hunl_p368_combined_slumbot_c4_return_4000_v1"
    VARIANTS = ("combined",)
    RUN_NAMES = {"combined": c4.RUN}
    ACTION_SEEDS = {"combined": c4.ACTION_SEED}
    # Only scored-hand files are needed for the independent comparisons.
    HISTORY_SOURCES, HISTORICAL_FILES, HISTORICAL_GENERATIONS, HISTORICAL_SIZES = {}, {}, {}, {}
    for cohort in c4.COHORTS:
        name = c4.filename(cohort)
        pin = cohort["files"]["hand_results.jsonl"]
        HISTORY_SOURCES[name] = c4.ROOT + cohort["run"] + "/benchmark/hand_results.jsonl"
        HISTORICAL_FILES[name] = pin["sha256"]
        HISTORICAL_GENERATIONS[name] = pin["generation"]
        HISTORICAL_SIZES[name] = pin["size"]
if EXTEND_16K:
    EXPERIMENT = "hunl_p368_combined_slumbot_8000_to_16000_v1"
    VARIANTS = ("combined",)
    RUN_NAMES = {"combined": INTERRUPTED_RUN}
    MACHINE_TYPE = "n4d-custom-48-32768"
    MEMORY_MIB = 28 * 1024  # Reserve 4 GiB for the OS and Batch agent.
    TOTAL_HANDS = EXTENSION_CAP
    ACTION_SEEDS = {"combined": 36822101}
    BENCHMARK_SECONDS = 36 * 3600
    TASK_MAX_SECONDS = SETUP_MAX_SECONDS + BENCHMARK_SECONDS + PUBLICATION_RESERVE_SECONDS
    for name, generation, size, digest in (
        ("report.json", 1797890988581900, 434520,
         "190cf06a28a40e93327c920dd45ca2a8cd1f8fe78c4ad5acf24ea99a5108202b"),
        ("hand_results.jsonl", 1797890990658000, 17911074,
         "7c234ca8f452205e03ed8b4dce84c909b0c17aeecbdad34cb3526b87eca77b8a"),
    ):
        key = "extension_" + name
        HISTORY_SOURCES[key] = FIRST_EXTENSION_URI + "/benchmark/" + name
        HISTORICAL_FILES[key] = digest
        HISTORICAL_GENERATIONS[key] = generation
        HISTORICAL_SIZES[key] = size

if RESUME_16K:
    EXPERIMENT = "hunl_p368_combined_slumbot_remaining_496_v1"
    RUN_NAMES = {"combined": INTERRUPTED_RUN + "-r3"}
    TOTAL_HANDS = EXTENSION_CAP - PRIOR_SETTLED
    ACTION_SEEDS = {"combined": 36826101}
    BENCHMARK_SECONDS = 12 * 3600
    TASK_MAX_SECONDS = SETUP_MAX_SECONDS + BENCHMARK_SECONDS + PUBLICATION_RESERVE_SECONDS
    for prefix, name, generation, size, digest in (
        ("partial_", "report.json", 1798032875723547, 506733,
         "5d120afe4d5c3a41d5d40c1b63fc7a153707fc3ecdd31fdc1e83edb54668f8f3"),
        ("partial_", "hand_results.jsonl", 1798032878558377, 24649027,
         "8ebcf311224fdf674cdd862f6d37d4449be9aaa60dcb90b0e5bc965cd82adeac"),
        ("retry_", "report.json", 1798126343354929, 339846,
         "6fda99fef5fab513c7414d1076b39fd92dff74ff8ab27485cc01fd9f272dbaa8"),
        ("retry_", "hand_results.jsonl", 1798126344747924, 9200642,
         "d16542754fff0199922e37424ae46e4ce409f06d409f8b0e02ddf28f3aaa11ab"),
    ):
        key = prefix + name
        root = HISTORICAL_OUTPUT_URI.rsplit("/", 1)[0]
        HISTORY_SOURCES[key] = root + "/" + INTERRUPTED[prefix]["run"] + "/benchmark/" + name
        HISTORICAL_FILES[key] = digest
        HISTORICAL_GENERATIONS[key] = generation
        HISTORICAL_SIZES[key] = size


def validate_interrupted_report(report, prefix):
    """Require the pinned failed run and account for every open reservation."""
    prior = INTERRUPTED[prefix]
    if (report.get("status") != "INCOMPLETE_PROVIDER_ERROR"
            or report.get("error_type") != "AmbiguousOutcome"
            or report.get("workers_stopped") is not True or report.get("variant") != "combined"
            or report.get("total_hand_cap") != prior["cap"]
            or report.get("fresh_hand_attempts") != prior["attempts"]
            or report.get("completed_confirmation_hands") != prior["settled"]
            or len(report.get("unresolved_hands", [])) != prior["attempts"] - prior["settled"]
            or report.get("worker_seeds") != list(range(prior["seed"], prior["seed"] + WORKERS))
            or report.get("search_config") != search_configuration()
            or PRIOR_SETTLED + TOTAL_HANDS != EXTENSION_CAP):
        raise ValueError("Interrupted Slumbot report does not match the settled hand budget")


ACTION_SEED = ACTION_SEEDS["combined"]
THROUGHPUT_GATE_ENABLED = False
SOURCE_MANIFEST_NAME = "source_integrity.json"
TESTED_SOURCE_HASHES = dict(reference.TESTED_SOURCE_HASHES)
TESTED_SOURCE_ARCHIVE_SHA256 = reference.TESTED_SOURCE_ARCHIVE_SHA256
REFERENCE_PREFLIGHT_SHA256 = reference.REFERENCE_PREFLIGHT_SHA256
REFERENCE_PREFLIGHT_URI = reference.REFERENCE_PREFLIGHT_URI
REFERENCE_POSITION_RATES = dict(reference.REFERENCE_POSITION_RATES)


def validate_variant(variant):
    if variant == "range_dcfr" and not EXTENSION_PROFILE:
        return variant
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError("Variant is unknown or incompatible with this Slumbot study")
    return variant


def dcfr_study():
    """The coordinator and every spawned scoring worker inherit the same profile."""
    study = os.environ.get("HUNL_RANGE_DCFR_SLUMBOT", "slumbot")
    if study not in dcfr.SLUMBOT_PROFILES and study not in v2.RUNS:
        raise ValueError("Unknown Range/DCFR Slumbot study")
    return study


def time_limits(variant, *, range_study=None):
    """Scoring and task limits shared by the launcher and the cloud worker."""
    if variant == "range_dcfr" and (range_study or dcfr_study()) in (dcfr.N4D_EXTENSION, *v2.RUNS):
        play = 36 * 3600
        return play, SETUP_MAX_SECONDS + play + PUBLICATION_RESERVE_SECONDS
    return BENCHMARK_SECONDS, TASK_MAX_SECONDS


def action_seed(variant="combined"):
    variant = validate_variant(variant)
    if variant == "range_dcfr":
        study = dcfr_study()
        return v2.SEEDS[study] if study in v2.RUNS else dcfr.SLUMBOT_PROFILES[study]["action_seed"]
    return ACTION_SEEDS[variant]


def search_configuration(variant="combined"):
    """Use the settings from the corresponding head-to-head experiment."""
    if validate_variant(variant) == "range_dcfr":
        return dcfr.search_configuration()
    return reference.search_configuration()


def verify_tested_sources(variant=None, package=None):
    """Require the archived solver sources for this specific policy."""
    if variant is not None:
        validate_variant(variant)
    if variant == "range_dcfr":
        record = dcfr.verify_sources(package)
        if dcfr_study() in v2.RUNS:
            v2.verify_sources(package)
            record["implementation_sha256"].update(v2.FROZEN)
            record["study"] = dcfr_study()
        return record
    verified = reference.verify_tested_sources(package)
    return dict(verified, reference_slumbot_run=REFERENCE_RUN,
                verification_scope="Original combined and river-sweep source bytes; no throughput edits in the sweep-only variant")


def experiment_design(variant="combined", *, range_study=None):
    result = _variant_design(variant, range_study=range_study)
    result.update(provider_failure_limit=3, budget_unit="settled_hands",
        assignment="Each discarded hand frees a place for a fresh deal with a new attempt ordinal.",
        parallel_session_note="Four workers share a paced HTTP transport. Discard isolated ambiguous hands and start a fresh anonymous session on that worker. Stop after three provider failures without a settlement, on rate limits or on certificate errors.")
    return result


def _variant_design(variant, *, range_study=None):
    variant = validate_variant(variant)
    if variant == "range_dcfr":
        study = dcfr_study() if range_study is None else range_study
        if study in v2.RUNS:
            return v2.design(study)
        if study not in dcfr.SLUMBOT_PROFILES:
            raise ValueError("Unknown Range/DCFR Slumbot study")
        return dcfr.design(study)
    if range_study is not None:
        raise ValueError("Range/DCFR study supplied to another agent")
    combined = variant == "combined"
    result = reference.experiment_design()
    result.update(experiment=EXPERIMENT, variant=variant,
        policy_variant=("original_r2_combined_turn_river_search" if combined
                        else "original_river_sweep_without_throughput_optimizations"),
        policy_class="CombinedSearchPolicy" if combined else "RiverSweepSearchPolicy",
        solver_class="CombinedRangeSearch" if combined else "RiverSweepRangeSearch",
        turn_solver_class="CombinedRangeSearch" if combined else "RiverSweepRangeSearch",
        river_solver_class="CombinedRangeSearch" if combined else "ParallelRangeSearch",
        reference_slumbot_run=REFERENCE_RUN,
        new_source_integrity="Every archived runtime file is verified against source_integrity.json; the bootstrap independently checks the entire archive digest",
        search_config=search_configuration(variant),
        machine=MACHINE_TYPE, machine_vcpus=MACHINE_VCPUS,
        cpu_milli=CPU_MILLI, memory_mib=MEMORY_MIB,
        worker_seeds=[action_seed(variant) + i for i in range(WORKERS)],
        worker_seed_scope="Fresh variant-specific action-sampling streams; original search seed remains 20261222",
        historical_worker_seeds=[reference.ACTION_SEED + i for i in range(WORKERS)],
        candidate_change=("Fresh replication of the original r2 search implementation"
                          if combined else "Replace only throughput-optimized turn/river kernels with the original river-sweep turn and parallel river kernels"),
        throughput_optimizations=combined, river_card_parallelism=False,
        preflop_and_flop_policy="Frozen P368 unchanged",
        deployment_mixture="Original sweep-dependent N/(N+64); conservative P368 fallback and original admission criteria",
        hardware_equivalence_verified=False,
        hardware_change="Same 48 vCPUs and four disjoint 12-vCPU sets; highcpu VM supplies 96 GiB physical RAM and a 90000 MiB Batch request",
        memory_cap_scope="16 GiB per native solver is not a total-process memory limit",
        memory_measurement="Sample scoring coordinator plus worker process RSS and Linux cgroup current/peak memory; distinguish sampled process sums from cgroup peak and solver accounting",
        compute_comparability_note="Per-decision sources/settings and CPU allocation preserved; measure fixed-position throughput on the cheaper highcpu VM without a throughput admission gate",
        max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
        pacing_scope="Per job only; run the two jobs sequentially to retain the original aggregate API envelope",
        historical_combined_pooling=combined,
        historical_pooling_scope=("Separate descriptive 8000-hand cumulative report from original 4000 plus new completed hands; retain the fresh standalone result and disclose changed hardware, independent sessions/deals and unverified opponent version"
                                  if combined else "Never pool sweep-only hands with combined-agent history"),
        interpretation="Fresh private absolute Slumbot benchmark. Cross-run comparison is unpaired; no causal hardware, opponent-version or exploitability claim.")
    if EXTEND_16K:
        result.update(confirmation_hands=TOTAL_HANDS, total_hand_cap=TOTAL_HANDS,
            hardware_change="N4D replaces C4 with 48 vCPUs and 32 GiB RAM. Batch requests 28 GiB.",
            compute_comparability_note="Compare fixed-position throughput across CPUs. The 60-second decision budget can yield different sweep counts.",
            historical_worker_seeds=result["historical_worker_seeds"] + list(range(36821101, 36821105)),
            historical_pooling_scope="Two verified 4000-hand cohorts and 8000 fresh hands. Report the fresh sample separately and the pooled 16000 descriptively.")
    if RESUME_16K:
        result.update(interrupted_runs=[row["run"] for row in INTERRUPTED.values()],
            prior_attempts=PRIOR_ATTEMPTS, prior_settled=PRIOR_SETTLED,
            extension_settled_target=EXTENSION_CAP,
            historical_worker_seeds=result["historical_worker_seeds"] + list(range(36822101, 36822105))
                                    + list(range(36824101, 36824105)),
            historical_pooling_scope="Preserve 7504 settled hands. Add 496 settled hands to reach 8000.")
    if C4_RETURN:
        result.update(reference_slumbot_run=FIRST_EXTENSION,
            reference_slumbot_source_sha256=c4.SOURCE_SHA256,
            reference_wrapper_sha256=c4.WRAPPERS,
            historical_worker_seeds=list(c4.HISTORICAL_SEEDS),
            hardware_change="Return to the c4-highcpu-48 layout used for hands 4001 to 8000.",
            candidate_change="Frozen Combined agent with fresh action streams and isolated provider failure handling.",
            compute_comparability_note="Compare worker-level results, sweep counts, mixture and fallback with the earlier runs.",
            historical_pooling_scope="Report new 4000 separately, compare with 8000 N4D hands and the prior 4000 highcpu hands. Descriptive 20000 total.",
            pacing_scope="Run separately from every other Slumbot job in the project.",
            primary_comparison="Fresh C4 minus the 8000 N4D hands, independent deals, descriptive 95% Welch interval")
        c4.validate_design(result)
    return result
