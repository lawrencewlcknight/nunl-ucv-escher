"""Fixed protocol and byte-verified December 6 reference implementation.

Only the evaluation/packaging harness is new. Never import the current solver
into a replication process, and never deserialize a policy before verification.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile

EXPERIMENT = "hunl_p368_original_advanced_replication_v1"
REVISION = 1
TOTAL_GROUPS = 32000
SHARD_COUNT = 4
GROUPS_PER_SHARD = 8000
WORKERS = 16
SEED = 20261213
ALPHA = .05
EVALUATION_MAX_SECONDS = 24 * 3600
TASK_MAX_SECONDS = 28 * 3600
PUBLICATION_RESERVE_SECONDS = 900
SOURCE_URI = "gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201"
POLICY_SHA256 = "7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98"
MANIFEST_SHA256 = "541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4"
REFERENCE_SHA256 = "130e45a98f1e0b4102f65674d53ececc8d2df303aef450710b885af63edc8b21"
REFERENCE_SEARCH_SHA256 = "8a80f7836aa5af65a7411ddafad6dced6155ce0e5154b906785171c898f6bd66"
ROOT = Path(__file__).resolve().parent
REFERENCE_ARCHIVE = ROOT / "reference-source.tar.gz"
REFERENCE_MANIFEST = ROOT / "reference-manifest.json"
REFERENCE_PACKAGES = ("hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr")
SEARCH_CONFIG = dict(
    seed=20261206, max_decision_seconds=60., early_search_enabled=False,
    early_iterations=32768, early_buckets=128, early_rollouts=3,
    early_min_updates=16, early_prior_updates=64, early_max_mixture=.8,
    early_min_opponent_coverage=.5, range_floor=1e-6, policy_cache_size=100000,
    max_nodes_per_iteration=100000, late_iterations=4096, late_min_iterations=64,
    turn_min_iterations=512, late_average_delay=16, late_max_raises=2,
    late_max_nodes=32768, late_prior_iterations=64, late_max_mixture=1.,
    late_min_board_samples=48, turn_min_updates_per_board=4,
    river_certificate_tolerance_bb=.01,
)
RUNTIME_VERSIONS = dict(python="3.11.2", torch="2.7.0+cpu", numpy="1.26.4",
                        scipy="1.13.1", open_spiel="1.6.3")
INPUTS = {
    "continuation.json": dict(uri=SOURCE_URI + "/continuation.json",
        generation="1796436101746613", bytes=111824, sha256=MANIFEST_SHA256),
    "P368.json": dict(uri=SOURCE_URI + "/P368.json", generation="1796436099948527",
        bytes=7064, sha256="bd5e18c2bd760695e4e4376c615e3c73007f4c124f345bfe702233970d4ff3e3"),
    "P368.pkl": dict(uri=SOURCE_URI + "/P368.pkl", generation="1796436099295666",
        bytes=1233680, sha256=POLICY_SHA256),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def group_ids(shard_index):
    if isinstance(shard_index, bool) or not isinstance(shard_index, int) or not 0 <= shard_index < SHARD_COUNT:
        raise ValueError("Shard index must be an integer from 0 through 3")
    start = shard_index * GROUPS_PER_SHARD
    return range(start, start + GROUPS_PER_SHARD)


def specification():
    return dict(
        experiment=EXPERIMENT, revision=REVISION, total_groups=TOTAL_GROUPS,
        total_hands=TOTAL_GROUPS * 2, shard_count=SHARD_COUNT,
        groups_per_shard=GROUPS_PER_SHARD, workers_per_shard=WORKERS,
        torch_threads=1, seed=SEED, alpha=ALPHA, primary_endpoint="advanced_vs_frozen_P368_bb_per_100",
        observation="mean_of_two_complete_seat_swapped_hands",
        reference_run="hunl-p368-advanced-search-20261206",
        reference_sha256=REFERENCE_SHA256, reference_search_sha256=REFERENCE_SEARCH_SHA256,
        policy_sha256=POLICY_SHA256, manifest_sha256=MANIFEST_SHA256,
        configuration=dict(SEARCH_CONFIG), runtime_versions=dict(RUNTIME_VERSIONS),
        source_uri=SOURCE_URI, source_inputs={name: dict(record) for name, record in INPUTS.items()},
        pilot_groups=0, historical_results_pooled=False,
        stopping_rule="All 32000 preassigned pairs; no outcome-dependent stopping or sample-size selection",
        inference="Two-sided 95% Student interval across independent pair means; incomplete samples are descriptive only",
        planning=dict(target_effect_bb100=20., target_power=.90,
                      historical_pair_variance_bb2=80.8675360329444,
                      variance_multiplier=1.5,
                      power_is_estimated_not_guaranteed=True),
        evaluation_max_seconds=EVALUATION_MAX_SECONDS,
        task_max_seconds=TASK_MAX_SECONDS,
        decision_deadline_semantics="Original cooperative 60-second allowance including original post-solve finalization; not a strict end-to-end 60-second cap",
    )


def fingerprint():
    return hashlib.sha256(json.dumps(specification(), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference_files():
    """The archive digest is the trust anchor, not a separately editable index."""
    if sha256(REFERENCE_ARCHIVE) != REFERENCE_SHA256:
        raise ValueError("Original reference archive checksum mismatch")
    files = {}
    with tarfile.open(REFERENCE_ARCHIVE, "r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or member.name in files or "\\" in member.name):
                raise ValueError("Unsafe or duplicate reference archive member")
            files[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    if files.get("hunl_escher/advanced_search.py") != REFERENCE_SEARCH_SHA256:
        raise ValueError("Original advanced-search implementation checksum mismatch")
    recorded = json.loads(REFERENCE_MANIFEST.read_text())
    if (recorded.get("archive_sha256") != REFERENCE_SHA256
            or recorded.get("files") != files or recorded.get("configuration") != SEARCH_CONFIG):
        raise ValueError("Reference provenance index differs from archived source/configuration")
    return files


def verify_reference(root):
    root = Path(root).resolve()
    files = reference_files()
    for name, digest in files.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError("Reference source changed or missing: " + name)
        if not path.resolve().is_relative_to(root):
            raise ValueError("Reference source escapes its root")
    for package in REFERENCE_PACKAGES:
        for path in (root / package).rglob("*.py"):
            if str(path.relative_to(root)) not in files:
                raise ValueError("Unexpected Python module in reference runtime: " + str(path))
    return dict(archive_sha256=REFERENCE_SHA256, search_sha256=REFERENCE_SEARCH_SHA256,
                verified_files=len(files), reference_root=str(root))


def extract_reference(destination):
    destination = Path(destination).resolve()
    reference_files()
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(REFERENCE_ARCHIVE, "r:gz") as archive:
        for member in archive.getmembers():
            path = destination / member.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(member).read())
    verify_reference(destination)
    return destination


def activate_reference(root):
    """Fail closed if a process has already imported newer implementation code."""
    root = Path(root).resolve()
    verification = verify_reference(root)
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in REFERENCE_PACKAGES:
            filename = getattr(module, "__file__", None)
            if filename is None or not Path(filename).resolve().is_relative_to(root):
                raise RuntimeError("Current/non-reference module already imported: " + name)
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    # Spawned children inherit these limits before importing NumPy/Torch.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    return verification
