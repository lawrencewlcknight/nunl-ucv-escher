"""Standard-library-only frozen additions for the preflop study."""
PREFLOP_REVISION = 1
PREFLOP_DEFAULTS = dict(
    preflop_artifact_directory="",
    preflop_buckets=169,
    preflop_samples_per_batch=96,
    preflop_max_batches=1048576,
    preflop_max_nodes=1024,
    preflop_max_raises=2,
    preflop_finalize_seconds=2.,
    preflop_warm_start_weight=.5,
    preflop_cache_max_se_bb=2.,
    preflop_cache_min_samples=64,
    preflop_cache_audit_fraction=.25,
)
PREPARATION_MAX_SECONDS = 4 * 3600
PREPARATION_SEED = 2026122401
PREPARATION_POLICY_SECONDS = 2 * 3600
PREPARATION_CACHE_SECONDS = 3600
PREPARATION_VALIDATION_SECONDS = 3600
PREPARATION_CACHE_CELLS = 256
PREPARATION_CACHE_SAMPLES = 512
PREPARATION_HOLDOUT_SAMPLES = 256
