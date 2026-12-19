"""Frozen design for the P200--P368 average-policy round robin (stdlib only)."""
from itertools import combinations

EXPERIMENT_ID = "hunl_p200_p368_round_robin_v1"
RUN_NAME = "hunl-p200-p368-round-robin-20261219"
LABELS = ("P200", "P224", "P248", "P272", "P296", "P320", "P344", "P368")
MATCHUPS = tuple((f"{a}-vs-{b}", a, b) for a, b in combinations(LABELS, 2))
TARGET_GROUPS = 1_000_000
HANDS_PER_GROUP = 2 * len(MATCHUPS)
WORKERS = 16
DEAL_SEED = 2026123101
SMOKE_SEED = 2026123199
SMOKE_GROUPS = 4
BATCH_GROUPS = 32
FAMILY_ALPHA = 0.05
SETUP_SECONDS = 3600
INITIALIZATION_SECONDS = 1800
EVALUATION_SECONDS = 14 * 3600
FINALIZATION_SECONDS = 3600
TASK_SECONDS = 16 * 3600
