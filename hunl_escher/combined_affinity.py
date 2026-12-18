"""Allocate whole physical cores to concurrent matches on the C4 worker VM."""
from __future__ import annotations

import os
from pathlib import Path


def allocate_cpu_sets(workers, threads, available=None, *, topology_root="/sys/devices/system/cpu"):
    """Return disjoint equal allocations without splitting available SMT siblings.

    Linux logical CPU numbering need not put siblings next to each other. Read
    package/core IDs instead of taking adjacent slices of logical CPU numbers.
    The parent and all match workers use this same deterministic allocation.
    """
    if type(workers) is not int or type(threads) is not int or workers < 1 or threads < 1:
        raise ValueError("Positive integer workers and threads required")
    if available is None:
        if not hasattr(os, "sched_getaffinity"):
            raise RuntimeError("Production CPU allocation requires Linux affinity")
        available = os.sched_getaffinity(0)
    cpus = sorted(set(available))
    if len(cpus) < workers * threads:
        raise RuntimeError("Insufficient available CPUs for equal match allocations")
    cores = {}
    for cpu in cpus:
        topology = Path(topology_root) / f"cpu{cpu}" / "topology"
        try:
            package = int((topology / "physical_package_id").read_text().strip())
            core = int((topology / "core_id").read_text().strip())
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot verify physical CPU topology for CPU {cpu}") from exc
        cores.setdefault((package, core), []).append(cpu)
    groups = [cores[key] for key in sorted(cores)]
    allocations = []
    for _ in range(workers):
        selected = []
        remaining = []
        for siblings in groups:
            if len(selected) + len(siblings) <= threads:
                selected.extend(siblings)
            else:
                remaining.append(siblings)
        if len(selected) != threads:
            raise RuntimeError("Equal match allocations would split physical-core SMT siblings")
        allocations.append(sorted(selected))
        groups = remaining
    return allocations


def apply_cpu_set(cpus):
    selected = sorted(cpus)
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Production match workers require Linux CPU affinity")
    os.sched_setaffinity(0, selected)
    if sorted(os.sched_getaffinity(0)) != selected:
        raise RuntimeError("Match worker CPU affinity was not applied")
    return selected
