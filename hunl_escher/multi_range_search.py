"""One shared strategy, four opponent reaches and an adaptive adverse root player."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from . import combined_range_search as resident
from .modicum import HANDS
from .range_v2_model import (RangeV2Policy, STYLES, initial_styles, size_emission,
                             strength, update_styles)
from .rebel_belief import PBS

RISK = .20
SCENARIOS = ("central", "conservative", "aggressive", "blueprint")


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("multi_range_kernel.cpp")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("C++17 compiler required")
    flags = ("-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-pthread")
    key = hashlib.sha256(source.read_bytes()+(
        resident._source_hash()+compiler+os.uname().machine+repr(flags)).encode()).hexdigest()
    folder = Path(tempfile.gettempdir())/"hunl-combined-kernels"
    folder.mkdir(exist_ok=True)
    target = folder/("multi-"+key+".so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            temp = Path(scratch)/"multi.so"
            subprocess.run([compiler, *flags, str(source), "-o", str(temp)], check=True, timeout=120)
            os.replace(temp, target)
    original = resident._library()
    lib = ctypes.CDLL(str(target))
    for name in ("create", "destroy", "shutdown", "add_table", "table_data", "add_plan",
                 "table_state", "stats", "set_sampled", "run_sampled"):
        ref, method = [getattr(l, "hunl_combined_"+name) for l in (original, lib)]
        method.argtypes, method.restype = ref.argtypes, ref.restype
    lib.hunl_combined_set_dcfr.argtypes = [ctypes.c_void_p]
    lib.hunl_combined_set_dcfr.restype = ctypes.c_int
    lib.hunl_multi_run.argtypes = list(original.hunl_combined_run.argtypes)+[
        ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
    lib.hunl_multi_run.restype = ctypes.c_int
    return lib, key


class _Dispatch:
    """Per-solver native entry point. Reuse the resident deadline and bank handoff."""
    def __init__(self):
        self.lib, self.key = library()
        self.state = np.zeros(12, dtype=np.float64)

    def __getattr__(self, name):
        return getattr(self.lib, name)

    def hunl_combined_run(self, *args):
        return self.lib.hunl_multi_run(*args, self.ranges.ctypes.data, self.hero, self.joint,
                                       self.risk, self.state.ctypes.data)


class MultiRangeSearch(resident.CombinedRangeSearch):
    @property
    def native_library(self):
        return self.dispatch

    @native_library.setter
    def native_library(self, original):
        # The parent initializes this before it creates the owning native handle.
        if original is not resident._library():
            raise ValueError("Unexpected resident ABI")
        self.dispatch = _Dispatch()

    def __init__(self, *args, alternatives, risk=RISK, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            d = self.dispatch
            if self.street == 2 and (self.batch_size != 48 or d.hunl_combined_set_dcfr(self._handle)):
                raise ValueError("Turn requires discounted full sweeps")
            d.hero = int(self.root.player)
            d.joint, d.risk = self.joint_mass, float(risk)
            alt = np.array(alternatives, dtype=np.float64, copy=True)
            if (alt.shape != (3, len(HANDS)) or not np.isfinite(alt).all()
                    or alt.min() < 0 or not 0 <= risk <= 1):
                raise ValueError("Invalid multi-range specification")
            kernel = self.kernels[self.board]
            alt *= kernel.valid
            normalizers = alt @ kernel.compatible_mass(self.reach[d.hero])
            if not np.all(normalizers > 0):
                raise ValueError("Opponent scenario has no compatible joint deals")
            alt *= (self.joint_mass/normalizers)[:, None]
            d.ranges = np.vstack((self.reach[1-d.hero], alt))
            if not np.isfinite(d.ranges).all():
                raise ValueError("Nonfinite opponent scenario")
        except BaseException:
            self.close()
            raise

    def diagnostics(self):
        result = super().diagnostics()
        d = self.dispatch
        result.update(solver="multi_range_dcfr" if self.street == 2 else "multi_range_cfr_plus",
                      selector_mean=(d.state[4:8]/max(self.iterations, 1)).tolist(),
                      last_opponent_ev_bb=d.state[8:].tolist(), scenario_order=list(SCENARIOS))
        return result


def alternate_reaches(beliefs, hero, board):
    """Reconstruct three alternatives from the same observed opponent actions.

    Each fixed expert is conditioned on the entire history. Tilt its raise
    likelihood toward made hands or bluffs, renormalizing over legal actions
    BEFORE applying the exact-size observation. Never modify the v2 state.
    """
    from .modicum import HAND_ARRAY
    valid = ~np.isin(HAND_ARRAY, board).any(1)
    reaches = np.broadcast_to(valid, (3, len(HANDS))).astype(float)
    styles = initial_styles()
    for view, native, prior, _, _ in beliefs.updates:
        if view.actor == hero:
            raise ValueError("Cannot replace own committed probabilities")
        beliefs.oracle.check_budget()
        pbs = PBS.from_state(*beliefs.reference.at(view))
        _, _, experts, _ = beliefs.predictor.components(pbs, prior, styles)
        emission = size_emission(pbs, native)
        styles = update_styles(styles, experts, emission)
        s = strength(pbs)
        ratios = np.empty_like(reaches)
        for i, (name, sign) in enumerate((("tight", 1.), ("aggressive", -1.))):
            rows = experts[:, STYLES.index(name)].copy()
            rows[:, 2:] *= np.exp(sign*.75*s[:, None])
            ratios[i] = (rows @ emission)/rows.sum(1)
        ratios[2] = experts[:, STYLES.index("p368")] @ emission
        reaches *= ratios
        total = reaches.sum(1)
        if not np.isfinite(total).all() or total.min() <= 0:
            raise ArithmeticError("Invalid alternate posterior")
        reaches /= total[:, None]
    return reaches


class MultiRangePolicy(RangeV2Policy):
    """Only late solving changes. Keep v2's deadline, central river guard and fallback."""
    def _make_range_search(self, street, game, public, reach, oracle, **kwargs):
        board = tuple(public._cards[4:])
        alt = alternate_reaches(self.beliefs, public.current_player(), board)
        oracle.check_budget()
        kwargs["batch_size"] = 48 if street == 2 else 1
        return MultiRangeSearch(game, public, reach, oracle, alternatives=alt, **kwargs)
