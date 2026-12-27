"""Inherit completed v2 turn profiles and protect their per-hand river values."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import MappingProxyType

import numpy as np

from . import combined_range_search as resident
from .modicum import HANDS, public_context
from .range_v2_model import RangeV2Policy
from .search_cfr import SearchBudgetExpired

PROTECTION = .50
PRIOR_BB = 1.


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("continual_kernel.cpp")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("C++17 compiler required")
    flags = ("-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-pthread")
    key = hashlib.sha256(source.read_bytes()+(
        resident._source_hash()+compiler+os.uname().machine+repr(flags)).encode()).hexdigest()
    folder = Path(tempfile.gettempdir())/"hunl-combined-kernels"
    folder.mkdir(exist_ok=True)
    target = folder/("continual-"+key+".so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            temp = Path(scratch)/"kernel.so"
            subprocess.run([compiler, *flags, str(source), "-o", str(temp)], check=True, timeout=120)
            os.replace(temp, target)
    original = resident._library()
    lib = ctypes.CDLL(str(target))
    for name in ("create", "destroy", "shutdown", "add_table", "table_data", "add_plan",
                 "table_state", "stats", "set_sampled", "run_sampled", "run"):
        ref, method = [getattr(l, "hunl_combined_"+name) for l in (original, lib)]
        method.argtypes, method.restype = ref.argtypes, ref.restype
    lib.hunl_continual_run.argtypes = list(original.hunl_combined_run.argtypes)+[
        ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p]
    lib.hunl_continual_run.restype = ctypes.c_int
    return lib, key


def readonly(array):
    view = array.view()
    view.setflags(write=False)
    return view


@dataclass(frozen=True)
class TurnPlan:
    hero: int
    sweeps: int
    tables: MappingProxyType

    @classmethod
    def capture(cls, solver):
        """Take ownership of *views* on the published bank at final handoff.

        The turn solver closes immediately afterwards and is never advanced
        again. The NumPy base keeps the immutable resident payload alive even
        after its thread pool shuts down. No actual river is known yet.
        """
        if solver.street != 2 or solver.batch_size != 48 or not solver.iterations:
            raise ValueError("Expected completed turn sweeps")
        tables = {key: (node.actions, readonly(node.strategy_sum))
                  for key, node in solver.nodes.items() if len(node.board) == 5 and node.average_sweeps}
        return cls(solver.root.player, solver.iterations, MappingProxyType(tables))

    def matches(self, view):
        entry = self.tables.get(public_context(view))
        return (view.street == 3 and self.hero == view.actor and entry is not None
                and bool(np.any(entry[1] > 0)))

    def project(self, solver):
        """Map exact histories, including board, seat and native chip amounts.

        Re-rooting after a raise can leave more raises available in v2 than
        in the forecast. The old action probabilities remain on their original
        columns. At extra descendant nodes use the v2 blueprint. Both BR
        traversals see the same full re-rooted restricted game.
        """
        if solver.street != 3 or solver.root.player != self.hero or solver.root_context not in self.tables:
            return None
        profile = {}
        for key, node in solver.nodes.items():
            solver._check()
            if key not in self.tables:
                profile[key] = node.default
                continue
            actions, sums = self.tables[key]
            if not set(actions).issubset(node.actions):
                return None
            mass = sums.sum(1, keepdims=True)
            if key == solver.root_context and not np.any(mass > 0):
                return None
            rows = np.divide(sums, mass, out=np.zeros_like(sums), where=mass > 0)
            if actions != node.actions:
                full = np.zeros_like(node.default)
                full[:, [node.actions.index(a) for a in actions]] = rows
                rows = full
            # A zero-reach row has no supported forecast. Do not seed it
            # with the turn solver's uniform future initialisation.
            missing = mass[:, 0] <= 0
            rows[missing] = node.default[missing]
            if not np.isfinite(rows).all() or rows.min() < 0:
                raise ArithmeticError("Invalid inherited strategy")
            profile[key] = rows
        return profile


class TurnPolicy(RangeV2Policy):
    """Extract only the latest turn solve that actually passed v2 admission."""
    def reset_hand(self):
        super().reset_hand()
        self.plan = None

    def _mixed_root_rows(self, solver, blueprint, iterations):
        rows, weight = super()._mixed_root_rows(solver, blueprint, iterations)
        if solver.street == 2:
            self.plan = TurnPlan.capture(solver)
        return rows, weight

    def action_probabilities_from_view(self, view, **kwargs):
        self.plan = None
        result = super().action_probabilities_from_view(view, **kwargs)
        if not self.last_turn_deployed_mixture:
            self.plan = None
        return result


def outside_values(solver, profile):
    """Opponent best response by holding, in bb times compatible hero reach.

    Evaluate lazily on the realised branch using our committed reach, including
    the actual blueprint mixture. Never condition on actual private cards.
    """
    return solver._compiled_walk(solver._pack(None), 1-solver.root.player,
                                 profile, best_response=True)[0]


class _Dispatch:
    def __init__(self):
        self.lib, _ = library()
        self.inputs = None
        self.state = np.zeros((3, len(HANDS)), dtype=np.float64)

    def __getattr__(self, name):
        return getattr(self.lib, name)

    def hunl_combined_run(self, *args):
        if self.inputs is None:
            return self.lib.hunl_combined_run(*args)
        return self.lib.hunl_continual_run(*args, self.hero, self.inputs.ctypes.data,
                                          self.risk, self.state.ctypes.data)


class ProtectedRiver(resident.CombinedRangeSearch):
    """CFR+ with a hidden per-holding opponent opt-out and a v2 ordinary branch."""
    @property
    def native_library(self):
        return self.dispatch

    @native_library.setter
    def native_library(self, lib):
        if lib is not resident._library():
            raise ValueError("Unexpected resident ABI")
        self.dispatch = _Dispatch()

    def __init__(self, *args, plan, protection=PROTECTION, warm_bb=PRIOR_BB, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            if self.street != 3 or not 0 <= protection <= 1 or not 0 <= warm_bb < float("inf"):
                raise ValueError("Invalid continual river configuration")
            self.inherited = plan.project(self)
            if self.inherited is None:
                return  # Dispatch the unchanged resident v2 solve.
            d = self.dispatch
            d.hero, d.risk = self.root.player, protection
            k = self.kernels[self.board]
            self.outside = outside_values(self, self.inherited)
            # Give every board-compatible rival hand support on the opt-out
            # branch. Normalise both branches to identical compatible joint mass.
            broad = k.valid.astype(float)
            broad *= self.joint_mass / (broad @ k.compatible_mass(self.reach[d.hero]))
            d.inputs = np.stack((self.reach[1-d.hero], broad, self.outside))
            for node in self.nodes.values():
                self._check()
                # Initialise regret only. Keep the blueprint certificate and
                # all average-strategy counts independent of the warm start.
                mass = k.compatible_mass(self.reach[1-node.player])
                node.regrets[:] = warm_bb*np.maximum(0., mass[:, None])*self.inherited[node.context]
        except BaseException:
            self.close()
            raise


def comparison(solver, outside):
    """Evaluate both plans on identical committed ranges in the restricted tree."""
    hero = solver.root.player
    opp = solver.reach[1-hero]
    resolved = {k: solver._average(node) for k, node in solver.nodes.items()}
    after = outside_values(solver, resolved)
    increase = after-outside
    weights = opp/solver.joint_mass
    result = dict(inherited_br_bb=float(weights@outside), resolved_br_bb=float(weights@after),
                  positive_concession_bb=float(weights@np.maximum(0., increase)),
                  net_concession_bb=float(weights@increase))
    if isinstance(solver, ProtectedRiver):
        mass = opp*solver.kernels[solver.board].compatible_mass(solver.reach[hero])
        enter = solver.dispatch.state[2]/solver.iterations
        result["mean_opt_out"] = float(1.-mass@enter/solver.joint_mass)
    return result


class RiverPolicy(RangeV2Policy):
    """Both arms measure the same diagnostics. Only the candidate uses the gadget."""
    def __init__(self, *args, plan, protected):
        super().__init__(*args)
        self.plan, self.protected = plan, protected

    def reset_hand(self):
        super().reset_hand()
        self.plan = None
        self.audit = {}

    def action_probabilities_from_view(self, view, **kwargs):
        self.audit = {}
        result = super().action_probabilities_from_view(view, **kwargs)
        self.audit["matched"] = self.plan is not None and self.plan.matches(view)
        return result

    def _make_range_search(self, street, *args, **kwargs):
        if street == 3 and self.protected and self.plan is not None:
            view = args[1].decision_view()
            if self.plan.matches(view):
                kwargs["batch_size"] = 1
                return ProtectedRiver(*args, plan=self.plan, **kwargs)
        return super()._make_range_search(street, *args, **kwargs)

    def _river_admission_certificate(self, solver, deadline):
        cert = super()._river_admission_certificate(solver, deadline)
        if cert is None or self.plan is None:
            return cert
        old = solver.deadline
        try:
            solver.deadline = deadline
            active = isinstance(solver, ProtectedRiver) and solver.inherited is not None
            profile = solver.inherited if active else self.plan.project(solver)
            if profile is not None:
                outside = solver.outside if active else outside_values(solver, profile)
                self.audit.update(comparison(solver, outside), protected=active)
            solver._check()
        except SearchBudgetExpired:
            self.audit["audit_timeout"] = True
        finally:
            solver.deadline = old
        return cert

    def _mixed_root_rows(self, solver, blueprint, iterations):
        rows, weight = super()._mixed_root_rows(solver, blueprint, iterations)
        if self.plan is not None and solver.root_context in self.plan.tables:
            actions, sums = self.plan.tables[solver.root_context]
            mass = sums.sum(1, keepdims=True)
            prior = np.divide(sums, mass, out=np.zeros_like(sums), where=mass > 0)
            deployed = np.zeros((len(HANDS), 7))
            for i, row in rows.items():
                for a, p in row.items():
                    deployed[i, a] = p
            deployed[:, actions] -= prior
            h = solver.root.player
            w = solver.reach[h]*solver.kernels[solver.board].compatible_mass(solver.reach[1-h])
            w = np.maximum(0., w)*(mass[:, 0] > 0)
            self.audit["forecast_mass"] = float(w.sum()/solver.joint_mass)
            if w.sum() > 0:
                self.audit["deployed_tv"] = float(w@np.abs(deployed).sum(1)*.5/w.sum())
        return rows, weight
