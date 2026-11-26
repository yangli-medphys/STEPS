"""
STEPS objectives: matRad-exact dose objectives (CPU reference + GPU).

Reproduces, pointwise, the objective value and (sub)gradient semantics of
matRad's matRad_objectiveFunction / matRad_objectiveGradient (commit c014dc8)
for the four objective types used by code_the baseline's 15-scenario VWWC pipeline:
MaxDVH{d_ref, Vmax%}, MinDVH{d_ref, Vmin%}, SquaredDeviation{d_ref},
SquaredOverdosing{d_max}.

Semantics mirrored from the matRad sources:
  * Per-fraction RBExDose d_s = rbe * D_s @ w with rbe = 1.1 (constant-RBE
    projection, matRad_ConstantRBEProjection.m); w-gradient of a dose-space
    vector q_s is rbe * D_s.T @ q_s.
  * All dose parameters are per-fraction (total-course value / N_FRACTIONS,
    matRad_fluenceOptimization.m:79) via ObjectiveSpec.dose_per_fraction_gy.
  * d_ref2 quantile (matRad_calcInversDVH.m): descending sort, 1-based index
    max(1, ceil(frac * N)).
  * MaxDVH: dev = d - d_ref, zeroed where d < d_ref or d > d_ref2;
    f = (1/N) sum(dev^2), grad = (2/N) dev. MinDVH symmetric (zeroed where
    d > d_ref or d < d_ref2). SquaredDeviation / SquaredOverdosing as in the
    matRad class files.
  * VWWC (matRad_objectiveFunction.m:108-132, matRad_objectiveGradient.m:
    121-161): per-voxel worst-case dose across scenarios -- min for TARGET,
    max for OAR -- and the objective is evaluated on that composite vector.
    ALL four CTV objectives (including MaxDVH and SquaredOverdosing) use the
    per-voxel MIN, because CTV is TARGET. The subgradient is routed only to
    each voxel's argmin/argmax scenario (first occurrence on ties, matching
    MATLAB min/max), then projected to w via rbe * D_s.T.
  * robustness == 'none': nominal scenario only (index 0), no scenario
    probability weighting (matRad_objectiveFunction.m:78-82).
  * Total objective f = sum_k penalty_k * f_k; constraint w >= 0 lives in the
    solver, not here.

This is a pure compute module: Dij matrices are passed in by the caller.
Only structure-mask npz reading is provided as an IO helper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse

from steps_config import RBE, ObjectiveSpec

try:  # GPU backend is optional; CPU reference must work without cupy.
    import cupy as cp
    _HAS_CUPY = True
except Exception:  # pragma: no cover - depends on host
    cp = None
    _HAS_CUPY = False

OBJ_TYPES = ("MaxDVH", "MinDVH", "SquaredDeviation", "SquaredOverdosing")


# ---------------------------------------------------------------------------
# Backend-agnostic objective kernels (xp = numpy or cupy)
# ---------------------------------------------------------------------------
def invers_dvh_level(d, frac: float, xp=np):
    """matRad_calcInversDVH: dose level d such that V(d) = frac.

    Descending sort, 1-based index max(1, ceil(frac * N)).
    """
    n = d.shape[0]
    if n == 0:
        raise ValueError("empty dose vector")
    ds = xp.sort(d)[::-1]
    ix = max(1, int(math.ceil(frac * n))) - 1  # MATLAB 1-based -> 0-based
    return ds[ix]


def objective_value_and_grad(xp, obj_type: str, d, d_ref: float, pct: float):
    """Unpenalized objective value and dose-space gradient.

    Mirrors computeDoseObjectiveFunction / computeDoseObjectiveGradient of the
    four matRad DoseObjectives classes. `d` is the per-fraction RBExDose at
    the structure voxels; `d_ref` is the per-fraction dose parameter; `pct`
    is the volume percent for DVH objectives (ignored otherwise).

    Returns (f, g) with f = (1/N) sum(dev^2), g = (2/N) dev.
    """
    n = d.shape[0]
    dev = d - d_ref
    if obj_type == "MaxDVH":
        d_ref2 = invers_dvh_level(d, pct / 100.0, xp)
        dev = xp.where((d < d_ref) | (d > d_ref2), 0.0, dev)
    elif obj_type == "MinDVH":
        d_ref2 = invers_dvh_level(d, pct / 100.0, xp)
        dev = xp.where((d > d_ref) | (d < d_ref2), 0.0, dev)
    elif obj_type == "SquaredDeviation":
        pass
    elif obj_type == "SquaredOverdosing":
        dev = xp.maximum(dev, 0.0)
    else:
        raise ValueError(f"unknown objective type {obj_type!r}")
    f = float((dev * dev).sum() / n)
    g = (2.0 / n) * dev
    return f, g


# ---------------------------------------------------------------------------
# Objective binding
# ---------------------------------------------------------------------------
def structure_type_from_name(name: str) -> str:
    """matRad robust_evaluation convention: ctv*/gtv* -> TARGET, else OAR."""
    key = name.replace("_", "").replace(" ", "").lower()
    return "TARGET" if key.startswith(("ctv", "gtv")) else "OAR"


@dataclass
class DoseObjective:
    """One matRad-style objective bound to structure voxel indices.

    voxels: int64 dose-grid linear indices of the structure.
    struct_type: 'TARGET' (VWWC takes per-voxel min) or 'OAR' (max).
    """
    spec: ObjectiveSpec
    voxels: np.ndarray
    struct_type: str

    def __post_init__(self):
        self.voxels = np.asarray(self.voxels, dtype=np.int64).ravel()
        if self.voxels.size == 0:
            raise ValueError(f"objective on empty structure {self.spec.structure!r}")
        if self.spec.obj_type not in OBJ_TYPES:
            raise ValueError(f"unknown objective type {self.spec.obj_type!r}")
        if self.spec.robustness not in ("VWWC", "none"):
            raise ValueError(f"unsupported robustness {self.spec.robustness!r}")

    @property
    def is_target(self) -> bool:
        return self.struct_type == "TARGET"

    @property
    def is_vwwc(self) -> bool:
        return self.spec.robustness == "VWWC"

    @property
    def d_ref(self) -> float:
        """Per-fraction dose parameter (total / N_FRACTIONS)."""
        return self.spec.dose_per_fraction_gy

    def value_and_grad(self, d: np.ndarray) -> Tuple[float, np.ndarray]:
        """Unpenalized (f, g) on a per-fraction RBExDose vector at self.voxels."""
        return objective_value_and_grad(np, self.spec.obj_type,
                                        np.asarray(d, dtype=np.float64),
                                        self.d_ref, self.spec.pct)

    def value_and_grad_from_doses(
            self, doses: Sequence[np.ndarray], n_voxels: int,
            nominal_index: int = 0
    ) -> Tuple[float, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
        """Penalized value and routed dose-space gradient from scenario doses.

        doses: per-scenario per-fraction RBExDose vectors on the full dose
        grid (doses[s] = rbe * D_s @ w). Returns (penalty * f, grads) where
        grads maps scenario index -> (voxel_indices, gradient_values); the
        weight-space gradient contribution is rbe * D_s.T @ (scattered vals).
        VWWC routes to argmin (TARGET) / argmax (OAR), first occurrence on
        ties; 'none' uses only the nominal scenario.
        """
        pen = self.spec.penalty
        if not self.is_vwwc:
            d_i = np.asarray(doses[nominal_index], dtype=np.float64)[self.voxels]
            f, g = self.value_and_grad(d_i)
            return pen * f, {nominal_index: (self.voxels, pen * g)}
        d_scen = np.stack([np.asarray(ds, dtype=np.float64)[self.voxels]
                           for ds in doses], axis=1)  # (Nv, S)
        if self.is_target:
            ix = np.argmin(d_scen, axis=1)
        else:
            ix = np.argmax(d_scen, axis=1)
        d_i = d_scen[np.arange(d_scen.shape[0]), ix]
        f, g = self.value_and_grad(d_i)
        delta = pen * g
        grads: Dict[int, List] = {}
        for s in range(d_scen.shape[1]):
            m = ix == s
            if np.any(m):
                grads[s] = (self.voxels[m], delta[m])
        return pen * f, grads


def load_structure_masks(npz_path) -> Dict[str, np.ndarray]:
    """Load structure_masks.npz: structure name -> int64 voxel indices."""
    out: Dict[str, np.ndarray] = {}
    with np.load(Path(npz_path)) as z:
        for key in z.files:
            out[key] = np.asarray(z[key], dtype=np.int64).ravel()
    return out


def pair_objectives(specs: Sequence[ObjectiveSpec],
                    masks: Dict[str, np.ndarray]) -> List[DoseObjective]:
    """Bind objective specs to structure voxels.

    Structures missing from the mask dict (or empty) are skipped, matching
    matRad's empty-cst{i,4} guard. Names are normalised (case/space/underscore
    insensitive): the weights CSV writes 'ring2'/'BrainStemPRV3' while the
    mask npz stores 'Ring2'/'BrainStem PRV3' -- the exact-match version
    silently dropped the ring penalties and the BrainStem PRV for every
    patient, so STEPS was NOT optimising under the same objective
    set as the baseline.
    """
    import re

    def _norm(name: str) -> str:
        return re.sub(r"[\s_]+", "", name).lower()

    norm_masks = {_norm(k): v for k, v in masks.items()}
    objs: List[DoseObjective] = []
    for spec in specs:
        vox = norm_masks.get(_norm(spec.structure))
        if vox is None or np.asarray(vox).size == 0:
            continue
        objs.append(DoseObjective(spec=spec, voxels=vox,
                                  struct_type=structure_type_from_name(
                                      spec.structure)))
    return objs


# ---------------------------------------------------------------------------
# CPU reference: total objective over scenarios
# ---------------------------------------------------------------------------
def total_objective_and_grad_cpu(
        D_scenes: Sequence[sparse.spmatrix], w: np.ndarray,
        objectives: Sequence[DoseObjective],
        nominal_index: int = 0, rbe: float = RBE
) -> Tuple[float, np.ndarray]:
    """Total matRad objective f = sum_k penalty_k f_k and w-gradient (CPU).

    D_scenes: per-scenario dose-influence matrices (n_voxels x n_spots),
    scenario 0 = nominal. w: per-fraction spot weights. Returns (f, grad).
    """
    w = np.asarray(w, dtype=np.float64)
    n_voxels, n_spots = D_scenes[0].shape
    grad = np.zeros(n_spots, dtype=np.float64)
    f_tot = 0.0

    nom_objs = [o for o in objectives if not o.is_vwwc]
    vwwc_objs = [o for o in objectives if o.is_vwwc]

    # ---- nominal-only objectives (robustness 'none') ----
    if nom_objs:
        D0 = D_scenes[nominal_index].tocsr()
        d_nom = rbe * (D0 @ w)
        dg = np.zeros(n_voxels, dtype=np.float64)
        for obj in nom_objs:
            f, g = obj.value_and_grad(d_nom[obj.voxels])
            f_tot += obj.spec.penalty * f
            dg[obj.voxels] += obj.spec.penalty * g
        grad += rbe * (D0.T @ dg)

    # ---- VWWC objectives: per-voxel worst case across scenarios ----
    if vwwc_objs:
        union = np.unique(np.concatenate([o.voxels for o in vwwc_objs]))
        d_all = np.empty((union.size, len(D_scenes)), dtype=np.float64)
        for s, Ds in enumerate(D_scenes):
            d_all[:, s] = rbe * (Ds.tocsr()[union] @ w)
        q_all = np.zeros_like(d_all)  # routed penalty-weighted dose gradients
        for obj in vwwc_objs:
            pos = np.searchsorted(union, obj.voxels)
            d_scen = d_all[pos]
            ix = np.argmin(d_scen, axis=1) if obj.is_target \
                else np.argmax(d_scen, axis=1)
            d_i = d_scen[np.arange(d_scen.shape[0]), ix]
            f, g = obj.value_and_grad(d_i)
            f_tot += obj.spec.penalty * f
            np.add.at(q_all, (pos, ix), obj.spec.penalty * g)
        for s, Ds in enumerate(D_scenes):
            q = q_all[:, s]
            if np.any(q):
                dg = np.zeros(n_voxels, dtype=np.float64)
                dg[union] = q
                grad += rbe * (Ds.tocsr().T @ dg)
    return f_tot, grad


# ---------------------------------------------------------------------------
# GPU evaluation (cupy), cooperating with steps_gpu_fista.ScenarioStreamer
# ---------------------------------------------------------------------------
class GPUObjectiveEvaluator:
    """Two-pass streaming evaluation of the total objective on the GPU.

    Usage with steps_gpu_fista.ScenarioStreamer:

        ev = GPUObjectiveEvaluator(objectives, n_voxels, n_scenarios)
        f, grad_g = ev.value_and_grad(streamer, w_g)   # w_g: cupy float64

    Pass 1 streams all scenarios once: it stores the RBExDose at the union of
    VWWC structure voxels (needed for the cross-scenario per-voxel min/max)
    and fully evaluates the nominal-only objectives on scenario
    `nominal_index`. Pass 2 streams again to project the routed VWWC
    subgradients through rbe * D_s.T. Dose matvecs run in float32 (same as
    steps_gpu_fista._make_fns); objective values and gradient accumulation
    run in float64.
    """

    def __init__(self, objectives: Sequence[DoseObjective], n_voxels: int,
                 n_scenarios: int, nominal_index: int = 0, rbe: float = RBE):
        if not _HAS_CUPY:
            raise ImportError("cupy is required for GPUObjectiveEvaluator")
        self.objectives = list(objectives)
        self.n_voxels = int(n_voxels)
        self.n_scen = int(n_scenarios)
        self.nominal_index = int(nominal_index)
        self.rbe = float(rbe)

        self.nom_objs = [o for o in self.objectives if not o.is_vwwc]
        self.vwwc_objs = [o for o in self.objectives if o.is_vwwc]
        self._nom_vox = {id(o): cp.asarray(o.voxels) for o in self.nom_objs}

        self.union_cp = None
        self._vwwc_pos: Dict[int, np.ndarray] = {}
        if self.vwwc_objs:
            union = np.unique(np.concatenate([o.voxels for o in
                                              self.vwwc_objs]))
            self.union_cp = cp.asarray(union)
            for o in self.vwwc_objs:
                self._vwwc_pos[id(o)] = cp.asarray(
                    np.searchsorted(union, o.voxels))

    def value_and_grad(self, streamer, w_g) -> Tuple[float, "cp.ndarray"]:
        """Returns (f_float, grad_w_cupy_float64)."""
        n_scen = self.n_scen
        store = None
        if self.vwwc_objs:
            store = cp.zeros((self.union_cp.shape[0], n_scen), cp.float64)
        zero_g = cp.zeros(w_g.shape[0], cp.float32)
        rbe = self.rbe

        def pass1(Dg, u, x_g, _):
            d = rbe * (Dg @ x_g.astype(cp.float32))
            if store is not None:
                store[:, u] = d[self.union_cp]
            if u != self.nominal_index or not self.nom_objs:
                return zero_g, 0.0
            f_u = 0.0
            q = cp.zeros(self.n_voxels, cp.float32)
            for obj in self.nom_objs:
                d_i = d[self._nom_vox[id(obj)]].astype(cp.float64)
                f, g = objective_value_and_grad(
                    cp, obj.spec.obj_type, d_i, obj.d_ref, obj.spec.pct)
                f_u += obj.spec.penalty * f
                cp.add.at(q, self._nom_vox[id(obj)],
                          (obj.spec.penalty * g).astype(cp.float32))
            return rbe * (Dg.T @ q), f_u

        grad, f_tot = streamer.map_scenarios(pass1, w_g, None)

        if not self.vwwc_objs:
            return f_tot, grad

        # VWWC routing on the collected per-scenario doses.
        q_all = cp.zeros_like(store)
        f_vwwc = 0.0
        for obj in self.vwwc_objs:
            pos = self._vwwc_pos[id(obj)]
            d_scen = store[pos]  # (Nv, S) float64
            ix = cp.argmin(d_scen, axis=1) if obj.is_target \
                else cp.argmax(d_scen, axis=1)
            d_i = d_scen[cp.arange(d_scen.shape[0]), ix]
            f, g = objective_value_and_grad(cp, obj.spec.obj_type, d_i,
                                            obj.d_ref, obj.spec.pct)
            f_vwwc += obj.spec.penalty * f
            lin = pos * n_scen + ix
            cp.add.at(q_all.reshape(-1), lin, obj.spec.penalty * g)
        f_tot += f_vwwc

        union_cp = self.union_cp

        def pass2(Dg, u, x_g, _):
            col = q_all[:, u]
            if not bool(cp.any(col)):
                return zero_g, 0.0
            q = cp.zeros(self.n_voxels, cp.float32)
            q[union_cp] = col.astype(cp.float32)
            return rbe * (Dg.T @ q), 0.0

        grad2, _ = streamer.map_scenarios(pass2, w_g, None)
        return f_tot, grad + grad2
