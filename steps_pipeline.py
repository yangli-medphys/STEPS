"""STEPS single-patient planning pipeline.

Two-phase structure:

  Phase 1 (coarse problem, columns = CPAS active set, ~34k spots):
    Stage B  data assembly: dij_cache + fixed spot (x,y) + structure masks +
             baseline-aligned objectives + baseline sectors + CPAS active set
             (seeded by the baseline weights) + cached reduced 15-scenario
             matrices.
    Stage C1 time-weighted (beam, layer) group-LASSO FISTA: concentrates
             the spot weight into few energy layers per beam.
    Stage C2 SA discrete layer scheduling (multi-seed, baseline-E_best warm
             start, MU ladder calibrated so T_LSW lands in the target band).
             The delivery support is then expanded to ALL full-set spots of
             the scheduled (beam, layer) groups -- the CPAS active set keeps
             only ~20 spots per group, which is too sparse to polish a
             deliverable plan; the expansion restores the full per-layer
             spot grid.
  Phase 2 (delivery problem, columns = full spots of scheduled layers,
  ~5-9k spots, own reduced-matrix cache + GPU residency):
    Stage P  fixed-schedule support polish (pure objectives).
    (round 2 re-schedules from the polished weights and re-polishes)
    Stage D  MU < 0.02 spot cleanup + re-polish.
    Stage E  D95 = 54 normalization -> 15-scenario evaluation + delivery
             time + artifacts (w_final, metrics json, BDT json, DVH figure,
             baseline comparison).

Checkpointing: every stage writes optimization/ckpt_<stage>.npz and marks
logs/ledger.json; reruns resume at the first incomplete stage (or at
--from-stage). Reduced matrices are cached on disk keyed by the column-set
hash, so every distinct support gets its own reusable cache.

Run:  python steps_pipeline.py [--patient patient_01] [--from-stage B]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import io as sio
from scipy import sparse

from steps_config import (
    BDL_PATH, BASELINE_RESULT_ROOT, MU_ACTIVE_THRESHOLD as _CFG_MU_THRESH,
    N_CONTROL_POINTS, N_FRACTIONS, N_SCENARIOS, OAR_EVAL_ORDER,
    RESULT_ROOT, TOTAL_DOSE_GY, ensure_result_dirs, load_objective_specs,
    patient_cache_dir,
)

# Env override for the stage-D MU cleanup threshold (default 0.02 MU).
MU_ACTIVE_THRESHOLD = float(os.environ.get(
    "STL_MU_ACTIVE_THRESHOLD", _CFG_MU_THRESH))
from steps_objectives import (
    DoseObjective, load_structure_masks, pair_objectives,
)
from steps_solver import (
    TLObjectiveEvaluator, layer_time_weights, make_group_ids,
    solve_steps,
)
from steps_sector import get_sectors
from steps_layer_sched import (
    LayerState, SAParams, layer_contributions_from_dij, schedule_layers,
    schedule_layers_d95,
)
import steps_metrics as tl_metrics
import steps_bdt as tl_bdt
from steps_data_loader import (
    _csr_from_npy, build_index_mapping, load_aux, load_dij_fast,
)
from steps_active_set import select_active_set_cpas

# ---------------------------------------------------------------------------
# Knobs (env-overridable)
# ---------------------------------------------------------------------------
def _env_f(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _env_i(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


B1_CPAS = _env_i("STL_B1", 30000)
K_COVERAGE = _env_i("STL_CPAS_K", 8)
RESIDENT_BYTES = _env_f("STL_RESIDENT_BYTES", 45e9)
MAX_ITER_B = _env_i("STL_MAX_ITER_B", 40)
L1_LAM_B = _env_f("STL_L1_LAM_B", 0.0)
GROUP_LAM = _env_f("STL_GROUP_LAM", 2.0)
MAX_ITER_C1 = _env_i("STL_MAX_ITER_C1", 40)
# IRL1 (Candes et al. 2008) reweighting of the C1 group-LASSO prox: off by
# default; when on, C1 runs STL_IRL1_ROUNDS outer rounds with prox weights
# group_lam*tau_g/(STL_IRL1_EPS + ||x_g^(k-1)||). Objective reporting is
# unchanged (original group_lam*tau_g caliber).
IRL1 = os.environ.get("STL_IRL1", "0").lower() in ("1", "true", "yes")
IRL1_EPS = _env_f("STL_IRL1_EPS", 1e-6)
IRL1_ROUNDS = _env_i("STL_IRL1_ROUNDS", 3)
MAX_ITER_P = _env_i("STL_MAX_ITER_P", 800)
MAX_ITER_D = _env_i("STL_MAX_ITER_D", 400)
N_ROUNDS = _env_i("STL_N_ROUNDS", 2)
MAX_LAYERS_PER_CP = _env_i("STL_MAX_LAYERS_PER_CP", 2)
# Direction-aware scheduling (steps_dp_sched) when STL_SCHEDULER="dp";
# "tl" uses the generic SA scheduler (steps_layer_sched).
SCHEDULER = os.environ.get("STL_SCHEDULER", "tl")
MU_LADDER = [float(v) for v in
             os.environ.get("STL_MU_LADDER", "5,20,50,200,800,3000").split(",")]
TLSW_TARGET_BAND = (float(os.environ.get("STL_TLSW_LO", "45.0")),
                    float(os.environ.get("STL_TLSW_HI", "60.0")))
SA_LAM = _env_f("STL_SA_LAM", 0.995)
SA_RMAX = _env_i("STL_SA_RMAX", 8000)
SA_SEEDS = tuple(int(v) for v in os.environ.get("STL_SA_SEEDS", "42,7").split(","))
SA_BASELINE_INIT = os.environ.get("STL_SA_BASELINE_INIT", "1").lower() in ("1", "true", "yes")
# Schedule-selection mode. MU_TOPK>1 keeps the TOPK distinct schedules
# from the C2 SA sweep (best coverage loss within the T_LSW band), polishes
# each on its own support, and keeps the winner by nominal CTV HI (feasibility
# guard on D95). Objective and constraints are unchanged -- only the discrete
# schedule choice uses the polished plan quality instead of the coverage proxy.
MU_TOPK = _env_i("STL_MU_TOPK", 1)
# Coverage-loss guard: a selected schedule whose coverage proxy loss exceeds
# this (Gy of CTV mean dose unreachable on the schedule support) produces a
# clinically broken cold-tail plan. When tripped, fall back to the global minimum-loss schedule even
# if its T_LSW leaves the target band -- a slower deliverable plan beats an
# undeliverable one. Champion patients (~0.005 Gy) are unaffected.
COV_LOSS_MAX = _env_f("STL_COV_LOSS_MAX", 0.5)
# Adaptive C1 continuation (see main()): on by default; set
# STL_C1_CONT=0 for single-shot C1 behavior.
C1_CONT = os.environ.get("STL_C1_CONT", "1").lower() in ("1", "true", "yes")
C1_CONC_TARGET = _env_f("STL_C1_CONC_TARGET", 0.85)
CANDIDATE_CAP = os.environ.get("STL_CANDIDATE_CAP", "")
# Cumulative support. OFF: support = full-set spots of exactly the
# scheduled (beam, layer) pairs (thin, ~28 spots/layer with the 'ebest'
# candidate cap -- too thin to polish). ON: for each scheduled beam, support
# = ALL full-set spots whose energy is <= the highest scheduled layer energy
# in that beam -- the same deliverable-support convention the corrected
# SPArcAES baseline uses (~97 spots/layer, polishable) while the SA schedule
# (and thus T_LSW) is unchanged.
SUPPORT_CUM = os.environ.get("STL_SUPPORT_CUM", "0").lower() in (
    "1", "true", "yes")
# Schedule pick criterion within the T_LSW band. 'cov' (default):
# minimal coverage-proxy loss (first on ties). 'tlsw': minimal T_LSW
# (tie-break minimal coverage loss). When the proxy is flat
# (post-C1 x carries its CTV dose outside the capped candidate set), the
# 'cov' pick degenerates to the first in-band schedule -- a low-energy
# mu-warm path whose cumulative support cannot cover the CTV. 'tlsw' picks
# the cheapest deliverable schedule, i.e. the smooth baseline-E_best energy
# path.
SCHED_PICK = os.environ.get("STL_SCHED_PICK", "cov")
# pick='lossmax': minimize coverage loss subject to t_lsw_total <= TLSW_MAX
# (default 70 s) -- coverage has a price, and this pick pays it only when
# the loss demands it.
TLSW_MAX = _env_f("STL_TLSW_MAX", 70.0)
# Post-polish winner rule (SCHED_PICK='postw', MU_TOPK>1). The C1
# coverage proxy systematically OVERESTIMATES the real coverage loss of a
# cheap schedule (polish redistributes dose on the support), so 'lossmax'
# can overpay T_LSW on healthy patients. Instead: polish K candidates,
# evaluate each on the real 15-scenario plan, and among candidates whose
# worst-scenario D95 clears WIN_D95_MIN take the cheapest T_LSW (tie-break
# worst HI). WIN_D95_MIN defaults to the robust floor 0.95 * TOTAL_DOSE_GY.
WIN_D95_MIN = _env_f("STL_WIN_D95_MIN", 0.95 * TOTAL_DOSE_GY)
# Quality gates: among worst-D95-passing candidates, prefer the cheapest
# T_LSW whose NOMINAL plan is also non-inferior to the in-pipeline baseline
# (evaluated through the same code) on OAR near-max small-volume dose
# (D003cc), CTV CI and CTV HI. Tolerances are absolute (Gy / CI units / HI
# percentage points). If no candidate passes the gates, fall back to the
# post-polish rule (cheapest worst-D95-passing). 0 disables a gate.
WIN_OAR_TOL = _env_f("STL_WIN_OAR_TOL", 0.5)     # Gy on every OAR D003cc
WIN_CI_TOL = _env_f("STL_WIN_CI_TOL", 0.01)      # CI units
WIN_HI_TOL = _env_f("STL_WIN_HI_TOL", 2.0)       # HI percentage points
# E_best delivery envelope. Restrict the ENTIRE optimization (stage B
# onward) to spots whose energy is <= the baseline E_best of their CP -- the
# set deliverable at baseline switching time. Root-cause fix for cold-tail
# plans: C1 concentrates CTV dose on layers ABOVE the cheap schedule's
# reach, so any T_LSW-competitive schedule loses coverage. Within the
# envelope, concentrated dose is deliverable on a cheap path by
# construction.
EBEST_ENVELOPE = os.environ.get("STL_EBEST_ENVELOPE", "0").lower() in (
    "1", "true", "yes")
# Headroom ABOVE E_best (MeV) allowed in the envelope and in the
# 'ebest' candidate cap. The baseline covering plan fires
# spots up to ~+2..10 MeV above its own SA-selected E_best; the pure
# E_best structure may fail to cover the whole CTV. The energy-selection
# upward-jump limit (10 MeV) keeps the extended path deliverable.
EBEST_HEADROOM = _env_f("STL_EBEST_HEADROOM", 0.0)
# Round-1 polish warm start from the corrected baseline's final weights
# (same e_best-layer support) instead of w_star. On the
# 1-layer/CP e_best schedule the FISTA basin reached from w_star/C1 can be a
# cold-island plan (CTV D98 far below prescription, high HI); more
# iterations do not escape it. The baseline init starts inside the
# covering basin; our objective then improves from there.
BASELINE_X0 = os.environ.get("STL_X0_BASELINE", "0").lower() in (
    "1", "true", "yes")
# Honest BDT under cumulative support. Recompute T_LSW from the ACTUAL
# fired layer pattern of the final plan (inter-CP path on per-CP max fired
# energy + intra-CP switching between fired layers) instead of trusting the
# SA schedule value. Extra layers fired inside the envelope are deliverable
# but not free -- this counts them with the delivery-time model
# (steps_bdt).
BDT_ACTUAL = os.environ.get("STL_BDT_ACTUAL", "0").lower() in (
    "1", "true", "yes")
# Group-LASSO on (beam,layer) groups DURING the support polish. With the
# full-envelope support the unconstrained polish can scatter
# weight over dozens of layers per CP and the honest fired-pattern
# T_LSW explodes. A modest group penalty re-concentrates each CP
# onto few fired layers, keeping the cumulative-support coverage benefit.
GROUP_LAM_P = _env_f("STL_GROUP_LAM_P", 0.0)


def actual_pattern_t_lsw(ctx: Ctx, prob, x_sup: np.ndarray) -> float:
    """T_LSW (inter + intra) of the actually-fired (beam, layer) pattern."""
    from steps_layer_sched import LayerState, layer_schedule_cost
    act = np.asarray(x_sup) > 1e-8
    fb = prob.beam[act]
    fl = prob.layer[act]
    cands: List[np.ndarray] = []
    covs: List[np.ndarray] = []
    sels: List[Tuple[int, ...]] = []
    for b in range(1, N_CONTROL_POINTS + 1):
        mb = fb == b
        lys = np.unique(fl[mb]) if mb.any() else np.empty(0, np.int64)
        med = []
        for lyr in lys:
            mfull = (ctx.spots["beam"] == b) & (ctx.spots["layer"] == lyr)
            med.append(float(np.median(ctx.spots["energy"][mfull])))
        order = np.argsort(med)
        e = np.asarray(med, dtype=np.float64)[order]
        cands.append(e)
        covs.append(np.zeros(e.size))
        sels.append(tuple(range(e.size)))
    parts = layer_schedule_cost(LayerState(sels), cands, covs, ctx.sectors,
                                0.0, return_parts=True)
    if not np.isfinite(parts["cost"]):
        raise RuntimeError(
            f"fired pattern violates the intra-sector upward-jump limit "
            f"(dE > 10 MeV between adjacent CP max energies); plan is not "
            f"deliverable as fired")
    return float(parts["inter"] + parts["intra"])
COV_PROXY = os.environ.get("STL_COV_PROXY", "mean")  # 'mean' | 'd95'
# which solution the coverage proxy is evaluated on: 'current' (the stage's
# input x, post-C1) or 'B' (the dense stage-B solution -- avoids the
# chicken-and-egg bias of evaluating marginal layer value on the
# group-LASSO-concentrated x, where unused layers carry ~no dose and look
# worthless by construction)
COV_REF = os.environ.get("STL_COV_REF", "current")
LIP_CACHE = os.environ.get("STL_LIP_CACHE", "steps_lip_cache.json")
PATIENCE = _env_i("STL_PATIENCE", 10)

# Run tag: when set, all stage names and
# artifact suffixes are prefixed so variants share the ledger/result dirs
# without colliding.
TAG = os.environ.get("STL_TAG", "")


def S(stage: str) -> str:
    return f"{TAG}_{stage}" if TAG else stage

STAGE_ORDER = ["B", "C1_r1"]
for _r in range(1, 6):
    STAGE_ORDER += [f"C2_r{_r}", f"P_r{_r}"]
STAGE_ORDER += ["D", "E"]

BDT_ARC_MAX = 150.0
ROBUST_WORST_D95_MIN = 0.95 * TOTAL_DOSE_GY  # 51.3 Gy (0.95 * 54)

log = logging.getLogger("steps_pipeline")


# ---------------------------------------------------------------------------
# Logging / ledger
# ---------------------------------------------------------------------------
def setup_logging(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"pipeline_{stamp}.log"
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            "%H:%M:%S")
    fh = logging.FileHandler(str(path), encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.handlers.clear()
    log.addHandler(fh)
    log.addHandler(sh)
    return path


class Ledger:
    """Stage completion ledger (logs/ledger.json) for resume support."""

    def __init__(self, path: Path):
        self.path = path
        self.data: Dict = {"stages": {}}
        if path.exists():
            try:
                self.data = json.loads(path.read_text())
            except Exception:
                pass

    def done(self, stage: str) -> bool:
        return bool(self.data.get("stages", {}).get(stage, {}).get("done"))

    def mark(self, stage: str, **info):
        rec = {"done": True, "wall_time_s": info.pop("wall_time_s", None),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        rec.update(info)
        self.data.setdefault("stages", {})[stage] = rec
        self.path.write_text(json.dumps(self.data, indent=2, default=str))

    def get(self, stage: str) -> Dict:
        return self.data.get("stages", {}).get(stage, {})


# ---------------------------------------------------------------------------
# Stage A helpers
# ---------------------------------------------------------------------------
def load_spot_arrays(cache: Path) -> Dict[str, np.ndarray]:
    """Spot metadata; (x, y) comes from the spot_xy_iso.npy fix, never from
    the all-zero cache spot_y.npy."""
    xy_path = cache / "spot_xy_iso.npy"
    if not xy_path.exists():
        raise FileNotFoundError(
            f"{xy_path} missing. Extract x_iso_mm/y_iso_mm from the baseline's "
            f"stf_spots.mat first (cache spot_y.npy is all-zero).")
    xy = np.load(str(xy_path)).astype(np.float64)
    return {
        "beam": np.load(str(cache / "spot_beam_info.npy")).astype(np.int64),
        "ray": np.load(str(cache / "spot_ray_info.npy")).astype(np.int64),
        "layer": np.load(str(cache / "spot_energy_layer.npy")).astype(np.int64),
        "energy": np.load(str(cache / "spot_energies.npy")).astype(np.float64),
        "x_mm": xy[:, 0],
        "y_mm": xy[:, 1],
        "npm": np.load(str(cache / "num_particles_per_mu.npy")).astype(np.float64),
        "angles": np.load(str(cache / "gantry_angles.npy")).astype(np.float64),
    }


def load_baseline_w_star(patient: str) -> np.ndarray:
    """SPArcAES baseline fluence map on the FULL spot domain (zeros outside the
    E_best support).

    Since the 2026-09-29 Option-B rerun the authoritative baseline plan file is
    plan_w_star_15scen_ebest.mat: w_star lives on the kept (E_best) columns
    only, with `keep` the boolean column mask of the full dij domain (same
    domain and column order as the dij_cache spot tables)."""
    import h5py
    path = (BASELINE_RESULT_ROOT / patient / "optimization" /
            "plan_w_star_15scen_ebest.mat")
    with h5py.File(str(path), "r") as f:
        keep = np.asarray(f["keep"]).ravel().astype(bool)
        w_kept = np.asarray(f["w_star"]).ravel().astype(np.float64)
    w = np.zeros(keep.size, dtype=np.float64)
    w[keep] = w_kept
    return w


def _cols_hash(cols: np.ndarray) -> str:
    return hashlib.md5(np.asarray(cols, dtype=np.int64).tobytes()).hexdigest()[:10]


def load_or_build_reduced(cache: Path, cols: np.ndarray,
                          n_scenarios: int = N_SCENARIOS
                          ) -> Tuple[List[sparse.csr_matrix], Tuple[int, int]]:
    """15 scenario matrices restricted to the given columns, disk-cached as
    raw npy triplets (mmap on load), keyed by the column-set hash."""
    cols = np.asarray(cols, dtype=np.int64)
    rdir = cache / f"reduced_tl_{_cols_hash(cols)}"
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path = rdir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        shape = tuple(meta["shape"])
        if meta.get("n_scenarios") == n_scenarios:
            log.info(f"  reduced matrices: cache hit {rdir.name} "
                     f"(shape {shape})")
            stems = ["D"] + [f"robust_{u}" for u in range(1, n_scenarios)]
            return ([_csr_from_npy(stem, str(rdir), shape)
                     for stem in stems]), shape
    t0 = time.time()
    log.info(f"  reduced matrices: slicing 15 scenarios to {cols.size} "
             f"columns (one-time, cached to {rdir.name})")
    Ds = load_dij_fast(str(cache), n_scenarios=n_scenarios)
    shape_full = Ds[0].shape
    out: List[sparse.csr_matrix] = []
    for u, D in enumerate(Ds):
        ts = time.time()
        R = D[:, cols].tocsr().astype(np.float32, copy=False)
        stem = "D" if u == 0 else f"robust_{u}"
        np.save(str(rdir / f"{stem}_data.npy"), R.data)
        np.save(str(rdir / f"{stem}_indices.npy"), R.indices)
        np.save(str(rdir / f"{stem}_indptr.npy"), R.indptr)
        log.info(f"    scenario {u}: nnz {R.nnz/1e6:.0f}M, "
                 f"{time.time() - ts:.0f}s")
        out.append(R)
        del D, R
    shape = (shape_full[0], int(cols.size))
    meta_path.write_text(json.dumps(
        {"shape": list(shape), "n_scenarios": n_scenarios,
         "cols_hash": _cols_hash(cols)}))
    log.info(f"  reduced matrices done in {time.time() - t0:.0f}s; "
             f"total nnz {sum(int(D.nnz) for D in out)/1e9:.2f}e9 "
             f"(~{sum(int(D.nnz) for D in out) * 8 / 1e9:.1f} GB)")
    return out, shape


# ---------------------------------------------------------------------------
# Schedule <-> spot support mapping
# ---------------------------------------------------------------------------
def per_beam_layers(spot_beam: np.ndarray, spot_layer: np.ndarray,
                    spot_energy: np.ndarray, n_beams: int
                    ) -> List[np.ndarray]:
    """Per-beam energy layers sorted by ascending median energy (same order
    as layer_contributions_from_dij candidates)."""
    out: List[np.ndarray] = []
    for b in range(1, n_beams + 1):
        mb = spot_beam == b
        if not mb.any():
            out.append(np.empty(0, dtype=np.int64))
            continue
        layers = np.unique(spot_layer[mb])
        med = [float(np.median(spot_energy[mb & (spot_layer == lyr)]))
               for lyr in layers]
        out.append(layers[np.argsort(med)].astype(np.int64))
    return out


def scheduled_pairs(selected_indices: List[np.ndarray],
                    beam_layers: List[np.ndarray]) -> set:
    """Set of (beam 1-based, layer) pairs from SA selected indices."""
    keep = set()
    for b, sel in enumerate(selected_indices):
        if len(sel) == 0 or beam_layers[b].size == 0:
            continue
        for lyr in beam_layers[b][np.asarray(sel, dtype=np.int64)]:
            keep.add((b + 1, int(lyr)))
    return keep


def support_from_schedule(selected_indices: List[np.ndarray],
                          beam_layers: List[np.ndarray],
                          spot_beam: np.ndarray,
                          spot_layer: np.ndarray) -> np.ndarray:
    """Boolean spot mask: spot kept iff its (beam, layer) is scheduled."""
    keep_pairs = scheduled_pairs(selected_indices, beam_layers)
    key = spot_beam.astype(np.int64) * 100000 + spot_layer.astype(np.int64)
    keep_key = np.array([b * 100000 + l for b, l in keep_pairs],
                        dtype=np.int64)
    return np.isin(key, keep_key)


def cumulative_support_mask(selected_indices: List[np.ndarray],
                            candidates: List[np.ndarray],
                            spot_beam: np.ndarray,
                            spot_energy: np.ndarray) -> np.ndarray:
    """Boolean spot mask: spot kept iff its beam is scheduled AND its energy
    is <= the highest scheduled layer energy in that beam (cumulative layers,
    matching the baseline's deliverable-support convention)."""
    mask = np.zeros(spot_beam.size, dtype=bool)
    for b, sel in enumerate(selected_indices):
        sel = np.asarray(sel, dtype=np.int64)
        if sel.size == 0 or len(candidates[b]) == 0:
            continue
        e_max = float(np.max(np.asarray(candidates[b])[sel]))
        mask |= (spot_beam == b + 1) & (spot_energy <= e_max + 1e-6)
    return mask


def baseline_x0(patient: str, cols: np.ndarray) -> Tuple[np.ndarray, int]:
    """Corrected-baseline final weights mapped onto support columns
    (matching by global spot index). Returns (x0, n_hits)."""
    z = np.load(str(RESULT_ROOT / "baseline_corrected_baseline" / patient /
                    "logs" / "cb_x_final.npz"))
    sup = np.asarray(z["support_global"]).ravel()
    xb = np.asarray(z["x"]).ravel()
    pos = {int(g): i for i, g in enumerate(sup)}
    x0 = np.zeros(cols.size)
    hit = 0
    for j, g in enumerate(cols):
        i = pos.get(int(g))
        if i is not None:
            x0[j] = xb[i]
            hit += 1
    return x0, hit


def baseline_init_state(patient: str, candidates: List[np.ndarray]) -> LayerState:
    """SA start from the baseline's E_best (single layer per CP, nearest energy)."""
    path = BASELINE_RESULT_ROOT / patient / "delivery" / "sa_energy_selection.mat"
    e_best = sio.loadmat(str(path))["E_best"].ravel().astype(np.float64)
    sel: List[Tuple[int, ...]] = []
    for i, cand in enumerate(candidates):
        if len(cand) == 0:
            sel.append(())
            continue
        sel.append((int(np.argmin(np.abs(cand - e_best[i]))),))
    return LayerState(sel)


def baseline_schedule_support(patient: str, spots: Dict[str, np.ndarray]
                          ) -> Tuple[np.ndarray, float]:
    """Fallback: full-set spot columns of the baseline's SA schedule + T_LSW."""
    path = BASELINE_RESULT_ROOT / patient / "delivery" / "sa_energy_selection.mat"
    m = sio.loadmat(str(path))
    e_best = m["E_best"].ravel().astype(np.float64)
    beam_layers = per_beam_layers(spots["beam"], spots["layer"],
                                  spots["energy"], N_CONTROL_POINTS)
    sel_idx: List[np.ndarray] = []
    for b, layers in enumerate(beam_layers):
        if layers.size == 0:
            sel_idx.append(np.empty(0, dtype=np.int64))
            continue
        en = np.array([float(np.median(
            spots["energy"][(spots["beam"] == b + 1)
                            & (spots["layer"] == lyr)]))
            for lyr in layers])
        sel_idx.append(np.array([int(np.argmin(np.abs(en - e_best[b])))]))
    mask = support_from_schedule(sel_idx, beam_layers, spots["beam"],
                                 spots["layer"])
    t_lsw = tl_bdt.t_lsw_total_from_sa(e_best, spots["angles"])
    return np.where(mask)[0], t_lsw


def pick_schedule_mu(results: List[Tuple[float, object]],
                     band: Tuple[float, float]):
    """Pick (mu, schedule) with t_lsw_total inside band and minimal coverage
    loss; fall back to the smallest t_lsw_total when none is inside."""
    inside = [(mu, r) for mu, r in results
              if band[0] <= r.t_lsw_total <= band[1]]
    if inside:
        return min(inside, key=lambda t: t[1].coverage_loss)
    return min(results, key=lambda t: t[1].t_lsw_total)


def pick_schedule_postw(results: List[Tuple[float, object]], topk: int):
    """Candidate set for the post-polish winner rule: the `topk` CHEAPEST
    distinct schedules (T_LSW ascending, deduped) within TLSW_MAX -- spanning
    the cheap->expensive spectrum -- PLUS the global min-coverage-loss
    schedule (the coverage-buying option a degraded patient may need)."""
    feas = [t for t in results if t[1].t_lsw_total <= TLSW_MAX]
    pool = sorted(feas if feas else list(results),
                  key=lambda t: (t[1].t_lsw_total, t[1].coverage_loss))
    out, seen = [], set()
    for mu, r in pool:
        key = round(float(r.t_lsw_total), 3)
        if key in seen:
            continue
        seen.add(key)
        out.append((mu, r))
        if len(out) == topk:
            break
    lm_mu, lm_res = min(results, key=lambda t: (t[1].coverage_loss,
                                                t[1].t_lsw_total))
    if round(float(lm_res.t_lsw_total), 3) not in seen:
        out.append((lm_mu, lm_res))
    return out


def pick_schedule_topk(results: List[Tuple[float, object]],
                       band: Tuple[float, float], topk: int):
    """Up to `topk` DISTINCT schedules (deduped by rounded T_LSW/coverage
    loss) with the lowest coverage loss, preferring T_LSW inside the band.
    SCHED_PICK='postw': see pick_schedule_postw."""
    if SCHED_PICK == "postw":
        return pick_schedule_postw(results, topk)
    pool = [(mu, r) for mu, r in results
            if band[0] <= r.t_lsw_total <= band[1]]
    if not pool:
        pool = list(results)
    pool.sort(key=lambda t: t[1].coverage_loss)
    out, seen = [], set()
    for mu, r in pool:
        key = (round(float(r.t_lsw_total), 3), round(float(r.coverage_loss), 6))
        if key in seen:
            continue
        seen.add(key)
        out.append((mu, r))
        if len(out) == topk:
            break
    return out


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------
def scenario_doses_gpu(D_scenes: Sequence[sparse.csr_matrix],
                       w: np.ndarray) -> List[np.ndarray]:
    """Per-scenario physical total-plan doses on the GPU (one transient
    upload per scenario). w aligns with the columns of D_scenes."""
    import cupy as cp
    from cupyx.scipy import sparse as csp
    w_g = cp.asarray(np.asarray(w, dtype=np.float32))
    out: List[np.ndarray] = []
    for u, D in enumerate(D_scenes):
        gd = cp.asarray(D.data)
        gi = cp.asarray(D.indices)
        gp = cp.asarray(D.indptr)
        Dg = csp.csr_matrix((gd, gi, gp), shape=D.shape)
        d = Dg @ w_g
        out.append(cp.asnumpy(d).astype(np.float64))
        del gd, gi, gp, Dg, d
        cp.get_default_memory_pool().free_all_blocks()
    return out


def release_streamer_gpu(streamer):
    """Drop a streamer's resident GPU matrices (host/mmap data is kept)."""
    if streamer is not None and getattr(streamer, "_resident", None):
        import cupy as cp
        streamer._resident = None
        cp.get_default_memory_pool().free_all_blocks()
        log.info("  released resident GPU matrices of a previous problem")


def map_weights(x: np.ndarray, cols_from: np.ndarray,
                cols_to: np.ndarray) -> np.ndarray:
    """Remap weights between sorted global column-id sets (0 for new cols)."""
    cols_from = np.asarray(cols_from, dtype=np.int64)
    cols_to = np.asarray(cols_to, dtype=np.int64)
    pos = np.searchsorted(cols_from, cols_to)
    pos_c = np.clip(pos, 0, max(cols_from.size - 1, 0))
    hit = cols_from[pos_c] == cols_to
    out = np.zeros(cols_to.size, dtype=np.float64)
    out[hit] = np.asarray(x, dtype=np.float64)[pos_c[hit]]
    return out


# ---------------------------------------------------------------------------
# Metrics / delivery evaluation
# ---------------------------------------------------------------------------
def evaluate_plan(D_scenes: Sequence[sparse.csr_matrix], x_active: np.ndarray,
                  masks: Dict[str, np.ndarray], ctv_idx: np.ndarray,
                  voxel_vol_cc: float) -> Tuple[Dict, float, List[np.ndarray]]:
    """D95=54 normalization + full 15-scenario metrics.

    x_active: per-fraction weights (1e6-proton batches) aligned with the
    columns of D_scenes. Returns (metrics, norm_scale, doses)."""
    w_total_raw = N_FRACTIONS * np.asarray(x_active, dtype=np.float64)
    doses_raw = scenario_doses_gpu(D_scenes, w_total_raw)
    norm_scale = tl_metrics.compute_norm_scale(doses_raw[0], ctv_idx)
    doses = [d * norm_scale for d in doses_raw]
    oar_indices = {n: m for n, m in masks.items() if n in OAR_EVAL_ORDER}
    metrics = tl_metrics.evaluate_scenarios(doses, ctv_idx, oar_indices,
                                            voxel_vol_cc)
    return metrics, norm_scale, doses


def delivery_report(x_full_perfx: np.ndarray, spots: Dict[str, np.ndarray],
                    norm_scale: float, t_lsw_total: float) -> Dict:
    """BDT under both conventions (paper = spec, legacy = xlsx artifact)."""
    bdl = tl_bdt.load_bdl(str(BDL_PATH))
    mu = tl_bdt.compute_spot_mu(x_full_perfx, spots["energy"], norm_scale, bdl)
    out = {}
    for conv in ("paper", "legacy"):
        out[conv] = tl_bdt.compute_bdt(
            spots["beam"], spots["ray"], spots["energy"],
            spots["x_mm"], spots["y_mm"], mu, t_lsw_total=t_lsw_total,
            convention=conv)
    return out


def save_dvh_figure(doses: List[np.ndarray], ctv_idx: np.ndarray,
                    baseline_doses: Optional[List[np.ndarray]],
                    fig_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    grid = np.linspace(0, 66, 400)

    def dvh(d):
        s = np.sort(d)
        return 100.0 * (1.0 - np.searchsorted(s, grid) / s.size)

    for label, ds, color in (("STEPS", doses, "tab:blue"),
                             ("baseline", baseline_doses, "tab:orange")):
        if ds is None:
            continue
        v = np.stack([dvh(d[ctv_idx]) for d in ds])
        ax.plot(grid, v[0], color=color, lw=2, label=f"{label} nominal")
        ax.fill_between(grid, v.min(axis=0), v.max(axis=0), color=color,
                        alpha=0.2, label=f"{label} 15-scenario band")
    ax.axvline(TOTAL_DOSE_GY, color="k", ls=":", lw=1)
    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("CTV volume (%)")
    ax.set_title("CTV DVH: STEPS vs baseline")
    ax.set_xlim(40, 62)
    ax.set_ylim(0, 102)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(fig_path), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline contexts
# ---------------------------------------------------------------------------
class Ctx:
    """Phase-1 (coarse) problem + shared data."""
    patient: str
    dirs: Dict[str, Path]
    cache: Path
    spots: Dict[str, np.ndarray]
    masks: Dict[str, np.ndarray]
    objectives: List[DoseObjective]
    sectors: np.ndarray
    active: np.ndarray
    D_red: List[sparse.csr_matrix]
    n_voxels: int
    streamer: object
    evaluator: TLObjectiveEvaluator
    w_star: np.ndarray
    voxel_vol_cc: float = 0.027

    a_beam: np.ndarray
    a_layer: np.ndarray
    a_energy: np.ndarray
    group_id: np.ndarray
    group_tau: np.ndarray
    beam_layers: List[np.ndarray]


class ProbCtx:
    """Phase-2 (delivery-support) problem."""
    def __init__(self, cols: np.ndarray, D: List[sparse.csr_matrix],
                 streamer, spots: Dict[str, np.ndarray]):
        self.cols = cols
        self.D = D
        self.streamer = streamer
        self.n_spots = int(cols.size)
        self.beam = spots["beam"][cols]
        self.layer = spots["layer"][cols]
        self.energy = spots["energy"][cols]


def stage_a(patient: str, dirs: Dict[str, Path], light: bool = False) -> Ctx:
    """Stage A. light=True loads only what the SPArcAES baseline evaluation
    needs (no CPAS, no reduced matrices, no streamer)."""
    t0 = time.time()
    ctx = Ctx()
    ctx.patient = patient
    ctx.dirs = dirs
    ctx.cache = patient_cache_dir(patient)

    log.info("=== Stage A: data assembly ===")
    ctx.spots = load_spot_arrays(ctx.cache)
    log.info(f"  spots: {ctx.spots['beam'].size} "
             f"(x,y from spot_xy_iso.npy fix: "
             f"x [{ctx.spots['x_mm'].min():.1f}, {ctx.spots['x_mm'].max():.1f}], "
             f"y [{ctx.spots['y_mm'].min():.1f}, {ctx.spots['y_mm'].max():.1f}] mm; "
             f"NOTE: cache spot_y.npy is all-zero, NOT used)")

    ctx.masks = load_structure_masks(ctx.cache / "structure_masks.npz")
    specs = load_objective_specs()
    ctx.objectives = pair_objectives(specs, ctx.masks)
    skipped = [s.structure for s in specs
               if all(o.spec.structure != s.structure
                      for o in ctx.objectives)]
    log.info(f"  objectives: {len(ctx.objectives)}/{len(specs)} paired "
             f"(skipped missing structures: {skipped})")

    sec = get_sectors(patient)
    ctx.sectors = sec.labels
    log.info(f"  sectors: source={sec.source}, k={sec.k}, "
             f"sizes={np.bincount(sec.labels).tolist()}")

    ctx.w_star = load_baseline_w_star(patient)
    with open(str(ctx.cache / "robust_meta.json")) as f:
        shape_full = tuple(json.load(f)["shape"])
    ctx.n_voxels = shape_full[0]
    if light:
        log.info(f"  stage A (light) done in {time.time() - t0:.0f}s")
        return ctx

    aux = load_aux(str(ctx.cache / "main_data.npz"))
    idx = build_index_mapping(str(ctx.cache))

    ck_active = dirs["optimization"] / "ckpt_active_set.npy"
    if ck_active.exists():
        ctx.active = np.load(str(ck_active))
        log.info(f"  CPAS active set: loaded checkpoint ({ctx.active.size} spots)")
    else:
        D_nom = _csr_from_npy("D", str(ctx.cache), shape_full)
        ctx.active = select_active_set_cpas(
            ctx.w_star, D_nom, aux, idx, B1=B1_CPAS, k=K_COVERAGE,
            protect_endpoints=True, verbose=True)
        np.save(str(ck_active), ctx.active)
    ctx.active = np.sort(ctx.active)
    if EBEST_ENVELOPE:
        eb = sio.loadmat(str(BASELINE_RESULT_ROOT / patient / "delivery" /
                             "sa_energy_selection.mat"))[
            "E_best"].ravel().astype(np.float64)
        env = ctx.spots["energy"] <= (eb[ctx.spots["beam"] - 1]
                                      + EBEST_HEADROOM + 1e-6)
        n_before = ctx.active.size
        ctx.active = ctx.active[env[ctx.active]]
        log.info(f"  e_best envelope: active {n_before} -> "
                 f"{ctx.active.size} spots (STL_EBEST_ENVELOPE=1)")
    log.info(f"  active set: {ctx.active.size} spots "
             f"({100 * ctx.active.size / ctx.spots['beam'].size:.1f}% of full)")

    ctx.D_red, shape = load_or_build_reduced(ctx.cache, ctx.active)
    tot_bytes = sum(int(D.nnz) for D in ctx.D_red) * 8
    log.info(f"  phase-1 matrices: {tot_bytes / 1e9:.1f} GB on-GPU payload; "
             f"resident_bytes={RESIDENT_BYTES / 1e9:.0f} GB -> "
             f"{'RESIDENT' if tot_bytes < RESIDENT_BYTES else 'STREAMING'} mode")

    from steps_gpu_fista import ScenarioStreamer
    ctx.streamer = ScenarioStreamer(ctx.D_red, resident_bytes=RESIDENT_BYTES,
                                    verbose=False)
    ctx.evaluator = TLObjectiveEvaluator(ctx.objectives, ctx.n_voxels,
                                         len(ctx.D_red), nominal_index=0)

    ctx.a_beam = ctx.spots["beam"][ctx.active]
    ctx.a_layer = ctx.spots["layer"][ctx.active]
    ctx.a_energy = ctx.spots["energy"][ctx.active]
    ctx.group_id, _ = make_group_ids(ctx.a_beam, ctx.a_layer)
    ctx.group_tau = layer_time_weights(ctx.group_id, ctx.a_beam, ctx.a_layer,
                                       ctx.a_energy)
    ctx.beam_layers = per_beam_layers(ctx.a_beam, ctx.a_layer, ctx.a_energy,
                                      N_CONTROL_POINTS)
    log.info(f"  groups (beam,layer): {ctx.group_id.max() + 1}; "
             f"stage A done in {time.time() - t0:.0f}s")
    return ctx


def build_support_problem(ctx: Ctx, support_global: np.ndarray) -> ProbCtx:
    """Phase-2 problem on the full-set spots of the scheduled layers."""
    cols = np.sort(np.asarray(support_global, dtype=np.int64))
    D_sup, shape = load_or_build_reduced(ctx.cache, cols)
    tot_bytes = sum(int(D.nnz) for D in D_sup) * 8
    log.info(f"  support problem: {cols.size} spots, "
             f"{tot_bytes / 1e9:.1f} GB payload -> "
             f"{'RESIDENT' if tot_bytes < RESIDENT_BYTES else 'STREAMING'}")
    from steps_gpu_fista import ScenarioStreamer
    streamer = ScenarioStreamer(D_sup, resident_bytes=RESIDENT_BYTES,
                                verbose=False)
    return ProbCtx(cols, D_sup, streamer, ctx.spots)


# ---------------------------------------------------------------------------
# FISTA stage runner with checkpointing
# ---------------------------------------------------------------------------
def run_fista_stage(ledger: Ledger, dirs: Dict[str, Path], stage: str,
                    streamer, evaluator: TLObjectiveEvaluator, n_spots: int,
                    x0: np.ndarray, max_iter: int,
                    group_id: Optional[np.ndarray] = None,
                    group_tau: Optional[np.ndarray] = None,
                    group_lam: float = 0.0, l1_lam: float = 0.0,
                    x_upper: Optional[np.ndarray] = None,
                    irl1: bool = False, irl1_eps: float = 1e-6,
                    irl1_rounds: int = 3) -> np.ndarray:
    ck = dirs["optimization"] / f"ckpt_{stage}.npz"
    if ledger.done(stage) and ck.exists():
        x = np.load(str(ck))["x"]
        log.info(f"--- Stage {stage}: checkpoint hit, skipping "
                 f"(nnz={int((x > 1e-8).sum())})")
        return x
    log.info(f"--- Stage {stage}: FISTA max_iter={max_iter} "
             f"group_lam={group_lam:g} l1_lam={l1_lam:g} "
             f"pinned={int((x_upper == 0).sum()) if x_upper is not None else 0}"
             + (f" IRL1(on, eps={irl1_eps:g}, rounds={irl1_rounds})"
                if irl1 else ""))
    t0 = time.time()

    def ckpt_cb(it, best_x, info):
        np.savez(str(dirs["optimization"] / f"fista_progress_{stage}.npz"),
                 x=best_x, iter=it, F_best=info.get("F_best", np.nan))

    try:
        x, info = solve_steps(
            streamer, evaluator, n_spots,
            group_id=group_id if group_lam > 0 else None,
            group_tau=group_tau if group_lam > 0 else None,
            group_lam=group_lam, l1_lam=l1_lam, x_upper=x_upper, x0=x0,
            max_iter=max_iter, tol=1e-7, patience=PATIENCE,
            lip_cache_path=LIP_CACHE, obj_eval_interval=1,
            checkpoint_callback=ckpt_cb, checkpoint_interval=10, verbose=True,
            irl1=irl1, irl1_eps=irl1_eps, irl1_rounds=irl1_rounds)
    except RuntimeError as exc:
        # Belt-and-suspenders: fall back to the latest progress checkpoint
        # (best-so-far iterate) rather than aborting the whole pipeline.
        prog = dirs["optimization"] / f"fista_progress_{stage}.npz"
        if not prog.exists():
            raise
        z = np.load(str(prog))
        x = z["x"]
        log.warning(f"    stage {stage}: solver aborted ({exc}); "
                    f"falling back to progress checkpoint at iter "
                    f"{int(z['iter'])} (F_best={float(z['F_best']):.4e})")
        np.savez(str(ck), x=x)
        ledger.mark(stage, wall_time_s=time.time() - t0,
                    n_iter=int(z["iter"]), F_best=float(z["F_best"]),
                    nnz=int((x > 1e-8).sum()), solver_aborted=True)
        return x
    np.savez(str(ck), x=x)
    hist = info["history"]
    ledger.mark(stage, wall_time_s=time.time() - t0,
                n_iter=info["n_iter"], F_best=info["F_best"],
                nnz=int((x > 1e-8).sum()),
                group_nnz=hist[-1].get("group_nnz", 0) if hist else 0,
                group_lam=group_lam)
    log.info(f"    stage {stage}: {info['n_iter']} iters, "
             f"F {hist[0]['F']:.4e} -> {info['F_best']:.4e}, "
             f"nnz {int((x > 1e-8).sum())}, "
             f"wall {time.time() - t0:.0f}s")
    return x


# ---------------------------------------------------------------------------
# Stage C2: SA layer scheduling with mu calibration
# ---------------------------------------------------------------------------
def run_scheduling(ctx: Ctx, ledger: Ledger, stage: str, x: np.ndarray,
                   topk: int = 1):
    """SA layer schedule. With topk==1 returns (support_global, t_lsw_total,
    report). With topk>1 returns a list of up to `topk` distinct
    (support_global, t_lsw_total) candidates polished later by the caller."""
    ck = ctx.dirs["optimization"] / f"ckpt_{stage}.npz"
    if topk > 1:
        cand_files = [ctx.dirs["optimization"] / f"ckpt_{stage}_cand{k}.npz"
                      for k in range(topk)]
        if all(f.exists() for f in cand_files):
            cands = []
            for f in cand_files:
                z = np.load(str(f), allow_pickle=True)
                cands.append((z["support_global"], float(z["t_lsw_total"])))
            log.info(f"--- Stage {stage}: checkpoint hit "
                     f"({len(cands)} candidates)")
            return cands
    elif ledger.done(stage) and ck.exists():
        z = np.load(str(ck), allow_pickle=True)
        log.info(f"--- Stage {stage}: checkpoint hit")
        return z["support_global"], float(z["t_lsw_total"]), ledger.get(stage)
    log.info(f"--- Stage {stage}: SA layer scheduling "
             f"(max {MAX_LAYERS_PER_CP} layers/CP, seeds {SA_SEEDS}, "
             f"baseline_init={SA_BASELINE_INIT}, "
             f"T_LSW target {TLSW_TARGET_BAND[0]:.0f}-{TLSW_TARGET_BAND[1]:.0f} s)")
    t0 = time.time()
    ctv = ctx.masks["CTV"]
    x_contrib = x
    if COV_REF == "B":
        ck_b = ctx.dirs["optimization"] / "ckpt_B.npz"
        if ck_b.exists():
            x_contrib = np.load(str(ck_b))["x"]
            log.info("    coverage proxy evaluated on the dense stage-B "
                     "solution (STL_COV_REF=B)")
    candidates, layer_mu, layer_cov = layer_contributions_from_dij(
        ctx.D_red[0], ctv, x_contrib, ctx.a_beam, ctx.a_layer, ctx.a_energy,
        N_CONTROL_POINTS,
        spot_mu_scale=1e6 / ctx.spots["npm"][ctx.active])
    # layer ids per CP in the SAME order as candidates (ascending median
    # energy); capping must filter this list in lockstep (bug fix: v2/v6
    # capped only the energy/MU lists, misaligning selected_indices ->
    # (beam, layer) mapping downstream).
    cand_layers = [bl.copy() for bl in ctx.beam_layers]
    if CANDIDATE_CAP == "ebest":
        # Cap per-CP candidate energies at the baseline's E_best: any added second
        # layer then lies BELOW the CP max energy, so the inter-CP energy
        # path (and its T_LSW) stays on the smooth baseline sequence and each
        # extra layer only costs its intra-CP switching time (~0.5-1 s).
        e_best = sio.loadmat(
            str(BASELINE_RESULT_ROOT / ctx.patient / "delivery" /
                "sa_energy_selection.mat"))["E_best"].ravel().astype(np.float64)
        n_before = [len(c) for c in candidates]
        for i in range(len(candidates)):
            if len(candidates[i]) == 0:
                continue
            keep = candidates[i] <= e_best[i] + EBEST_HEADROOM + 1e-6
            if not keep.any():
                keep[int(np.argmin(np.abs(candidates[i] - e_best[i])))] = True
            candidates[i] = candidates[i][keep]
            layer_mu[i] = layer_mu[i][keep]
            layer_cov[i] = layer_cov[i][keep]
            cand_layers[i] = cand_layers[i][keep]
        log.info(f"    candidate cap 'ebest': median candidates/CP "
                 f"{int(np.median(n_before))} -> "
                 f"{int(np.median([len(c) for c in candidates]))}")
    for i in range(len(candidates)):
        assert len(cand_layers[i]) == len(candidates[i])
    n_cand = [len(c) for c in candidates]
    log.info(f"    candidates/CP: median {int(np.median(n_cand))}, "
             f"range {min(n_cand)}..{max(n_cand)}; "
             f"CTV mean dose/fx {sum(c.sum() for c in layer_cov):.3f} Gy")

    d95_eval = None
    if COV_PROXY == "d95":
        from steps_layer_sched import (
            D95CoverageEvaluator, candidate_dose_vectors)
        tv0 = time.time()
        cand_vecs = candidate_dose_vectors(ctx.D_red, ctv, x_contrib,
                                           ctx.a_beam, ctx.a_layer,
                                           cand_layers)
        d95_eval = D95CoverageEvaluator(cand_vecs)
        log.info(f"    coverage proxy: worst-D95 over 15 scenarios "
                 f"(d95_ref {d95_eval.d95_ref:.4f} Gy/fx, "
                 f"vectors in {time.time() - tv0:.0f}s)")
    else:
        log.info("    coverage proxy: CTV mean dose (scalar)")

    inits: List[Tuple[str, Optional[LayerState]]] = [("mu-warm", None)]
    if SA_BASELINE_INIT:
        inits.append(("baseline-ebest", baseline_init_state(ctx.patient, candidates)))

    results = []
    for mu in MU_LADDER:
        for init_name, init_state in inits:
            for seed in SA_SEEDS:
                if SCHEDULER == "dp":
                    # Direction-aware physics (descending CPs,
                    # no layer cap, empty CPs allowed)
                    from steps_dp_sched import schedule_layers_dp
                    res = schedule_layers_dp(
                        candidates, layer_mu, d95_eval, ctx.sectors, mu=mu,
                        sa=SAParams(lam=SA_LAM, r_max=SA_RMAX, seed=seed),
                        init_state=init_state)
                elif d95_eval is not None:
                    res = schedule_layers_d95(
                        candidates, layer_mu, d95_eval, ctx.sectors,
                        max_layers_per_cp=MAX_LAYERS_PER_CP, mu=mu,
                        sa=SAParams(lam=SA_LAM, r_max=SA_RMAX, seed=seed),
                        init_state=init_state)
                else:
                    res = schedule_layers(
                        candidates, layer_mu, layer_cov, ctx.sectors,
                        max_layers_per_cp=MAX_LAYERS_PER_CP, mu=mu,
                        sa=SAParams(lam=SA_LAM, r_max=SA_RMAX, seed=seed),
                        init_state=init_state)
                tag = f"mu={mu:7.0f} {init_name:10s} seed={seed}"
                hist = np.bincount(res.report["layers_per_cp"],
                                   minlength=MAX_LAYERS_PER_CP + 1)[1:]
                log.info(f"    {tag}: T_LSW {res.t_lsw_total:6.2f} s | "
                         f"ELST {res.elst:6.2f} | intra {res.intra_cp_time:5.2f} "
                         f"| cov {res.coverage_loss:7.4f} Gy | L/CP {hist}")
                results.append((mu, res))
    # Never select an infeasible schedule (intra-sector upward-jump
    # violation, cost=inf): its truncated coverage_loss can make
    # lossmax pick degenerate min-T_LSW states whose support cannot carry
    # the C1 dose (the polished plan collapses to a hot island). Excluded
    # from every pick
    # mode; fall back to the full pool only if NOTHING was feasible.
    feas = [(mu, r) for mu, r in results if np.isfinite(r.cost)]
    n_infeas = len(results) - len(feas)
    if n_infeas:
        log.warning(f"    {n_infeas}/{len(results)} SA results INFEASIBLE "
                    f"(intra-sector upward-jump violation); excluded from "
                    f"schedule selection")
    pool_all = feas if feas else list(results)
    results = pool_all
    if topk > 1:
        picks = pick_schedule_topk(results, TLSW_TARGET_BAND, topk)
        cands = []
        for k, (mu_k, res_k) in enumerate(picks):
            mask_k = support_from_schedule(res_k.selected_indices, cand_layers,
                                           ctx.spots["beam"],
                                           ctx.spots["layer"])
            if SUPPORT_CUM:
                mask_k |= cumulative_support_mask(
                    res_k.selected_indices, candidates, ctx.spots["beam"],
                    ctx.spots["energy"])
            sup_k = np.where(mask_k)[0]
            np.savez(str(ctx.dirs["optimization"] /
                         f"ckpt_{stage}_cand{k}.npz"),
                     support_global=sup_k, t_lsw_total=res_k.t_lsw_total,
                     mu=mu_k)
            hist = np.bincount(res_k.report["layers_per_cp"],
                               minlength=MAX_LAYERS_PER_CP + 1)[1:]
            log.info(f"    candidate {k}: mu={mu_k:g} "
                     f"T_LSW {res_k.t_lsw_total:.2f} s "
                     f"cov {res_k.coverage_loss:.4f} Gy "
                     f"support {sup_k.size} L/CP {hist}")
            cands.append((sup_k, float(res_k.t_lsw_total)))
        ledger.mark(stage, wall_time_s=time.time() - t0,
                    n_candidates=len(cands), topk=topk)
        return cands
    if SCHED_PICK == "tlsw":
        in_band = [(mu, r) for mu, r in results
                   if TLSW_TARGET_BAND[0] <= r.t_lsw_total
                   <= TLSW_TARGET_BAND[1]]
        pool = in_band if in_band else results
        mu_sel, res = min(pool, key=lambda t: (t[1].t_lsw_total,
                                               t[1].coverage_loss))
    elif SCHED_PICK == "lossmax":
        feas = [(mu, r) for mu, r in results if r.t_lsw_total <= TLSW_MAX]
        pool = feas if feas else results
        mu_sel, res = min(pool, key=lambda t: (t[1].coverage_loss,
                                               t[1].t_lsw_total))
    else:
        mu_sel, res = pick_schedule_mu(results, TLSW_TARGET_BAND)
    if res.coverage_loss > COV_LOSS_MAX:
        alt_mu, alt_res = min(results, key=lambda t: t[1].coverage_loss)
        log.warning(f"    coverage guard TRIPPED: in-band pick loss "
                    f"{res.coverage_loss:.3f} Gy > {COV_LOSS_MAX:g} Gy; "
                    f"falling back to global min-loss schedule mu={alt_mu:g} "
                    f"(T_LSW {alt_res.t_lsw_total:.2f} s, loss "
                    f"{alt_res.coverage_loss:.3f} Gy)")
        mu_sel, res = alt_mu, alt_res
    log.info(f"    selected mu={mu_sel:g}: T_LSW_total {res.t_lsw_total:.2f} s, "
             f"coverage loss {res.coverage_loss:.4f} Gy, "
             f"layers/CP {res.report['layers_per_cp'].count(1)}x1 "
             f"+ {res.report['layers_per_cp'].count(2)}x2, "
             f"ELST {res.elst:.2f} s, intra {res.intra_cp_time:.2f} s")

    # support = ALL full-set spots of the scheduled (beam, layer) groups
    mask_full = support_from_schedule(res.selected_indices, cand_layers,
                                      ctx.spots["beam"], ctx.spots["layer"])
    if SUPPORT_CUM:
        mask_cum = cumulative_support_mask(res.selected_indices, candidates,
                                           ctx.spots["beam"],
                                           ctx.spots["energy"])
        if EBEST_ENVELOPE:
            # restrict to the CPAS active set: spots outside it were never
            # part of the phase-1 problem (and the active-set reduced
            # matrices are already cached -> instant support problem).
            act_mask = np.zeros(mask_cum.size, dtype=bool)
            act_mask[ctx.active] = True
            mask_cum &= act_mask
        log.info(f"    cumulative support: {int(mask_cum.sum())} spots "
                 f"(thin-schedule support was {int(mask_full.sum())})")
        mask_full = mask_cum
    support_global = np.where(mask_full)[0]
    n_layers = len(scheduled_pairs(res.selected_indices, cand_layers))
    log.info(f"    schedule support: {support_global.size} full-set spots "
             f"over {n_layers} layers "
             f"(~{support_global.size / max(n_layers, 1):.0f} spots/layer)")
    np.savez(str(ck), support_global=support_global,
             t_lsw_total=res.t_lsw_total, mu=mu_sel)
    ledger.mark(stage, wall_time_s=time.time() - t0, mu=mu_sel,
                t_lsw_total=res.t_lsw_total, elst=res.elst,
                intra_cp_time=res.intra_cp_time,
                coverage_loss=res.coverage_loss,
                n_support=int(support_global.size), n_layers=n_layers,
                layers_per_cp=res.report["layers_per_cp"])
    return support_global, res.t_lsw_total, ledger.get(stage)


# ---------------------------------------------------------------------------
# Stage E: evaluation + artifacts
# ---------------------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return o


def run_evaluation(ctx: Ctx, prob: ProbCtx, ledger: Ledger, x: np.ndarray,
                   t_lsw_total: float, baseline_doses=None,
                   tag: str = "") -> Dict:
    log.info(f"=== Stage E{tag}: normalization + 15-scenario metrics + BDT ===")
    t0 = time.time()
    ctv = ctx.masks["CTV"]
    metrics, norm_scale, doses = evaluate_plan(
        prob.D, x, ctx.masks, ctv, ctx.voxel_vol_cc)
    log.info(f"  normScale = {norm_scale:.4f}")

    x_full = np.zeros(ctx.spots["beam"].size)
    x_full[prob.cols] = x
    bdt = delivery_report(x_full, ctx.spots, norm_scale, t_lsw_total)
    p = bdt["paper"]
    log.info(f"  BDT (paper): T_LSW {p['T_LSW']:.2f} + T_SSW {p['T_SSW']:.2f} "
             f"+ T_SDT {p['T_SDT']:.2f} + T_gantry {p['T_gantry']:.2f} "
             f"= T_BDT_arc {p['T_BDT_arc']:.2f} s "
             f"(fixed {p['T_BDT_fixed']:.2f} s, n_active {p['n_active']}, "
             f"MU {p['total_MU']:.1f})")
    log.info(f"  BDT (legacy convention): T_BDT_arc "
             f"{bdt['legacy']['T_BDT_arc']:.2f} s")

    ctv_stats = metrics["CTV"]["stats"]
    for m in ("D95", "D98", "Dmean", "HI", "CI", "V95", "V107"):
        s = ctv_stats[m]
        log.info(f"  CTV {m:7s}: nominal {s['nominal']:8.3f}  worst "
                 f"{s['worst']:8.3f}  band {s['bandwidth']:.3f}")
    log.info(f"  CTV AUC-RVH {metrics['CTV']['AUC']:.4f} Gy; "
             f"robust_cov_met={metrics['CTV']['robust_cov_met']}")
    for k, name in enumerate(metrics["OAR"]["names"]):
        dm = metrics["OAR"]["stats"]["Dmean"]["worst"][k]
        dx = metrics["OAR"]["stats"]["Dmax"]["worst"][k]
        log.info(f"  OAR {name:15s}: Dmean worst {dm:7.3f}  Dmax worst {dx:7.3f}")

    # Non-finite metrics must FAIL the gate, not pass it (
    # 2026-09-21: zero-dose plan produced normScale=inf; "inf >= 51.3"
    # evaluated PASS).
    gate_bdt = (np.isfinite(p["T_BDT_arc"])
              and p["T_BDT_arc"] <= BDT_ARC_MAX)
    gate_d95 = (np.isfinite(ctv_stats["D95"]["worst"])
              and ctv_stats["D95"]["worst"] >= ROBUST_WORST_D95_MIN)
    log.info(f"  gates: BDT_arc {p['T_BDT_arc']:.2f} <= {BDT_ARC_MAX:.0f} "
             f"-> {'PASS' if gate_bdt else 'FAIL'}; "
             f"worst D95 {ctv_stats['D95']['worst']:.3f} >= "
             f"{ROBUST_WORST_D95_MIN:.2f} -> {'PASS' if gate_d95 else 'FAIL'}")

    suffix = tag.replace(" ", "_").replace("(", "").replace(")", "")
    np.savez(str(ctx.dirs["optimization"] / f"w_final{suffix}.npz"),
             x_support=x, support_global=prob.cols, norm_scale=norm_scale,
             w_final_full=x_full * N_FRACTIONS * norm_scale)
    (ctx.dirs["metrics"] / f"metrics_15scen{suffix}.json").write_text(
        json.dumps(_jsonable(metrics), indent=1))
    (ctx.dirs["delivery"] / f"bdt{suffix}.json").write_text(
        json.dumps(_jsonable(bdt), indent=1))
    save_dvh_figure(doses, ctv, baseline_doses,
                    ctx.dirs["figures"] / f"dvh_ctv{suffix}.png")
    ledger.mark(f"E{suffix}", wall_time_s=time.time() - t0,
                norm_scale=norm_scale,
                bdt_arc_paper=p["T_BDT_arc"],
                worst_d95=ctv_stats["D95"]["worst"],
                gate_bdt=bool(gate_bdt), gate_d95=bool(gate_d95))
    return {"metrics": metrics, "bdt": bdt, "norm_scale": norm_scale,
            "doses": doses, "quality_gates": bool(gate_bdt and gate_d95)}


# ---------------------------------------------------------------------------
# SPArcAES baseline through the same evaluation path (validation + comparison)
# ---------------------------------------------------------------------------
def evaluate_baseline_baseline(ctx: Ctx, n_scenarios: int = N_SCENARIOS) -> Dict:
    log.info("=== SPArcAES baseline through the STEPS eval path ===")
    t0 = time.time()
    ctv = ctx.masks["CTV"]
    Ds = load_dij_fast(str(ctx.cache), n_scenarios=n_scenarios)
    metrics, norm_scale, doses = evaluate_plan(
        Ds, ctx.w_star, ctx.masks, ctv, ctx.voxel_vol_cc)
    sa = sio.loadmat(str(BASELINE_RESULT_ROOT / ctx.patient / "delivery" /
                         "sa_energy_selection.mat"))
    e_best = sa["E_best"].ravel().astype(np.float64)
    t_lsw = tl_bdt.t_lsw_total_from_sa(e_best, ctx.spots["angles"])
    bdt = delivery_report(ctx.w_star, ctx.spots, norm_scale, t_lsw)
    s95 = metrics["CTV"]["stats"]["D95"]
    log.info(f"  baseline: normScale {norm_scale:.4f} (stored 1.0885), "
             f"worst D95 {s95['worst']:.3f} Gy, "
             f"BDT_arc paper {bdt['paper']['T_BDT_arc']:.2f} s "
             f"(stored 139.04), legacy {bdt['legacy']['T_BDT_arc']:.2f} s "
             f"(xlsx 143.68)")
    log.info(f"  baseline eval took {time.time() - t0:.0f}s")
    out = {"metrics": metrics, "bdt": bdt, "norm_scale": norm_scale}
    (ctx.dirs["metrics"] / "baseline_baseline_metrics.json").write_text(
        json.dumps(_jsonable(out), indent=1))
    out["doses"] = doses
    return out


def print_comparison(ours: Dict, baseline: Dict) -> str:
    """Side-by-side table (same eval code for both)."""
    om, gm = ours["metrics"], baseline["metrics"]
    lines = ["", "=== STEPS vs baseline (same-patient, same eval code) ===",
             f"{'metric':28s} {'baseline':>10s} {'STEPS':>10s}"]
    for m in ("D95", "D98", "Dmean", "HI", "CI", "V95", "R50"):
        for stat in ("nominal", "worst"):
            g = gm["CTV"]["stats"][m][stat]
            o = om["CTV"]["stats"][m][stat]
            lines.append(f"CTV {m:6s} {stat:8s}      {g:10.3f} {o:10.3f}")
    lines.append(f"{'CTV AUC-RVH (Gy)':28s} {gm['CTV']['AUC']:10.4f} "
                 f"{om['CTV']['AUC']:10.4f}")
    for conv in ("paper", "legacy"):
        g = baseline["bdt"][conv]["T_BDT_arc"]
        o = ours["bdt"][conv]["T_BDT_arc"]
        lines.append(f"BDT_arc ({conv:6s})           {g:10.2f} {o:10.2f}")
    for stat_key, label in (("Dmean", "Dmean worst"), ("Dmax", "Dmax worst")):
        for k, name in enumerate(gm["OAR"]["names"]):
            g = gm["OAR"]["stats"][stat_key]["worst"][k]
            o = om["OAR"]["stats"][stat_key]["worst"][k]
            lines.append(f"OAR {name:15s} {label:11s} {g:8.3f}   {o:8.3f}")
    text = "\n".join(lines)
    log.info(text)
    return text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="patient_02")
    ap.add_argument("--from-stage", default=None,
                    help="force recompute from this stage onward")
    ap.add_argument("--eval-baseline-only", action="store_true")
    ap.add_argument("--fallback-baseline-schedule", action="store_true",
                    help="skip C1/C2; use the baseline's SA schedule + our polish")
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--skip-baseline-eval", action="store_true",
                    help="reuse metrics/baseline_baseline_metrics.json instead "
                         "of re-evaluating baseline (variant sweeps)")
    args = ap.parse_args()

    dirs = ensure_result_dirs(args.patient)
    log_path = setup_logging(dirs["logs"])
    ledger = Ledger(dirs["logs"] / "ledger.json")
    log.info(f"STEPS pipeline: patient={args.patient}, log={log_path}")
    log.info(f"knobs: B1={B1_CPAS} k={K_COVERAGE} iterB={MAX_ITER_B} "
             f"group_lam={GROUP_LAM:g} iterC1={MAX_ITER_C1} "
             f"IRL1({'on' if IRL1 else 'off'}, eps={IRL1_EPS:g}, "
             f"rounds={IRL1_ROUNDS}) "
             f"iterP={MAX_ITER_P} rounds={args.rounds} "
             f"max_layers/CP={MAX_LAYERS_PER_CP} mu_ladder={MU_LADDER} "
             f"sa(lam={SA_LAM}, rmax={SA_RMAX}, seeds={SA_SEEDS}, "
             f"baseline_init={SA_BASELINE_INIT}) mu_topk={MU_TOPK} "
             f"resident={RESIDENT_BYTES / 1e9:.0f}GB")
    if args.from_stage:
        if args.from_stage in STAGE_ORDER:
            cut = STAGE_ORDER.index(args.from_stage)
            for st in STAGE_ORDER[cut:]:
                ledger.data.get("stages", {}).pop(S(st), None)
            ledger.path.write_text(json.dumps(ledger.data, indent=2,
                                              default=str))
            log.info(f"--from-stage {args.from_stage}: invalidated "
                     f"{[S(st) for st in STAGE_ORDER[cut:]]}")

    t_start = time.time()
    ctx = stage_a(args.patient, dirs, light=args.eval_baseline_only)

    if args.skip_baseline_eval:
        cached = json.loads(
            (dirs["metrics"] / "baseline_baseline_metrics.json").read_text())
        baseline = {"metrics": cached["metrics"], "bdt": cached["bdt"],
                "norm_scale": cached["norm_scale"], "doses": None}
        log.info("SPArcAES baseline: loaded cached "
                 "baseline_baseline_metrics.json (--skip-baseline-eval)")
    else:
        baseline = evaluate_baseline_baseline(ctx)

    if args.eval_baseline_only:
        log.info("--eval-baseline-only: done")
        return

    # ---- Stage B (phase 1; tagged when the e_best envelope changes the
    # active set, so an old-envelope checkpoint is never reused) ----
    stage_b = S("B") if EBEST_ENVELOPE else "B"
    x = run_fista_stage(ledger, dirs, stage_b, ctx.streamer, ctx.evaluator,
                        ctx.active.size, x0=ctx.w_star[ctx.active],
                        max_iter=MAX_ITER_B, l1_lam=L1_LAM_B)

    prob: Optional[ProbCtx] = None
    t_lsw_total = 0.0
    x_sup = None

    if args.fallback_baseline_schedule:
        log.info("--- Fallback: baseline SA schedule + our VWWC polish ---")
        support_global, t_lsw_total = baseline_schedule_support(args.patient,
                                                            ctx.spots)
        log.info(f"  baseline schedule support: {support_global.size} spots, "
                 f"T_LSW {t_lsw_total:.2f} s")
        prob = build_support_problem(ctx, support_global)
        release_streamer_gpu(ctx.streamer)
        x0 = map_weights(x, ctx.active, prob.cols)
        x_sup = run_fista_stage(ledger, dirs, S("P_r1"), prob.streamer,
                                ctx.evaluator, prob.n_spots, x0=x0,
                                max_iter=MAX_ITER_P)
        ledger.data["stages"].setdefault(S("C2_r1"), {})
        ledger.mark(S("C2_r1"), t_lsw_total=t_lsw_total,
                    n_support=int(support_global.size), fallback=True)
    else:
        skip_round1 = False
        if MU_TOPK > 1:
            ck_sel = dirs["optimization"] / f"ckpt_{S('P_r1')}.npz"
            ck_c2 = dirs["optimization"] / f"ckpt_{S('C2_r1')}.npz"
            if (ledger.done(S("P_r1_sel")) and ck_sel.exists()
                    and ck_c2.exists()):
                z = np.load(str(ck_c2), allow_pickle=True)
                support_global = z["support_global"]
                t_lsw_total = float(z["t_lsw_total"])
                prob = build_support_problem(ctx, support_global)
                release_streamer_gpu(ctx.streamer)
                x_sup = np.load(str(ck_sel))["x"]
                x = map_weights(x_sup, prob.cols, ctx.active)
                skip_round1 = True
                log.info("--- round-1 selection checkpoint hit "
                         f"(winner support {support_global.size} spots, "
                         f"T_LSW {t_lsw_total:.2f} s); skipping round 1")
        for r in range(1, args.rounds + 1):
            if r == 1 and skip_round1:
                continue
            if r == 1:
                # ---- Stage C1: group-LASSO layer concentration ----
                log.info(f"  C1 IRL1 reweighting: {'ON' if IRL1 else 'off'} "
                         f"(STL_IRL1={os.environ.get('STL_IRL1', '0')}, "
                         f"eps={IRL1_EPS:g}, rounds={IRL1_ROUNDS})")
                # Adaptive C1: group-LASSO continuation with
                # concentration feedback. A single (lam, iters) pair may not
                # concentrate every patient (CTV dose can
                # stay spread over many layers/CP, so every schedule loses
                # CTV coverage, producing a broken cold-tail plan).
                # Warm-restart
                # C1 with geometrically growing lam until the per-CP
                # top-layer CTV-mass fraction reaches the target (or the
                # schedule is exhausted).
                lam_sched = ([float(v) for v in os.environ.get(
                    "STL_C1_LAM_SCHED", "2,8,32,128").split(",")]
                    if C1_CONT else [GROUP_LAM])
                # Reference CTV mean dose of the entering solution
                # (B/w_star). A continuation rung whose group-LASSO
                # annihilates the dose blinds the coverage proxy (all-zero
                # layer_cov -> SA minimises pure T_LSW), and the polish
                # then cannot rebuild coverage on a 1-layer/CP support.
                from steps_layer_sched import (
                    layer_contributions_from_dij as _lcd)
                _, _, _lc0 = _lcd(ctx.D_red[0], ctx.masks["CTV"], x,
                                  ctx.a_beam, ctx.a_layer, ctx.a_energy,
                                  N_CONTROL_POINTS,
                                  spot_mu_scale=1e6 /
                                  ctx.spots["npm"][ctx.active])
                dose_ref = float(sum(float(c.sum()) for c in _lc0))
                C1_DOSE_FLOOR = _env_f("STL_C1_DOSE_FLOOR", 0.5)
                log.info(f"    C1 dose guard: reference CTV mean dose/fx "
                         f"{dose_ref:.3f} Gy (floor x{C1_DOSE_FLOOR:g})")
                for k_lam, lam_k in enumerate(lam_sched):
                    final_round = (k_lam == len(lam_sched) - 1) or not C1_CONT
                    stage_k = S("C1_r1") if final_round else \
                        S(f"C1_r1_try{k_lam}")
                    x_prev = x
                    x = run_fista_stage(ledger, dirs, stage_k, ctx.streamer,
                                        ctx.evaluator, ctx.active.size,
                                        x0=x, max_iter=MAX_ITER_C1,
                                        group_id=ctx.group_id,
                                        group_tau=ctx.group_tau,
                                        group_lam=lam_k,
                                        irl1=IRL1, irl1_eps=IRL1_EPS,
                                        irl1_rounds=IRL1_ROUNDS)
                    x_contrib = x
                    if COV_REF == "B":
                        ck_b = dirs["optimization"] / "ckpt_B.npz"
                        if ck_b.exists():
                            x_contrib = np.load(str(ck_b))["x"]
                    from steps_layer_sched import (
                        layer_contributions_from_dij)
                    _, _, lc = layer_contributions_from_dij(
                        ctx.D_red[0], ctx.masks["CTV"], x_contrib,
                        ctx.a_beam, ctx.a_layer, ctx.a_energy,
                        N_CONTROL_POINTS,
                        spot_mu_scale=1e6 / ctx.spots["npm"][ctx.active])
                    dose_k = float(sum(float(c.sum()) for c in lc))
                    if dose_ref > 1e-9 and \
                            dose_k < C1_DOSE_FLOOR * dose_ref:
                        log.warning(
                            f"    C1 dose guard TRIPPED at lam={lam_k:g}: "
                            f"CTV mean dose/fx {dose_k:.4f} < "
                            f"{C1_DOSE_FLOOR:g}x{dose_ref:.3f}; reverting "
                            f"to the previous rung's solution")
                        x = x_prev
                        np.savez(str(dirs["optimization"] /
                                     f"ckpt_{S('C1_r1')}.npz"), x=x)
                        ledger.mark(S("C1_r1"), continued_from=stage_k,
                                    lam=lam_k, dose_guard=True,
                                    dose=dose_k, dose_ref=dose_ref)
                        break
                    if final_round:
                        break
                    fr = [float(c.max() / c.sum()) for c in lc
                          if float(c.sum()) > 1e-9]
                    med = float(np.median(fr)) if fr else 0.0
                    log.info(f"    C1 continuation try{k_lam} "
                             f"(lam={lam_k:g}): median per-CP top-layer "
                             f"CTV-mass fraction {med:.3f} "
                             f"(target {C1_CONC_TARGET:g}); CTV mean dose "
                             f"{dose_k:.3f} Gy/fx")
                    if med >= C1_CONC_TARGET:
                        log.info(f"    C1 continuation converged at "
                                 f"lam={lam_k:g}")
                        np.savez(str(dirs["optimization"] /
                                     f"ckpt_{S('C1_r1')}.npz"), x=x)
                        ledger.mark(S("C1_r1"), continued_from=stage_k,
                                    lam=lam_k, conc=med)
                        break

            if r == 1 and MU_TOPK > 1:
                # ---- polish TOPK distinct schedules, pick winner
                # Quality-gated winner. Baseline reference = the baseline
                # baseline evaluated through this same eval path (in scope
                # as `baseline`); candidates must be nominally non-inferior on
                # OAR D003cc / CTV CI / CTV HI within tolerances, else they
                # drop a tier (fallback = post-polish rule).
                gm = baseline["metrics"]
                base_ci = float(gm["CTV"]["stats"]["CI"]["nominal"])
                base_hi = float(gm["CTV"]["stats"]["HI"]["nominal"])
                base_oar = {}
                for _i, _nm in enumerate(gm["OAR"]["names"]):
                    base_oar[_nm] = float(
                        gm["OAR"]["stats"]["D003cc"]["nominal"][_i])

                def _oar_d003cc(met, name):
                    o = met["OAR"]
                    if name not in o["names"]:
                        return None
                    return float(o["stats"]["D003cc"]["nominal"][
                        o["names"].index(name)])

                cands = run_scheduling(ctx, ledger, S("C2_r1"), x,
                                       topk=MU_TOPK)
                postw = SCHED_PICK == "postw"
                best = None
                for k, (sup_k, t_k) in enumerate(cands):
                    prob_k = build_support_problem(ctx, sup_k)
                    if k == 0:
                        release_streamer_gpu(ctx.streamer)
                    x_k = run_fista_stage(ledger, dirs,
                                          S(f"P_r1_cand{k}"),
                                          prob_k.streamer, ctx.evaluator,
                                          prob_k.n_spots,
                                          x0=ctx.w_star[prob_k.cols],
                                          max_iter=MAX_ITER_P)
                    if postw:
                        # Judge the POLISHED plan on the real 15-scenario
                        # robustness, not the C1 proxy. Winner = cheapest
                        # T_LSW among worst-D95-passing candidates.
                        # Candidates nominally worse than the baseline
                        # on OAR D003cc / CTV CI / CTV HI (beyond tolerance)
                        # drop a tier, so a slightly pricier schedule is
                        # chosen when the cheap one regresses quality.
                        met_k, _, _ = evaluate_plan(
                            prob_k.D, x_k, ctx.masks, ctx.masks["CTV"],
                            ctx.voxel_vol_cc)
                        wd95 = float(
                            met_k["CTV"]["stats"]["D95"]["worst"])
                        hi_w = float(
                            met_k["CTV"]["stats"]["HI"]["worst"])
                        ok = wd95 >= WIN_D95_MIN
                        ci_n = float(met_k["CTV"]["stats"]["CI"]["nominal"])
                        hi_n = float(met_k["CTV"]["stats"]["HI"]["nominal"])
                        viol = []
                        gate_ok = True
                        if ci_n < base_ci - WIN_CI_TOL:
                            gate_ok = False
                            viol.append(f"CI {ci_n:.4f}<"
                                        f"{base_ci - WIN_CI_TOL:.4f}")
                        if hi_n > base_hi + WIN_HI_TOL:
                            gate_ok = False
                            viol.append(f"HI {hi_n:.1f}>"
                                        f"{base_hi + WIN_HI_TOL:.1f}")
                        if WIN_OAR_TOL > 0:
                            for nm, bv in base_oar.items():
                                v = _oar_d003cc(met_k, nm)
                                if v is not None and v > bv + WIN_OAR_TOL:
                                    gate_ok = False
                                    viol.append(f"{nm} D003cc {v:.2f}>"
                                                f"{bv + WIN_OAR_TOL:.2f}")
                        if ok and gate_ok:
                            key = (0, round(t_k, 3), hi_w)
                        elif ok:
                            key = (1, round(t_k, 3), hi_w)
                        else:
                            key = (2, -wd95, round(t_k, 3))
                        log.info(f"    candidate {k}: T_LSW {t_k:.2f} s | "
                                 f"worst D95 {wd95:.2f} Gy "
                                 f"(floor {WIN_D95_MIN:.1f}) | "
                                 f"worst HI {hi_w:.2f} | "
                                 f"nom CI {ci_n:.4f} HI {hi_n:.1f} | "
                                 f"{'PASS' if ok and gate_ok else ('D95-ONLY' if ok else 'FAIL')}"
                                 + (f" | gate viol: {', '.join(viol)}"
                                    if viol else ""))
                    else:
                        d0 = scenario_doses_gpu(prob_k.D[:1], x_k)[0]
                        ctv = ctx.masks["CTV"]
                        srt = np.sort(d0[ctv])
                        n = srt.size
                        d2 = srt[tl_metrics.idx_metric(n, 0.98)]
                        d98 = srt[tl_metrics.idx_metric(n, 0.02)]
                        d95 = srt[tl_metrics.idx_norm_d95(n)]
                        # d0 is PER-FRACTION dose: scale the guards to Gy/fx.
                        d_presc_fx = TOTAL_DOSE_GY / N_FRACTIONS
                        hi = 100.0 * (d2 - d98) / d_presc_fx
                        feasible = d95 >= 0.98 * d_presc_fx
                        key = hi if feasible else hi + 1e3
                        log.info(f"    candidate {k}: nominal CTV HI "
                                 f"{hi:.2f} D95 {d95:.2f} "
                                 f"{'feasible' if feasible else 'INFEASIBLE'}")
                    if best is None or key < best[0]:
                        if best is not None:
                            release_streamer_gpu(best[3].streamer)
                        best = (key, sup_k, t_k, prob_k, x_k)
                    else:
                        release_streamer_gpu(prob_k.streamer)
                _, support_global, t_lsw_total, prob, x_sup = best
                # Optional manual candidate override for degenerate-tier
                # picks (if no candidate passed all
                # gates and the cheapest-tier rule selected a degenerate
                # schedule; STL_FORCE_CAND forces the k-th candidate).
                force_k = int(os.environ.get("STL_FORCE_CAND", "-1"))
                if force_k >= 0:
                    log.warning(f"  STL_FORCE_CAND={force_k}: overriding "
                                f"candidate selection")
                    release_streamer_gpu(prob.streamer)
                    sup_k, t_k = cands[force_k]
                    prob = build_support_problem(ctx, sup_k)
                    x_sup = run_fista_stage(
                        ledger, dirs, S(f"P_r1_cand{force_k}"),
                        prob.streamer, ctx.evaluator, prob.n_spots,
                        x0=ctx.w_star[prob.cols], max_iter=MAX_ITER_P)
                    support_global = sup_k
                    t_lsw_total = float(t_k)
                np.savez(str(dirs["optimization"] /
                             f"ckpt_{S('C2_r1')}.npz"),
                         support_global=support_global,
                         t_lsw_total=t_lsw_total)
                np.savez(str(dirs["optimization"] / f"ckpt_{S('P_r1')}.npz"),
                         x=x_sup)
                ledger.mark(S("C2_r1"), n_support=int(support_global.size),
                            t_lsw_total=t_lsw_total, topk_selected=MU_TOPK,
                            winner=("postw" if postw else "topk"))
                win_crit = (float(best[0][1]) if postw
                            else float(best[0]))
                ledger.mark(S("P_r1_sel"), winner_crit=win_crit)
                log.info(f"  {'postw' if postw else 'topk'}: selected candidate "
                         f"crit {win_crit:.2f}, "
                         f"T_LSW {t_lsw_total:.2f} s, "
                         f"support {support_global.size}")
                x = map_weights(x_sup, prob.cols, ctx.active)
                continue
            # ---- Stage C2: SA scheduling -> full-layer support ----
            support_global, t_lsw_total, _ = run_scheduling(
                ctx, ledger, S(f"C2_r{r}"), x)
            if prob is not None:
                release_streamer_gpu(prob.streamer)
            prob = build_support_problem(ctx, support_global)
            if r == 1:
                release_streamer_gpu(ctx.streamer)
            # ---- Stage P: support polish ----
            # Round-1 warm start: the baseline's w_star on the support (the C1
            # solution carries ~no weight on the scheduled layers; the warm
            # start only accelerates convergence to the same minimizer of
            # our objective on our schedule support).
            x0 = map_weights(x, ctx.active, prob.cols)
            if r == 1:
                x0 = ctx.w_star[prob.cols]
                if BASELINE_X0:
                    xb, hit = baseline_x0(args.patient, prob.cols)
                    log.info(f"  round-1 warm start: corrected-baseline "
                             f"x_final ({hit}/{prob.cols.size} support spots "
                             f"covered, nnz {int((xb > 1e-8).sum())})")
                    x0 = xb
            gp_id = gp_tau = None
            if GROUP_LAM_P > 0:
                gp_id, _ = make_group_ids(prob.beam, prob.layer)
                gp_tau = layer_time_weights(gp_id, prob.beam, prob.layer,
                                            prob.energy)
            x_sup = run_fista_stage(ledger, dirs, S(f"P_r{r}"), prob.streamer,
                                    ctx.evaluator, prob.n_spots, x0=x0,
                                    max_iter=MAX_ITER_P, group_id=gp_id,
                                    group_tau=gp_tau, group_lam=GROUP_LAM_P)
            x = map_weights(x_sup, prob.cols, ctx.active)

    # ---- Stage D: MU cleanup + re-polish (on the delivery problem) ----
    ck_d = dirs["optimization"] / f"ckpt_{S('D')}.npz"
    if ledger.done(S("D")) and ck_d.exists():
        x_sup = np.load(str(ck_d))["x"]
        log.info("--- Stage D: checkpoint hit")
    else:
        log.info("--- Stage D: MU<0.02 cleanup + re-polish ---")
        d_perfx = scenario_doses_gpu(prob.D[:1], x_sup)[0]
        ctv = ctx.masks["CTV"]
        d95_perfx = np.sort(d_perfx[ctv])[tl_metrics.idx_norm_d95(ctv.size)]
        ns_est = (TOTAL_DOSE_GY / N_FRACTIONS) / d95_perfx
        bdl = tl_bdt.load_bdl(str(BDL_PATH))
        mu = tl_bdt.compute_spot_mu(x_sup, prob.energy, ns_est, bdl)
        dead = mu < MU_ACTIVE_THRESHOLD
        log.info(f"  cleanup: {int(dead.sum())}/{int((x_sup > 0).sum())} "
                 f"nonzero spots below MU {MU_ACTIVE_THRESHOLD}; "
                 f"normScale est {ns_est:.4f}")
        x_upper = np.full(prob.n_spots, np.inf)
        x_upper[dead] = 0.0
        gp_id = gp_tau = None
        if GROUP_LAM_P > 0:
            gp_id, _ = make_group_ids(prob.beam, prob.layer)
            gp_tau = layer_time_weights(gp_id, prob.beam, prob.layer,
                                        prob.energy)
        x_sup = run_fista_stage(ledger, dirs, S("D"), prob.streamer,
                                ctx.evaluator, prob.n_spots, x0=x_sup,
                                max_iter=MAX_ITER_D, x_upper=x_upper,
                                group_id=gp_id, group_tau=gp_tau,
                                group_lam=GROUP_LAM_P)

    # ---- Stage E ----
    if BDT_ACTUAL:
        try:
            t_act = actual_pattern_t_lsw(ctx, prob, x_sup)
            log.info(f"  actual fired-pattern T_LSW {t_act:.2f} s "
                     f"(schedule value {t_lsw_total:.2f} s)")
            if t_act > 0:
                t_lsw_total = t_act
        except RuntimeError as exc:
            log.warning(f"  STL_BDT_ACTUAL: {exc}; keeping schedule T_LSW")
    ours = run_evaluation(ctx, prob, ledger, x_sup, t_lsw_total,
                          baseline_doses=baseline["doses"],
                          tag=f"_{TAG}" if TAG else "")
    cmp_text = print_comparison(ours, baseline)
    (dirs["metrics"] / f"comparison_vs_baseline{'_' + TAG if TAG else ''}.txt"
     ).write_text(cmp_text)

    log.info(f"=== pipeline done in {(time.time() - t_start) / 60:.1f} min; "
             f"quality gates {'ACHIEVED' if ours['quality_gates'] else 'NOT achieved'} ===")


if __name__ == "__main__":
    main()
