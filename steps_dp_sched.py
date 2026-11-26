"""STEPS direction-aware, physics-faithful energy-layer scheduling.

Implements the direction-dependent timing model and GTR4 machine
physics:

  P1  within a CP, energy layers are delivered in DESCENDING order
      (entry = highest layer, exit = lowest layer);
  P2  downward jumps have NO magnitude limit;
  P3  empty CPs are allowed (the beam simply does not fire);
  P4  the 10 MeV intra-sector upward-jump HARD guard is REMOVED: large
      upward jumps are priced (steeply) by the v2 polynomial instead;
  P5  gantry rotation time is OUT of scope (BDT_fixed convention).

Direction-dependent switching time:
  ascending (dE >= 0): t = poly(dE)  (steps_bdt.POLY_T)
  descending (dE < 0): t = 0.008358 * E_prev - 0.01771   (linear in the
      energy being LEFT)

Schedule cost:
  C(s) = sum over adjacent NON-EMPTY CP pairs  t_switch(exit_b -> entry_b')
       + sum_b  sum over consecutive layers    (0.008358 * e_{j+1} - 0.01771)
       + mu * worst-D95 coverage loss
  exit_b = min energy of s_b, entry_b = max energy of s_b (P1).
  Sector-boundary reset rule unchanged (transitions across sector borders
  are free, mirroring the baseline convention).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from steps_bdt import POLY_T
from steps_layer_sched import (D95CoverageEvaluator, LayerState,
                                   SAParams)

log_sched = logging.getLogger("steps_dp_sched")

DESC_A, DESC_B = 0.008358, 0.01771   # v2 descending branch coefficients


def t_ascend(de: float) -> float:
    """v2 ascending branch: polynomial of the (non-negative) energy gap."""
    return float(np.polyval(POLY_T, de))


def t_descend(e_prev: float) -> float:
    """v2 descending branch: linear in the energy being left."""
    return DESC_A * e_prev - DESC_B


def t_v2(e_prev: float, e_cur: float) -> float:
    de = e_cur - e_prev
    return t_ascend(de) if de >= 0 else t_descend(e_prev)


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------
def dp_schedule_cost(state: LayerState, candidates: List[np.ndarray],
                     d95_eval: D95CoverageEvaluator, sectors: np.ndarray,
                     mu: float, reset_at_sector_boundary: bool = True,
                     return_parts: bool = False):
    """Schedule cost (see module docstring). No infeasibility."""
    n_cp = len(candidates)
    sectors = np.asarray(sectors).ravel()
    inter = 0.0
    intra = 0.0
    prev_exit: Optional[float] = None
    prev_sec: Optional[int] = None
    n_up_gt10 = 0          # diagnostic: >10 MeV upward entry jumps
    max_up = 0.0

    for i in range(n_cp):
        sel = state.sel[i]
        if len(sel) == 0:
            continue
        es = np.sort(np.asarray(candidates[i], dtype=np.float64)[list(sel)])
        # intra-CP: descending delivery (P1): each step leaves e_{j+1}
        for j in range(es.size - 1):
            intra += t_descend(es[j + 1])
        # inter-CP: exit_b (e_min) -> entry_{b'} (e_max of next non-empty CP)
        sec_i = int(sectors[i]) if sectors.size else 0
        entry_i = float(es[-1])
        if prev_exit is not None and not (
                reset_at_sector_boundary and sec_i != prev_sec):
            de = entry_i - prev_exit
            if de > 10.0:
                n_up_gt10 += 1
                max_up = max(max_up, de)
            inter += t_v2(prev_exit, entry_i)
        prev_exit = float(es[0])
        prev_sec = sec_i

    cov = d95_eval.coverage_loss(state)
    cost = inter + intra + mu * cov
    if return_parts:
        return {"cost": cost, "inter": inter, "intra": intra,
                "coverage_loss": cov, "n_up_gt10": n_up_gt10,
                "max_up_mev": max_up}
    return cost


# ---------------------------------------------------------------------------
# SA machinery (moves allow empty CPs; no layer cap)
# ---------------------------------------------------------------------------
def _neighbour_dp(state: LayerState, candidates: List[np.ndarray],
                  rng: np.random.Generator) -> Optional[LayerState]:
    n_cp = len(candidates)
    movable = [i for i in range(n_cp) if len(candidates[i]) >= 1]
    if not movable:
        return None
    i = int(movable[rng.integers(len(movable))])
    n_cand = len(candidates[i])
    sel = list(state.sel[i])
    unsel = [j for j in range(n_cand) if j not in sel]

    actions = []
    if sel and unsel:
        actions.append("swap")
    if unsel:
        actions.append("add")
    if len(sel) > 1:
        actions.append("drop")
    if sel:
        actions.append("drop_all")      # P3: beam does not fire
    if not sel and unsel:
        actions.append("restore")       # revive an empty CP (random layer)
    if not actions:
        return None
    act = actions[rng.integers(len(actions))]

    new_sel = list(sel)
    if act == "swap":
        new_sel.pop(int(rng.integers(len(new_sel))))
        new_sel.append(unsel[int(rng.integers(len(unsel)))])
    elif act in ("add", "restore"):
        new_sel.append(unsel[int(rng.integers(len(unsel)))])
    elif act == "drop":
        new_sel.pop(int(rng.integers(len(new_sel))))
    else:  # drop_all
        new_sel = []
    trial = state.copy()
    trial.sel[i] = tuple(sorted(new_sel))
    return trial


def dp_warm_start(candidates: List[np.ndarray],
                  layer_mu: List[np.ndarray],
                  topk: int = 2,
                  mu_threshold: float = 0.0) -> LayerState:
    """Top-`topk` layers by MU per CP (informational start; no cap)."""
    sel: List[Tuple[int, ...]] = []
    for cand, mu in zip(candidates, layer_mu):
        if len(cand) == 0:
            sel.append(())
            continue
        order = np.argsort(-np.asarray(mu, dtype=np.float64))
        keep = [int(j) for j in order[:topk] if mu[j] > mu_threshold]
        if not keep:
            keep = [int(order[0])]
        sel.append(tuple(sorted(keep)))
    return LayerState(sel)


def schedule_layers_dp(candidates: List[np.ndarray],
                       layer_mu: List[np.ndarray],
                       d95_eval: D95CoverageEvaluator,
                       sectors: np.ndarray,
                       mu: float = 1.0,
                       reset_at_sector_boundary: bool = True,
                       sa: Optional[SAParams] = None,
                       init_state: Optional[LayerState] = None
                       ) -> "DPScheduleResult":
    """SA over the STEPS state space (subset + possibly empty CPs)."""
    sa = sa or SAParams()

    def cost_of(st: LayerState) -> float:
        return float(dp_schedule_cost(st, candidates, d95_eval, sectors,
                                      mu, reset_at_sector_boundary))

    state = init_state if init_state is not None else dp_warm_start(
        candidates, layer_mu)
    f_curr = cost_of(state)
    rng = np.random.default_rng(sa.seed)
    best, f_best = state.copy(), f_curr
    temp = sa.w0
    traj: List[float] = []
    r = 0
    while r < sa.r_max and temp >= sa.w_end:
        trial = _neighbour_dp(state, candidates, rng)
        if trial is not None:
            f_new = cost_of(trial)
            df = f_new - f_curr
            if df < 0 or rng.random() <= np.exp(-df / temp):
                state, f_curr = trial, f_new
                if f_curr < f_best:
                    best, f_best = state.copy(), f_curr
        traj.append(f_curr)
        temp *= sa.lam
        r += 1

    parts = dp_schedule_cost(best, candidates, d95_eval, sectors, mu,
                             reset_at_sector_boundary, return_parts=True)
    # v2 Eq. A2-style delivered-path total (no sector reset)
    n_cp = len(candidates)
    t_total = 0.0
    prev_exit: Optional[float] = None
    sel_idx = [np.asarray(s, dtype=np.int64) for s in best.sel]
    sel_en = [np.sort(np.asarray(candidates[i], dtype=np.float64)[sel_idx[i]])
              if len(sel_idx[i]) else np.empty(0) for i in range(n_cp)]
    for i in range(n_cp):
        if sel_en[i].size == 0:
            continue
        for j in range(sel_en[i].size - 1):
            t_total += t_descend(sel_en[i][j + 1])
        if prev_exit is not None:
            t_total += t_v2(prev_exit, float(sel_en[i][-1]))
        prev_exit = float(sel_en[i][0])

    report = {
        "layers_per_cp": [len(s) for s in best.sel],
        "max_layers_per_cp": max((len(s) for s in best.sel), default=0),
        "n_empty_cps": sum(1 for s in best.sel if len(s) == 0),
        "n_dropped_layers": sum(
            len(candidates[i]) - len(best.sel[i]) for i in range(n_cp)),
        "mu": mu,
        "n_up_gt10": parts["n_up_gt10"], "max_up_mev": parts["max_up_mev"],
        "physics": "v2 direction-aware, descending CPs, empty CPs allowed",
    }
    return DPScheduleResult(
        selected_indices=sel_idx, selected_energies=sel_en,
        elst=float(parts["inter"]), t_lsw_total=float(t_total),
        intra_cp_time=float(parts["intra"]),
        coverage_loss=float(parts["coverage_loss"]), cost=float(parts["cost"]),
        cost_trajectory=np.asarray(traj), n_iterations=r, report=report)


@dataclass
class DPScheduleResult:
    selected_indices: List[np.ndarray]
    selected_energies: List[np.ndarray]
    elst: float
    t_lsw_total: float
    intra_cp_time: float
    coverage_loss: float
    cost: float
    cost_trajectory: np.ndarray
    n_iterations: int
    report: dict = field(default_factory=dict)


def dp_tlsw_active(spot_beam: np.ndarray, spot_energy: np.ndarray,
                   active: np.ndarray, gantry_angles: np.ndarray) -> float:
    """Delivered-path T_LSW under DP physics from the ACTIVE spots.

    Per beam (CP): active layers sorted ascending; delivered descending
    (entry = max, exit = min); intra = sum t_descend(e_{j+1}).
    Inter-CP (gantry order, empty beams skipped):
    t_v2(exit_prev = e_min_prev -> entry_next = e_max_next).
    """
    beam = np.asarray(spot_beam, dtype=np.int64).ravel()
    ener = np.asarray(spot_energy, dtype=np.float64).ravel()
    act = np.asarray(active, dtype=bool).ravel()
    angles = np.asarray(gantry_angles, dtype=np.float64).ravel()
    order = np.argsort(angles, kind="stable")
    entries, exits = {}, {}
    intra = 0.0
    for b in range(1, 73):
        ue = np.unique(ener[act & (beam == b)])
        if ue.size == 0:
            continue
        for j in range(ue.size - 1):
            intra += t_descend(ue[j + 1])
        entries[b] = float(ue[-1])
        exits[b] = float(ue[0])
    tot = intra
    prev_exit = None
    for cp in order:
        b = int(cp) + 1
        if b not in entries:
            continue
        if prev_exit is not None:
            tot += t_v2(prev_exit, entries[b])
        prev_exit = exits[b]
    return float(tot)
