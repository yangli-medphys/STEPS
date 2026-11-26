"""STEPS discrete energy-layer scheduling (pipeline step C2).

Innovation vs. the baseline/SPArc-AES baseline: baseline Stage 3
(code_baseline/sa_energy_selection_matrad_correct_param.m) selects exactly
ONE energy layer per control point (CP). STEPS relaxes this to a
small per-CP layer SUBSET (<= max_layers_per_cp), keeping the extra
layers the continuous group-sparse solution x actually needs, and
prices the schedule with a time-aware objective:

    min  sum_{adjacent CP pairs} t_lsw(|Emax_i - Emax_{i+1}|)     (inter-CP)
       + sum_{CP i} sum_{consecutive layers in S_i} t_lsw(dE)    (intra-CP)
       + mu * sum_{dropped layers} coverage_loss(layer)

where t_lsw is the Eq. A8 switching-time polynomial (steps_config),
Emax_i is the highest selected energy of CP i, and the intra-CP term
counts the layer-to-layer switches needed to deliver a multi-layer CP
(sorted ascending, consecutive differences). CP order is gantry order
(0..nCP-1 as given); the arc is NOT closed (paper Eq. A2 convention).

Sector-boundary convention (mirrors the baseline's local_cost): when
reset_at_sector_boundary is True, the inter-CP term resets at every
sector crossing -- crossing a boundary the energy may jump freely
(ELUSG is only allowed between sectors, paper §2.2.2), so those
transitions carry no switching cost in the objective. The Eq. A2-style
total over ALL consecutive transitions is still reported as
t_lsw_total.

Hard constraint (baseline Eq. 6): within a sector, an upward jump between
the CP-max energies of adjacent CPs larger than g_mev (10 MeV) is
infeasible; violating states have infinite cost and are rejected
deterministically by the SA.

Simulated annealing follows the baseline's schedule: temperature W0=100 cooled
by lambda=0.95 down to Wend=1e-3, at most rmax iterations; the best
state ever seen is returned. Warm start: per CP the top
max_layers_per_cp layers by MU from the continuous solution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from steps_config import t_lsw

log_sched = logging.getLogger("steps_layer_sched")


# ---------------------------------------------------------------------------
# Solution state
# ---------------------------------------------------------------------------
@dataclass
class LayerState:
    """Selected candidate-layer indices per CP.

    sel[i] is a sorted tuple of indices into candidates[i]; always
    non-empty for CPs with candidates. CPs without candidates keep ().
    """
    sel: List[Tuple[int, ...]]

    def copy(self) -> "LayerState":
        return LayerState(list(self.sel))


@dataclass
class LayerScheduleResult:
    """Discrete layer schedule and its delivery-time / coverage report."""
    selected_indices: List[np.ndarray]   # per CP, indices into candidates[i]
    selected_energies: List[np.ndarray]  # per CP, energies (MeV)
    elst: float                # objective ELST (sector-reset convention) [s]
    t_lsw_total: float         # Eq. A2 style: all consecutive transitions [s]
    intra_cp_time: float       # intra-CP multi-layer switching total [s]
    coverage_loss: float       # sum of coverage loss over dropped layers
    cost: float                # final objective value
    cost_trajectory: np.ndarray
    n_iterations: int
    report: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Warm start and objective
# ---------------------------------------------------------------------------
def warm_start(candidates: List[np.ndarray], layer_mu: List[np.ndarray],
               max_layers_per_cp: int, mu_threshold: float = 0.0
               ) -> LayerState:
    """Per CP keep the top-max_layers_per_cp candidate layers by MU.

    Layers with MU <= mu_threshold are only kept if the CP would
    otherwise be empty (a CP with candidates always keeps >= 1 layer).
    """
    sel: List[Tuple[int, ...]] = []
    for cand, mu in zip(candidates, layer_mu):
        if len(cand) == 0:
            sel.append(())
            continue
        order = np.argsort(-np.asarray(mu, dtype=np.float64))
        keep = [int(j) for j in order[:max_layers_per_cp]
                if mu[j] > mu_threshold]
        if not keep:
            keep = [int(order[0])]
        sel.append(tuple(sorted(keep)))
    return LayerState(sel)


def layer_schedule_cost(state: LayerState, candidates: List[np.ndarray],
                        layer_cov: List[np.ndarray], sectors: np.ndarray,
                        mu: float, g_mev: float = 10.0,
                        reset_at_sector_boundary: bool = True,
                        return_parts: bool = False):
    """Objective value of a layer-selection state (see module docstring).

    Returns inf when the intra-sector upward-jump hard constraint
    (dE > g_mev between adjacent CP max energies) is violated.
    return_parts=True returns a dict with the decomposition instead.
    """
    n_cp = len(candidates)
    sectors = np.asarray(sectors).ravel()
    inter = 0.0
    intra = 0.0
    cov_loss = 0.0
    prev_emax: Optional[float] = None
    prev_sec: Optional[int] = None
    violated = False
    violated_cp = -1
    violated_dE = 0.0

    for i in range(n_cp):
        sel = state.sel[i]
        if len(sel) == 0:
            continue
        e = np.asarray(candidates[i], dtype=np.float64)
        es = e[list(sel)]
        # intra-CP: switches between consecutive selected layers (sorted)
        for a, b in zip(es[:-1], es[1:]):
            intra += t_lsw(abs(b - a))
        # coverage loss of dropped layers (accumulated over ALL CPs even
        # when the upward-jump constraint is violated, so the reported
        # coverage_loss of an infeasible state is not a misleading
        # partial sum truncated at the violating CP)
        cov = np.asarray(layer_cov[i], dtype=np.float64)
        if cov.size:
            dropped = np.ones(cov.size, dtype=bool)
            dropped[list(sel)] = False
            cov_loss += float(cov[dropped].sum())
        # inter-CP on CP max energies, with sector-boundary reset
        sec_i = int(sectors[i]) if sectors.size else 0
        emax = float(es.max())
        if prev_emax is not None and not (
                reset_at_sector_boundary and sec_i != prev_sec):
            de = emax - prev_emax
            if de > g_mev:
                violated = True
                violated_cp = i
                violated_dE = float(de)
            else:
                inter += t_lsw(abs(de))
        prev_emax, prev_sec = emax, sec_i

    if return_parts:
        return {"cost": np.inf if violated else inter + intra + mu * cov_loss,
                "inter": np.inf if violated else inter,
                "intra": intra, "coverage_loss": cov_loss,
                **({"violated_cp": violated_cp,
                    "violated_dE": violated_dE} if violated else {})}
    if violated:
        return np.inf
    return inter + intra + mu * cov_loss


def feasible_warm_start(candidates: List[np.ndarray],
                        layer_mu: List[np.ndarray],
                        sectors: np.ndarray,
                        max_layers_per_cp: int, g_mev: float = 10.0,
                        mu_threshold: float = 0.0) -> LayerState:
    """MU-ranked warm start repaired for the intra-sector upward-jump
    hard constraint.

    Forward pass in CP order: within a sector, each CP may only select
    layers with energy <= prev_cp_max + g_mev (sector boundaries reset
    the cap, mirroring the objective's reset convention). Among the
    allowed layers the top-MU ones (up to max_layers_per_cp, MU >
    mu_threshold) are kept; a CP with no allowed positive-MU layer
    keeps its lowest-energy allowed layer. If even the minimum
    candidate exceeds the cap (pathological candidate sets), the
    minimum-energy layer is taken and the state may remain infeasible
    -- the SA treats infeasible currents as accept-any and walks out.
    """
    sectors = np.asarray(sectors).ravel()
    sel: List[Tuple[int, ...]] = []
    prev_max: Optional[float] = None
    prev_sec: Optional[int] = None
    for i, cand in enumerate(candidates):
        cand = np.asarray(cand, dtype=np.float64)
        if cand.size == 0:
            sel.append(())
            continue
        sec = int(sectors[i]) if sectors.size else 0
        cap = np.inf if (prev_max is None or sec != prev_sec) \
            else prev_max + g_mev
        mu = np.asarray(layer_mu[i], dtype=np.float64)
        order = np.argsort(-mu)
        allowed = [int(j) for j in order if cand[j] <= cap]
        keep = [j for j in allowed
                if mu[j] > mu_threshold][:max_layers_per_cp]
        if not keep:
            keep = allowed[:1] if allowed else [int(np.argmin(cand))]
        sel.append(tuple(sorted(keep)))
        prev_max = float(cand[keep].max())
        prev_sec = sec
    return LayerState(sel)


# ---------------------------------------------------------------------------
# Simulated annealing
# ---------------------------------------------------------------------------
@dataclass
class SAParams:
    """Cooling schedule and run length (defaults = baseline Stage 3)."""
    w0: float = 100.0
    w_end: float = 1e-3
    lam: float = 0.95
    r_max: int = 2000
    seed: int = 42


def _neighbour(state: LayerState, candidates: List[np.ndarray],
               max_layers_per_cp: int,
               rng: np.random.Generator) -> Optional[LayerState]:
    """Random move: pick a CP, then swap / add / drop a layer.

    Feasibility maintained by construction: CPs stay non-empty and
    <= max_layers_per_cp layers. Returns None when no move exists.
    """
    n_cp = len(candidates)
    movable = [i for i in range(n_cp) if len(candidates[i]) >= 1]
    if not movable:
        return None
    i = int(movable[rng.integers(len(movable))])
    n_cand = len(candidates[i])
    sel = list(state.sel[i])
    unsel = [j for j in range(n_cand) if j not in sel]

    actions = []
    if len(sel) >= 1 and unsel:
        actions.append("swap")
    if unsel and len(sel) < min(max_layers_per_cp, n_cand):
        actions.append("add")
    if len(sel) > 1:
        actions.append("drop")
    if not actions:
        return None
    act = actions[rng.integers(len(actions))]

    new_sel = list(sel)
    if act == "swap":
        new_sel.pop(int(rng.integers(len(new_sel))))
        new_sel.append(unsel[int(rng.integers(len(unsel)))])
    elif act == "add":
        new_sel.append(unsel[int(rng.integers(len(unsel)))])
    else:  # drop
        new_sel.pop(int(rng.integers(len(new_sel))))
    trial = state.copy()
    trial.sel[i] = tuple(sorted(new_sel))
    return trial


def schedule_layers(candidates: List[np.ndarray],
                    layer_mu: List[np.ndarray],
                    layer_cov: List[np.ndarray],
                    sectors: np.ndarray,
                    max_layers_per_cp: int = 2,
                    mu: float = 1.0,
                    g_mev: float = 10.0,
                    reset_at_sector_boundary: bool = True,
                    sa: Optional[SAParams] = None,
                    init_state: Optional[LayerState] = None,
                    mu_threshold: float = 0.0) -> LayerScheduleResult:
    """Discrete layer scheduling by simulated annealing.

    candidates[i]: (n_i,) energies (MeV) of candidate layers of CP i.
    layer_mu[i]:   (n_i,) total MU of the layer in the continuous
                   solution x (drives the warm start).
    layer_cov[i]:  (n_i,) coverage contribution of the layer (same
                   units as the desired coverage-loss term, e.g. Gy of
                   CTV mean-dose contribution); dropping the layer
                   costs mu * layer_cov.
    sectors: (nCP,) sector labels from steps_sector.get_sectors
             (0-based; only used for boundary resets / hard constraint).
    init_state: optional SA start; default is the MU warm start.

    The SA acceptance rule treats inf-cost (infeasible) trials as
    rejected, except that from an infeasible current state any move is
    accepted (walk out of the infeasible region). The best feasible
    state ever visited is returned.
    """
    sa = sa or SAParams()
    n_cp = len(candidates)
    sectors = np.asarray(sectors).ravel()
    if sectors.size != n_cp:
        raise ValueError("sectors must have one label per CP")

    def cost_of(st: LayerState) -> float:
        return float(layer_schedule_cost(st, candidates, layer_cov,
                                         sectors, mu, g_mev,
                                         reset_at_sector_boundary))

    state = init_state if init_state is not None else warm_start(
        candidates, layer_mu, max_layers_per_cp, mu_threshold)
    f_curr = cost_of(state)
    rng = np.random.default_rng(sa.seed)
    # If the plain MU warm start violates the hard constraint, repair it
    # with the capped forward pass (feasible for well-overlapping
    # candidate sets); if still infeasible the SA starts from inf and
    # accepts any move until a feasible state is found.
    if not np.isfinite(f_curr):
        state = feasible_warm_start(candidates, layer_mu, sectors,
                                    max_layers_per_cp, g_mev,
                                    mu_threshold)
        f_curr = cost_of(state)

    # Only FEASIBLE states compete for "best" (previously best was
    # initialised to the (possibly infeasible) warm start, so a run that
    # never visited a feasible state returned the infeasible start and
    # downstream pickers saw its (truncated) coverage_loss.
    best: Optional[LayerState] = None
    f_best = np.inf
    temp = sa.w0
    traj: List[float] = []

    r = 0
    while r < sa.r_max and temp >= sa.w_end:
        trial = _neighbour(state, candidates, max_layers_per_cp, rng)
        if trial is not None:
            f_new = cost_of(trial)
            df = f_new - f_curr
            if (not np.isfinite(f_curr)) or df < 0 or (
                    np.isfinite(df) and
                    rng.random() <= np.exp(-df / temp)):
                state, f_curr = trial, f_new
                if np.isfinite(f_curr) and f_curr < f_best:
                    best, f_best = state.copy(), f_curr
        traj.append(f_curr)
        temp *= sa.lam
        r += 1

    if best is None:
        # no feasible state visited: return the current state (possibly
        # the repaired warm start); the caller's feasibility filter keeps
        # it out of schedule selection.
        best, f_best = state.copy(), f_curr
        log_sched.warning("schedule_layers: no feasible state in %d SA "
                          "iterations; returning infeasible best", r)
    return _build_result(best, candidates, layer_cov, sectors, mu, g_mev,
                         reset_at_sector_boundary, np.asarray(traj), r)


def _build_result(state: LayerState, candidates, layer_cov, sectors,
                  mu, g_mev, reset_at_sector_boundary, traj, n_iter
                  ) -> LayerScheduleResult:
    parts = layer_schedule_cost(state, candidates, layer_cov, sectors,
                                mu, g_mev, reset_at_sector_boundary,
                                return_parts=True)
    n_cp = len(candidates)
    sel_idx = [np.asarray(s, dtype=np.int64) for s in state.sel]
    sel_en = [np.asarray(candidates[i], dtype=np.float64)[sel_idx[i]]
              for i in range(n_cp)]

    # Eq. A2-style total over ALL consecutive CP transitions (no sector
    # reset), CP max energies; plus intra-CP switching.
    t_total = 0.0
    prev: Optional[float] = None
    for i in range(n_cp):
        if len(sel_en[i]) == 0:
            continue
        emax = float(sel_en[i].max())
        if prev is not None:
            t_total += t_lsw(abs(emax - prev))
        prev = emax
    t_total += parts["intra"]

    # per-sector ELST report (baseline Stage-3 style)
    per_sector: Dict[int, float] = {}
    prev_e: Optional[float] = None
    prev_s: Optional[int] = None
    for i in range(n_cp):
        if len(sel_en[i]) == 0:
            continue
        sec_i = int(sectors[i])
        per_sector.setdefault(sec_i, 0.0)
        emax = float(sel_en[i].max())
        if prev_e is not None and sec_i == prev_s:
            per_sector[sec_i] += t_lsw(abs(emax - prev_e))
        prev_e, prev_s = emax, sec_i

    report = {
        "per_sector_elst": per_sector,
        "layers_per_cp": [len(s) for s in state.sel],
        "max_layers_per_cp": max((len(s) for s in state.sel), default=0),
        "n_dropped_layers": sum(
            len(candidates[i]) - len(state.sel[i]) for i in range(n_cp)),
        "mu": mu,
        "g_mev": g_mev,
        "reset_at_sector_boundary": reset_at_sector_boundary,
    }
    return LayerScheduleResult(
        selected_indices=sel_idx, selected_energies=sel_en,
        elst=float(parts["inter"]), t_lsw_total=float(t_total),
        intra_cp_time=float(parts["intra"]),
        coverage_loss=float(parts["coverage_loss"]),
        cost=float(parts["cost"]), cost_trajectory=traj,
        n_iterations=n_iter, report=report)


# ---------------------------------------------------------------------------
# Group contribution helper (caller precomputes; provided for the demo)
# ---------------------------------------------------------------------------
def layer_contributions_from_dij(
        D_ctv: sparse.spmatrix, ctv_mask: np.ndarray, x: np.ndarray,
        spot_beam: np.ndarray, spot_layer: np.ndarray,
        spot_energy: np.ndarray, n_beams: int,
        spot_mu_scale: Optional[np.ndarray] = None
        ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Per-CP candidate layers + MU and CTV-coverage contributions.

    For each CP (== beam, 1-based) the candidate layers are the energy
    layers present among its spots; layer_mu is the total MU of the
    layer under the continuous solution; layer_cov is the layer's CTV
    mean-dose contribution in Gy, i.e. sum over CTV voxels of
    (D @ (x on the layer's spots)) divided by the CTV voxel count -- a
    first-order proxy for the D95 impact of dropping the layer (same
    units for all layers, so the SA trade-off against seconds is
    governed by mu in s/Gy).

    x must be in Dij units (for the chenjingze cache: 1e6-proton
    batches, i.e. the baseline's w_star convention). spot_mu_scale, if given,
    converts x to MU per spot (layer_mu = sum x*scale over the layer);
    for the cache this is 1e6 / num_particles_per_mu. If None, layer_mu
    is reported in x units (the MU ranking inside a CP is barely
    affected).

    Returns (candidates, layer_mu, layer_cov), each a length-n_beams
    list sorted by ascending energy.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    sb = np.asarray(spot_beam).ravel().astype(np.int64)
    sl = np.asarray(spot_layer).ravel().astype(np.int64)
    en = np.asarray(spot_energy).ravel().astype(np.float64)
    scale = np.ones_like(x) if spot_mu_scale is None \
        else np.asarray(spot_mu_scale, dtype=np.float64).ravel()
    D = D_ctv.tocsr()[np.asarray(ctv_mask, dtype=np.int64), :].tocsc()
    n_ctv = max(len(ctv_mask), 1)
    candidates: List[np.ndarray] = []
    layer_mu: List[np.ndarray] = []
    layer_cov: List[np.ndarray] = []
    for b in range(1, n_beams + 1):
        mb = sb == b
        if not mb.any():
            candidates.append(np.empty(0))
            layer_mu.append(np.empty(0))
            layer_cov.append(np.empty(0))
            continue
        layers = np.unique(sl[mb])
        cand_e, mu_l, cov_l = [], [], []
        for lyr in layers:
            m = mb & (sl == lyr)
            cand_e.append(float(np.median(en[m])))
            mu_l.append(float((x[m] * scale[m]).sum()))
            cov_l.append(float(np.asarray(
                D[:, m] @ x[m]).sum()) / n_ctv)
        order = np.argsort(cand_e)
        candidates.append(np.asarray(cand_e)[order])
        layer_mu.append(np.asarray(mu_l)[order])
        layer_cov.append(np.asarray(cov_l)[order])
    return candidates, layer_mu, layer_cov


# ---------------------------------------------------------------------------
# Worst-case D95 coverage proxy.
# CTV mean-dose proxy misleads the SA into HI-worsening two-layer picks)
# ---------------------------------------------------------------------------
def candidate_dose_vectors(D_scenes, ctv_mask: np.ndarray, x: np.ndarray,
                           spot_beam: np.ndarray, spot_layer: np.ndarray,
                           cand_layers: List[np.ndarray]
                           ) -> List[np.ndarray]:
    """Per-candidate CTV dose contribution vectors across scenarios.

    cand_layers: per-CP list of layer ids, in the SAME order as the
    candidate energy list produced by layer_contributions_from_dij
    (ascending median energy, e.g. from steps_sector-style
    per_beam_layers ordering).

    Returns cand_vecs: per-CP list of (n_cand_i, n_ctv, n_scen) float32
    arrays with the per-voxel dose contribution of that layer's spots
    under x (per-fraction, Dij units).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    sb = np.asarray(spot_beam).ravel().astype(np.int64)
    sl = np.asarray(spot_layer).ravel().astype(np.int64)
    ctv = np.asarray(ctv_mask, dtype=np.int64)
    n_cp = len(cand_layers)
    n_scen = len(D_scenes)
    n_spots = sb.size

    offsets = np.cumsum([0] + [len(l) for l in cand_layers])
    n_cand = int(offsets[-1])
    flat_of_spot = np.full(n_spots, -1, dtype=np.int64)
    for i, layers in enumerate(cand_layers):
        for j, lyr in enumerate(np.asarray(layers, dtype=np.int64)):
            flat_of_spot[(sb == i + 1) & (sl == lyr)] = offsets[i] + j
    rows = np.where(flat_of_spot >= 0)[0]
    G = sparse.csr_matrix(
        (np.ones(rows.size), (rows, flat_of_spot[rows])),
        shape=(n_spots, n_cand), dtype=np.float64)

    V = np.empty((ctv.size, n_cand, n_scen), dtype=np.float32)
    for s, D in enumerate(D_scenes):
        A = D.tocsr()[ctv, :].multiply(x[None, :])
        M = A @ G
        V[:, :, s] = np.asarray(M.todense()).astype(np.float32) \
            if sparse.issparse(M) else np.asarray(M, dtype=np.float32)
    return [V[:, offsets[i]:offsets[i + 1], :].transpose(1, 0, 2)
            for i in range(n_cp)]


def _idx_d95(n: int) -> int:
    """0-based ascending index of D95 (steps_metrics.idx_norm_d95)."""
    return int(np.ceil(0.05 * n)) - 1


class D95CoverageEvaluator:
    """Worst-case (min over scenarios) D95 marginal-impact evaluator.

    Holds the per-candidate CTV dose vectors; the reference is the
    all-candidates-selected dose. coverage_loss(state) = d95_ref -
    worst-D95 of the kept-layers dose (Gy, same units/semantics as the
    mean-dose proxy it replaces, so mu keeps its s/Gy meaning).

    Incremental use: track the dropped-dose accumulator d_drop (voxel x
    scenario) of the current state; coverage_loss_delta recomputes from
    d_drop + change. Each evaluation is O(n_ctv * n_scen) (~3 ms for the
    chenjingze CTV), safe for thousands of SA iterations.
    """

    def __init__(self, cand_vecs: List[np.ndarray]):
        self.vecs = [np.asarray(v, dtype=np.float32) for v in cand_vecs]
        n_ctv = next(v.shape[1] for v in self.vecs if v.shape[0])
        n_scen = next(v.shape[2] for v in self.vecs if v.shape[0])
        self.n_ctv, self.n_scen = n_ctv, n_scen
        self.k = _idx_d95(n_ctv)
        d_ref = np.zeros((n_ctv, n_scen), dtype=np.float64)
        for v in self.vecs:
            if v.shape[0]:
                d_ref += v.astype(np.float64).sum(axis=0)
        self.d_ref = d_ref
        self.d95_ref = self._worst_d95(d_ref)

    def _worst_d95(self, d: np.ndarray) -> float:
        return float(np.min(np.partition(d, self.k, axis=0)[self.k, :]))

    def dropped_dose(self, state: LayerState) -> np.ndarray:
        """(n_ctv, n_scen) dose of all UNSELECTED candidates."""
        d_drop = np.zeros_like(self.d_ref)
        for i, sel in enumerate(state.sel):
            v = self.vecs[i]
            if v.shape[0] == 0:
                continue
            mask = np.ones(v.shape[0], dtype=bool)
            mask[list(sel)] = False
            if mask.any():
                d_drop += v[mask].astype(np.float64).sum(axis=0)
        return d_drop

    def coverage_loss(self, state: LayerState) -> float:
        d = self.d_ref - self.dropped_dose(state)
        return float(self.d95_ref - self._worst_d95(d))

    def coverage_loss_from_drop(self, d_drop: np.ndarray) -> float:
        return float(self.d95_ref - self._worst_d95(self.d_ref - d_drop))

    def delta_drop(self, d_drop: np.ndarray, cp: int,
                   old_sel, new_sel) -> np.ndarray:
        """d_drop updated for a change of selection at one CP."""
        v = self.vecs[cp]
        out = d_drop
        for j in old_sel:
            if j not in new_sel:
                out = out + v[j]
        for j in new_sel:
            if j not in old_sel:
                out = out - v[j]
        return out


def layer_schedule_cost_d95(state: LayerState, candidates: List[np.ndarray],
                            d95_eval: D95CoverageEvaluator,
                            sectors: np.ndarray, mu: float,
                            g_mev: float = 10.0,
                            reset_at_sector_boundary: bool = True,
                            return_parts: bool = False,
                            _zero_cov=None):
    """Schedule cost with the worst-D95 coverage term.

    Time terms (inter/intra, hard constraint) are computed by the
    unchanged layer_schedule_cost with zero scalar coverage; the coverage
    term is d95_eval.coverage_loss(state). mu in s/Gy as before.
    """
    if _zero_cov is None:
        _zero_cov = [np.zeros(len(c)) for c in candidates]
    t = layer_schedule_cost(state, candidates, _zero_cov, sectors, 0.0,
                            g_mev, reset_at_sector_boundary,
                            return_parts=True)
    if not np.isfinite(t["cost"]):
        if return_parts:
            return {"cost": np.inf, "inter": np.inf, "intra": t["intra"],
                    "coverage_loss": np.nan}
        return np.inf
    cov = d95_eval.coverage_loss(state)
    cost = t["inter"] + t["intra"] + mu * cov
    if return_parts:
        return {"cost": cost, "inter": t["inter"], "intra": t["intra"],
                "coverage_loss": cov}
    return cost


def schedule_layers_d95(candidates: List[np.ndarray],
                        layer_mu: List[np.ndarray],
                        d95_eval: D95CoverageEvaluator,
                        sectors: np.ndarray,
                        max_layers_per_cp: int = 2,
                        mu: float = 1.0,
                        g_mev: float = 10.0,
                        reset_at_sector_boundary: bool = True,
                        sa: Optional[SAParams] = None,
                        init_state: Optional[LayerState] = None,
                        mu_threshold: float = 0.0) -> LayerScheduleResult:
    """schedule_layers with the worst-D95 coverage proxy.

    Same SA machinery (neighbour moves, cooling, hard constraint, best-
    ever tracking); only the coverage term differs. Returns the same
    LayerScheduleResult (coverage_loss in Gy of worst-D95 loss).
    """
    sa = sa or SAParams()
    n_cp = len(candidates)
    sectors = np.asarray(sectors).ravel()
    if sectors.size != n_cp:
        raise ValueError("sectors must have one label per CP")
    zero_cov = [np.zeros(len(c)) for c in candidates]

    def time_cost(st: LayerState) -> float:
        return layer_schedule_cost(st, candidates, zero_cov, sectors, 0.0,
                                   g_mev, reset_at_sector_boundary)

    state = init_state if init_state is not None else warm_start(
        candidates, layer_mu, max_layers_per_cp, mu_threshold)
    t_curr = time_cost(state)
    d_drop = d95_eval.dropped_dose(state)
    f_curr = t_curr + mu * d95_eval.coverage_loss_from_drop(d_drop) \
        if np.isfinite(t_curr) else np.inf
    rng = np.random.default_rng(sa.seed)
    if not np.isfinite(f_curr):
        state = feasible_warm_start(candidates, layer_mu, sectors,
                                    max_layers_per_cp, g_mev, mu_threshold)
        t_curr = time_cost(state)
        d_drop = d95_eval.dropped_dose(state)
        f_curr = t_curr + mu * d95_eval.coverage_loss_from_drop(d_drop) \
            if np.isfinite(t_curr) else np.inf

    best = state.copy()
    f_best = f_curr
    temp = sa.w0
    traj: List[float] = []

    r = 0
    while r < sa.r_max and temp >= sa.w_end:
        trial = _neighbour(state, candidates, max_layers_per_cp, rng)
        if trial is not None:
            t_new = time_cost(trial)
            cp_i = next(i for i in range(n_cp)
                        if trial.sel[i] != state.sel[i])
            d_trial = d95_eval.delta_drop(d_drop, cp_i,
                                          state.sel[cp_i],
                                          trial.sel[cp_i])
            f_new = t_new + mu * d95_eval.coverage_loss_from_drop(d_trial) \
                if np.isfinite(t_new) else np.inf
            df = f_new - f_curr
            if (not np.isfinite(f_curr)) or df < 0 or (
                    np.isfinite(df) and
                    rng.random() <= np.exp(-df / temp)):
                state, f_curr = trial, f_new
                d_drop = d_trial
                if f_curr < f_best:
                    best, f_best = state.copy(), f_curr
        traj.append(f_curr)
        temp *= sa.lam
        r += 1

    res = _build_result(best, candidates, zero_cov, sectors, mu, g_mev,
                        reset_at_sector_boundary, np.asarray(traj), r)
    res.coverage_loss = d95_eval.coverage_loss(best)
    res.cost = res.elst + res.intra_cp_time + mu * res.coverage_loss
    return res
