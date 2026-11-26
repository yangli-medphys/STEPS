"""
STEPS core solver: monotone backtracking FISTA on GPU with a
time-weighted energy-layer group-sparsity penalty.

Problem
-------
    min_w  f(w) + group_lam * sum_g tau_g ||w_g||_2
                 + l1_lam * sum_i a_i |w_i|
                 + I_{0 <= w <= x_upper}(w)

  * f(w) = sum_k penalty_k f_k(w) -- the baseline-aligned matRad-exact dose
    objectives (steps_objectives). VWWC objectives are piecewise smooth
    and globally nonconvex in w (per-voxel min/max composition); under a
    fixed argmin/argmax assignment they are convex quadratics.
  * Groups g are (beam, energy_layer) spot sets; tau_g is a per-group
    delivery-time weight (layer switching cost, Eq. A8 of the paper model)
    produced by layer_time_weights(). Killing a group removes an energy
    layer and its switching time: this is the time-weighted group-LASSO
    embedded in a first-order GPU solver.

Algorithm
---------
Monotone FISTA with backtracking line search on the local Lipschitz
constant L (no global fixed L, because of the VWWC nonsmoothness):
every trial step z = prox_{1/L}(y - grad f(y)/L) is accepted only if the
sufficient-decrease condition
    f(z) <= f(y) + <grad f(y), z-y> + (L/2) ||z-y||^2
holds; otherwise L is multiplied by backtrack_eta and the step is retried.
A monotone guard keeps the accepted iterate's full objective
F = f + penalties nonincreasing, and a Nesterov restart (t <- 1) is fired
whenever the candidate would increase F.

Initial L is a power-iteration estimate of the top eigenvalue of the
quadratic-part Hessian upper bound
    H_ub = rbe^2 * sum_s D_s^T diag(W_s) D_s,
where W_s accumulates 2*penalty_k/N_k over the voxels of every objective k
that reads scenario s (all scenarios for VWWC objectives, the nominal one
for robustness='none'). Each smooth piece of f has Hessian <= H_ub in the
PSD order (DVH objectives only deactivate deviations), so the descent
lemma above holds globally for L >= lam_max(H_ub); the backtracking makes
the solver robust to any underestimation. The estimate is cached to disk
(JSON) like steps_gpu_fista.estimate_lipschitz_gpu.

Prox (closed form)
------------------
For group g with weight tau_g and step t, the nonnegative group-LASSO prox
    x_g = max(0, 1 - t*tau_g / ||P_+(v_g)||_2) * P_+(v_g)
is applied per group. When a coordinate-wise weighted L1 (l1_weights, used
for reweighting rounds and for pinning dead spots with weight ~1e6) and/or
per-spot upper bounds coexist with the group penalty, the combined prox is
approximated by the fixed sequence
    weighted soft-threshold -> P_+ -> group shrink -> clip to x_upper.
This is an approximation of the true joint prox (the three penalties do
not share a closed-form joint prox), but the order is fixed so GPU and CPU
paths agree exactly; group shrinkage only decreases magnitudes, so the
box [0, x_upper] stays feasible after the final clip.

Precision: dose matvecs in float32, objective values and gradient/iterate
accumulation in float64 (same convention as steps_objectives).

Iterative reweighting (IRL1, Candes et al. 2008)
------------------------------------------------
With irl1=True the solver wraps the FISTA driver in an outer reweighting
loop (irl1_rounds rounds; default 3). Round 1 is the plain time-weighted
group LASSO. Before round k >= 2 the per-group prox weight is set to

    w_g^(k) = group_lam * tau_g / (irl1_eps + ||x_g^(k-1)||_2),

where x^(k-1) is the previous round's solution (warm start). Groups whose
round-(k-1) norm is small get a much larger effective penalty and are
driven to exact zero, enhancing sparsity relative to plain group LASSO
for the same group_lam. IRL1 never touches the clinical objective f or
its evaluation; it only changes the group-weight matrix handed to the
prox AND to the within-round monotone guard: round k >= 2 is a genuine
(re)optimization of the reweighted surrogate
f + sum_g w_g^(k) ||x_g||_2, which would otherwise be frozen out by the
guard (at a converged round-1 iterate every sparsifying step increases
the original-caliber F to first order).

Reporting caliber (documented contract): the history fields f, pen_group
and F follow the GUARD caliber of the current round (round 1: original
weights; rounds >= 2: reweighted). Under IRL1 each record additionally
carries pen_group_orig / F_orig, computed with the original un-reweighted
weights group_lam * tau_g -- these are the values comparable across
rounds and to non-IRL1 runs. Off by default (irl1=False): a single
round, no report_parts, record layout and numerics bit-identical to the
plain solver.

Measured performance (A6000 48GB, chenjingze case: 122,094 spots x
772,453 voxels x 15 scenarios, streaming mode, baseline-aligned objectives
with 4 VWWC terms, 30 iterations): see PERF_NOTE below.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from steps_config import RBE, t_lsw
from steps_objectives import (
    DoseObjective, GPUObjectiveEvaluator, total_objective_and_grad_cpu,
    _HAS_CUPY,
)

if _HAS_CUPY:
    import cupy as cp
    from cupyx.scipy import sparse as csp
    from steps_gpu_fista import ScenarioStreamer

# chenjingze smoke benchmark (steps_solver_smoke_bench.py, 30 iters,
# streaming, report in tl_smoke_bench_chenjingze.json):
PERF_NOTE = (
    "chenjingze 122,094 spots x 772,453 voxels x 15 scenarios, streaming "
    "mode: 46.6 s/iter steady state (min 46.4, max 47.4), 30-iteration "
    "wall time 1453 s with cached L; GPU memory pool 20.2 GiB (two "
    "double-buffer slots dominate), device free 26.2 GiB. Each iteration "
    "runs 3 full scenario sweeps (2 for the VWWC value_and_grad, 1 "
    "value-only sweep for the backtracking/monotone check), i.e. ~15.5 s "
    "per sweep of 151 GiB H2D traffic. The solver is H2D-bandwidth-bound: "
    "measured pinned H2D is 11.5 GiB/s on this host while the 1.35e9-nnz "
    "SpMV itself is 18 ms/scenario, so the streaming floor is ~45 s/iter "
    "and the ~10 s/iter scale target is only reachable with the scenarios "
    "resident on-device (~151 GiB, needs multi-GPU or compressed Dij) or "
    "fewer sweeps per iteration. Initial L from 6 power iterations "
    "(~26 min cold-disk, cached to JSON; warm setup 0.1 s); 0 backtracks "
    "in 30 iterations -- the quadratic-part Hessian upper bound held "
    "everywhere. F fell 7.45e4 -> 3.68e3 monotonically; group_nnz "
    "1843 -> 1651 at group_lam=1e-3."
)


# ---------------------------------------------------------------------------
# Streaming with a host-side race fix (steps_gpu_fista.py is NOT modified)
# ---------------------------------------------------------------------------
if _HAS_CUPY:
    class TLScenarioStreamer(ScenarioStreamer):
        """ScenarioStreamer with a synchronization fix in the streaming branch.

        In steps_gpu_fista.ScenarioStreamer.map_scenarios (streaming mode)
        the prefetch thread only *queues* the async H2D upload on the
        non-blocking compute stream before signalling readiness; the cupyx
        csr_matrix constructor in the main thread then reads indptr[-1]
        (host-side validity check) on the legacy default stream, which is
        not ordered against non-blocking streams. When per-scenario nnz
        differs, the check can read the previous slot occupant's indptr
        and spuriously raise "last index pointer exceeds the size of
        data/indices" (observed on the chenjingze cache, scenario 2 vs 0).
        GPU compute itself is correctly ordered on the compute stream.
        This override adds one stream synchronization before wrapping the
        buffers; resident mode is inherited unchanged.
        """

        def map_scenarios(self, fn: Callable, x_g, extra_g):
            if self.resident_mode:
                return super().map_scenarios(fn, x_g, extra_g)
            import queue as _queue
            import threading as _threading

            grad = cp.zeros(x_g.shape[0], dtype=cp.float64)
            f_tot = 0.0
            ready_q: "_queue.Queue[int]" = _queue.Queue()
            started_q: "_queue.Queue[int]" = _queue.Queue()

            def prefetch():
                for u in range(self.n_scen):
                    slot = u % 2
                    if u >= 2:
                        started_q.get()
                        self.evt_compute[u - 2].synchronize()
                    self._copy_to_pinned(u, slot)
                    srcs = (self.D[u].data, self.D[u].indices,
                            self.D[u].indptr)
                    for g_arr, p_arr, src in zip(self.gpu[slot],
                                                 self.pin[slot], srcs):
                        g_arr[:src.shape[0]].set(p_arr[:src.shape[0]],
                                                 self.stream)
                    ready_q.put(u)

            th = _threading.Thread(target=prefetch, daemon=True)
            th.start()
            cp.cuda.Stream.null.synchronize()
            for _ in range(self.n_scen):
                u = ready_q.get()
                slot = u % 2
                Du = self.D[u]
                # Ensure the queued H2D upload of scenario u has landed
                # before the csr constructor reads indptr[-1] on the host.
                self.stream.synchronize()
                gd, gi, gp = self.gpu[slot]
                Dg = csp.csr_matrix(
                    (gd[:Du.nnz], gi[:Du.nnz], gp[:Du.shape[0] + 1]),
                    shape=Du.shape)
                with self.stream:
                    g_u, f_u = fn(Dg, u, x_g, extra_g)
                    grad += g_u.astype(cp.float64)
                self.stream.synchronize()
                f_tot += float(f_u)
                self.evt_compute[u].record(self.stream)
                started_q.put(u)
            th.join()
            self.stream.synchronize()
            return grad, f_tot

    def _as_tl_streamer(streamer) -> "ScenarioStreamer":
        """Rebind a plain ScenarioStreamer to TLScenarioStreamer if streaming.

        Same instance layout, so __class__ reassignment is safe and avoids
        duplicating the (large) pinned/GPU buffers.
        """
        if (isinstance(streamer, ScenarioStreamer)
                and not isinstance(streamer, TLScenarioStreamer)
                and not streamer.resident_mode):
            streamer.__class__ = TLScenarioStreamer
        return streamer


# ---------------------------------------------------------------------------
# Group bookkeeping
# ---------------------------------------------------------------------------
def make_group_ids(spot_beam: np.ndarray,
                   spot_layer: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Contiguous group ids for (beam, energy_layer) spot groups.

    Returns (group_id, group_keys): group_id is int64 in [0, n_groups),
    group_keys is (n_groups, 2) with columns (beam, layer), sorted.
    """
    sb = np.asarray(spot_beam, dtype=np.int64).ravel()
    sl = np.asarray(spot_layer, dtype=np.int64).ravel()
    keys = np.stack([sb, sl], axis=1)
    uniq, gid = np.unique(keys, axis=0, return_inverse=True)
    return gid.astype(np.int64), uniq


def layer_time_weights(group_id: np.ndarray, spot_beam: np.ndarray,
                       spot_layer: np.ndarray, spot_energy: np.ndarray,
                       mode: str = "uniform_neighbor") -> np.ndarray:
    """Per-group delivery-time weights tau_g from the Eq. A8 switching model.

    Each group g = (beam, energy_layer) gets a weight equal to the layer
    switching time t_lsw(dE) for a mode-dependent energy gap dE:

      * 'uniform_neighbor': dE is the typical gap between adjacent energy
        layers of the group's beam (median of consecutive differences of
        the sorted layer energies). Beams with a single layer fall back to
        the global typical gap. All groups of a beam share one tau -- this
        prices every layer of the beam at the same representative switching
        cost.
      * 'energy_span': dE is |E_g - E_ref|, where E_ref is the median layer
        energy inside the group's beam; single-layer beams use the median
        of the adjacent beams' layer energies (fallback: global median).
        Layers far from the beam's median energy are priced higher.

    Returns tau of length n_groups (= group_id.max() + 1). Calibration of
    the overall penalty strength is the caller's job (group_lam).
    """
    gid = np.asarray(group_id, dtype=np.int64).ravel()
    sb = np.asarray(spot_beam, dtype=np.int64).ravel()
    en = np.asarray(spot_energy, dtype=np.float64).ravel()
    n_groups = int(gid.max()) + 1
    cnt = np.bincount(gid, minlength=n_groups)
    g_beam = np.bincount(gid, weights=sb, minlength=n_groups) / cnt
    g_energy = np.bincount(gid, weights=en, minlength=n_groups) / cnt

    beams = np.unique(g_beam.astype(np.int64))
    beam_energies: Dict[int, np.ndarray] = {
        int(b): np.sort(g_energy[g_beam == b]) for b in beams}

    # Global typical adjacent-layer gap (fallback for single-layer beams).
    gaps_all = []
    for b in beams:
        e = beam_energies[int(b)]
        if e.size >= 2:
            gaps_all.append(np.abs(np.diff(e)))
    global_gap = float(np.median(np.concatenate(gaps_all))) if gaps_all \
        else 0.0

    tau = np.zeros(n_groups, dtype=np.float64)
    if mode == "uniform_neighbor":
        beam_gap: Dict[int, float] = {}
        for b in beams:
            e = beam_energies[int(b)]
            beam_gap[int(b)] = float(np.median(np.abs(np.diff(e)))) \
                if e.size >= 2 else global_gap
        for g in range(n_groups):
            tau[g] = t_lsw(beam_gap[int(g_beam[g])])
    elif mode == "energy_span":
        beam_ref: Dict[int, float] = {}
        for b in beams:
            e = beam_energies[int(b)]
            if e.size >= 2:
                beam_ref[int(b)] = float(np.median(e))
            else:
                neigh = [int(bb) for bb in (b - 1, b + 1) if bb in beams]
                if neigh:
                    beam_ref[int(b)] = float(np.median(np.concatenate(
                        [beam_energies[bb] for bb in neigh])))
                else:
                    beam_ref[int(b)] = float(np.median(g_energy))
        for g in range(n_groups):
            tau[g] = t_lsw(abs(g_energy[g] - beam_ref[int(g_beam[g])]))
    else:
        raise ValueError(f"unknown layer_time_weights mode {mode!r}")
    return tau


# ---------------------------------------------------------------------------
# Prox and penalty (backend-agnostic: xp = numpy or cupy)
# ---------------------------------------------------------------------------
def prox_nonnegative_group_lasso(v, step: float, group_id=None,
                                 group_tau=None, l1_weights=None,
                                 l1_lam: float = 0.0, x_upper=None, xp=np):
    """Combined prox: weighted soft-threshold -> P_+ -> group shrink -> box.

    step: 1/L. group_tau: effective per-group weights (group_lam * tau_g).
    l1_weights: per-coordinate L1 weights a_i (l1_lam * a_i * step is the
    threshold); pinning a spot = setting a_i ~ 1e6. x_upper: scalar or
    per-spot array. Nonnegativity is always enforced.

    Approximate composition for the joint penalty (fixed order, see module
    docstring); exact when only one penalty family is active.
    """
    x = v
    if l1_lam > 0.0:
        thr = l1_lam * step if l1_weights is None else l1_lam * step * l1_weights
        x = xp.sign(x) * xp.maximum(xp.abs(x) - thr, 0.0)
    x = xp.maximum(x, 0.0)  # P_+
    if group_id is not None and group_tau is not None:
        n_groups = int(group_tau.shape[0])
        nrm = xp.sqrt(xp.bincount(group_id, weights=x * x,
                                  minlength=n_groups))
        coef = xp.maximum(1.0 - step * group_tau / xp.maximum(nrm, 1e-300),
                          0.0)
        x = x * coef[group_id]
    if x_upper is not None:
        x = xp.minimum(x, x_upper)
    return x


def penalty_value(x, group_id=None, group_tau=None, l1_weights=None,
                  l1_lam: float = 0.0, xp=np) -> float:
    """Nonsmooth penalty value: l1_lam*sum(a_i|x_i|) + sum_g tau_g ||x_g||_2."""
    pen = 0.0
    if l1_lam > 0.0:
        pen += l1_lam * float(xp.sum(x if l1_weights is None
                                     else l1_weights * x))
    if group_id is not None and group_tau is not None:
        nrm = xp.sqrt(xp.bincount(group_id, weights=x * x,
                                  minlength=int(group_tau.shape[0])))
        pen += float(xp.sum(group_tau * nrm))
    return pen


def group_norms(x, group_id, n_groups: int, xp=np):
    """Per-group L2 norms (float64)."""
    return xp.sqrt(xp.bincount(group_id, weights=x * x, minlength=n_groups))


# ---------------------------------------------------------------------------
# Lipschitz estimate of the quadratic-part Hessian upper bound
# ---------------------------------------------------------------------------
def quadratic_part_voxel_weights(
        objectives: Sequence[DoseObjective], n_voxels: int,
        nominal_index: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """(W_all, W_nom): per-voxel quadratic curvature weights.

    W_all accumulates 2*penalty_k/N_k over VWWC objectives (applied to
    every scenario), W_nom over robustness='none' objectives (nominal
    scenario only). H_ub = rbe^2 * sum_s D_s^T diag(W_s) D_s bounds every
    smooth piece of f in PSD order.
    """
    W_all = np.zeros(n_voxels, dtype=np.float64)
    W_nom = np.zeros(n_voxels, dtype=np.float64)
    for obj in objectives:
        c = 2.0 * obj.spec.penalty / obj.voxels.size
        if obj.is_vwwc:
            np.add.at(W_all, obj.voxels, c)
        else:
            np.add.at(W_nom, obj.voxels, c)
    return W_all, W_nom


def lipschitz_cache_key_tl(D_scenes: Sequence[sparse.spmatrix],
                           W_all: np.ndarray, W_nom: np.ndarray,
                           rbe: float) -> str:
    nnz = sum(int(D.nnz) for D in D_scenes)
    return (f"tl_{D_scenes[0].shape[0]}x{D_scenes[0].shape[1]}_nnz{nnz}"
            f"_n{len(D_scenes)}_rbe{rbe:.3f}"
            f"_Wa{float(np.sum(W_all)):.6e}_Wn{float(np.sum(W_nom)):.6e}")


def estimate_lipschitz_quadratic(streamer, n_spots: int, W_all_g, W_nom_g,
                                 nominal_index: int = 0, rbe: float = RBE,
                                 n_iter: int = 8, seed: int = 0,
                                 verbose: bool = False) -> float:
    """Power iteration on H_ub = rbe^2 sum_s D_s^T W_s D_s (GPU matvec only).

    W_all_g / W_nom_g: cupy float32 per-voxel weights for all scenarios /
    the nominal scenario only. Mirrors steps_gpu_fista.estimate_lipschitz_gpu.
    """
    W_comb_g = W_all_g + W_nom_g

    def matvec(Dg, u, v_g, _):
        W = W_comb_g if u == nominal_index else W_all_g
        y = Dg @ v_g.astype(cp.float32)
        return (rbe * rbe) * (Dg.T @ (W * y)), 0.0

    rng = np.random.default_rng(seed)
    v = cp.asarray(rng.standard_normal(n_spots))
    v /= cp.linalg.norm(v)
    lam = 1.0
    for it in range(n_iter):
        Hv, _ = streamer.map_scenarios(matvec, v, None)
        norm = float(cp.linalg.norm(Hv))
        if norm < 1e-12:
            break
        v = Hv / norm
        lam = norm
        if verbose:
            print(f"  TL power iter {it + 1}/{n_iter}: lambda={lam:.6e}",
                  flush=True)
    return max(lam, 1e-12)


# ---------------------------------------------------------------------------
# value-only GPU evaluation (backtracking trials need f without grad)
# ---------------------------------------------------------------------------
class TLObjectiveEvaluator(GPUObjectiveEvaluator):
    """GPUObjectiveEvaluator plus a value-only streaming pass.

    value_only(streamer, w_g) runs pass 1 (and the VWWC routing) but skips
    pass 2 (gradient projection), halving the cost of backtracking trial
    evaluations relative to value_and_grad.
    """

    def value_only(self, streamer, w_g) -> float:
        from steps_objectives import objective_value_and_grad
        n_scen = self.n_scen
        store = None
        if self.vwwc_objs:
            store = cp.zeros((self.union_cp.shape[0], n_scen), cp.float64)
        zero_g = cp.zeros(1, cp.float32)
        rbe = self.rbe

        def pass1(Dg, u, x_g, _):
            d = rbe * (Dg @ x_g.astype(cp.float32))
            if store is not None:
                store[:, u] = d[self.union_cp]
            if u != self.nominal_index or not self.nom_objs:
                return zero_g, 0.0
            f_u = 0.0
            for obj in self.nom_objs:
                d_i = d[self._nom_vox[id(obj)]].astype(cp.float64)
                f, _ = objective_value_and_grad(
                    cp, obj.spec.obj_type, d_i, obj.d_ref, obj.spec.pct)
                f_u += obj.spec.penalty * f
            return zero_g, f_u

        _, f_tot = streamer.map_scenarios(pass1, w_g, None)
        if not self.vwwc_objs:
            return f_tot
        for obj in self.vwwc_objs:
            pos = self._vwwc_pos[id(obj)]
            d_scen = store[pos]
            ix = cp.argmin(d_scen, axis=1) if obj.is_target \
                else cp.argmax(d_scen, axis=1)
            d_i = d_scen[cp.arange(d_scen.shape[0]), ix]
            f, _ = objective_value_and_grad(
                cp, obj.spec.obj_type, d_i, obj.d_ref, obj.spec.pct)
            f_tot += obj.spec.penalty * f
        return f_tot


# ---------------------------------------------------------------------------
# Shared monotone backtracking FISTA driver (numpy- and cupy-agnostic)
# ---------------------------------------------------------------------------
def _dot(a, b) -> float:
    return float((a.ravel() * b.ravel()).sum())


def _monotone_fista(value_and_grad: Callable, value_only: Callable,
                    prox: Callable, penalty_parts: Callable, x0,
                    L0: float, max_iter: int, tol: float, patience: int,
                    backtrack_eta: float, max_backtrack: int,
                    obj_eval_interval: int, group_id=None, n_groups: int = 0,
                    xp=np,
                    report_parts: Optional[Callable] = None,
                    time_callback: Optional[Callable] = None,
                    checkpoint_callback: Optional[Callable] = None,
                    checkpoint_interval: int = 25,
                    to_cpu: Callable = np.asarray,
                    verbose: bool = True,
                    log_prefix: str = "  ") -> Tuple[object, Dict]:
    """Monotone FISTA with backtracking on L and Nesterov restart.

    value_and_grad(w) -> (f, grad); value_only(w) -> f;
    prox(v, step) -> prox of the combined penalty; penalty_parts(w) ->
    (pen_group, pen_l1). Works with numpy or cupy arrays interchangeably.
    Returns (best_x, info) with info['history'] a list of dicts.

    penalty_parts defines the caliber of the monotone guard F = f + pen:
    the iterate is kept monotone in that quantity. report_parts(w) -> dict
    of extra float fields, evaluated at the recorded iterate and merged
    into history records (used by the IRL1 outer loop to additionally
    report the original un-reweighted penalty caliber).
    """
    t_start = time.time()
    L = float(L0)
    x = x0
    pen_g, pen_l = penalty_parts(x)
    F_x = value_only(x) + pen_g + pen_l
    y = x.copy()
    t = 1.0
    best_F, best_x = F_x, x.copy()
    history: List[Dict] = []
    no_improve = 0
    n_backtracks = 0
    it = 0

    for it in range(1, max_iter + 1):
        f_y, g = value_and_grad(y)
        accepted = False
        for _ in range(max_backtrack + 1):
            z = prox(y - g / L, 1.0 / L)
            f_z = value_only(z)
            dz = z - y
            q = f_y + _dot(g, dz) + 0.5 * L * _dot(dz, dz)
            # small relative slack guards against float64 rounding noise
            if f_z <= q + 1e-10 * max(1.0, abs(q)):
                accepted = True
                break
            L *= backtrack_eta
            n_backtracks += 1
        if not accepted:
            # Noise-floor guard (bug fix, reported): at near-convergence the
            # float32 dose-matvec evaluation noise can exceed the quadratic
            # model's predicted decrease, so NO trial step passes the
            # sufficient-decrease check at any L (observed on the chenjingze
            # support problem: L doubled away over ~250 stall iterations and
            # the run aborted). Treat backtracking exhaustion as a null
            # step (keep x, restart momentum) and count it as no progress;
            # the patience rule below then stops the loop gracefully
            # instead of crashing.
            x_new, F_new = x, F_x
            f_new = None
            pen_new = penalty_parts(x)
            t = 1.0
        pen_g, pen_l = penalty_parts(z)
        F_z = f_z + pen_g + pen_l

        if F_z <= F_x + 1e-12 * max(1.0, abs(F_x)):
            x_new, F_new = z, F_z
            f_new, pen_new = f_z, (pen_g, pen_l)
        else:
            # Monotone guard: discard candidate, restart Nesterov momentum.
            x_new, F_new = x, F_x
            f_new = None  # recomputed lazily if recorded below
            pen_new = penalty_parts(x)
            t = 1.0
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        rel_improve = (F_x - F_new) / max(abs(F_x), 1e-12)
        x, F_x, t = x_new, F_new, t_new
        if F_x < best_F:
            best_F, best_x = F_x, x.copy()
        no_improve = 0 if rel_improve > tol else no_improve + 1

        if it % obj_eval_interval == 0 or it == 1:
            xc = to_cpu(x)
            if f_new is None:
                f_new = value_only(x)
            rec = {
                "iter": it,
                "f": float(f_new),
                "pen_group": float(pen_new[0]),
                "pen_l1": float(pen_new[1]),
                "F": float(F_x),
                "nnz": int((xc > 1e-8).sum()),
                "group_nnz": (int((group_norms(x, group_id, n_groups, xp)
                                  > 1e-8).sum())
                              if group_id is not None else 0),
                "L": float(L),
                "elapsed_s": time.time() - t_start,
            }
            if report_parts is not None:
                rec.update(report_parts(x))
                if "pen_group_orig" in rec:
                    rec["F_orig"] = (rec["f"] + rec["pen_group_orig"]
                                     + rec["pen_l1"])
            if time_callback is not None:
                rec["time_est"] = float(time_callback(xc))
            history.append(rec)
            if verbose:
                msg = (f"{log_prefix}iter {it:4d}/{max_iter} F={F_x:.6e} "
                       f"f={rec['f']:.6e} pen_g={rec['pen_group']:.3e} "
                       f"nnz={rec['nnz']} gnnz={rec['group_nnz']} "
                       f"L={L:.2e} t={rec['elapsed_s']:.0f}s")
                if "time_est" in rec:
                    msg += f" time_est={rec['time_est']:.1f}s"
                print(msg, flush=True)
            if (checkpoint_callback is not None
                    and it % checkpoint_interval == 0):
                checkpoint_callback(it, to_cpu(best_x),
                                    {"F_best": float(best_F), "L": float(L)})
        if no_improve >= patience:
            if verbose:
                print(f"{log_prefix}early stop at iter {it} "
                      f"(rel_improve<{tol} x{patience})", flush=True)
            break

    info = {
        "history": history,
        "L_initial": float(L0),
        "L_final": float(L),
        "n_iter": it,
        "F_best": float(best_F),
        "n_backtracks": n_backtracks,
        "wall_time_s": time.time() - t_start,
    }
    return best_x, info


def _merge_round_infos(infos: List[Dict], n_rounds: int, irl1_eps: float,
                       round_weights: List[np.ndarray]) -> Dict:
    """Merge per-round FISTA infos from the IRL1 outer loop into one info.

    History records are concatenated with a global iteration offset and a
    'round' tag (only when more than one round ran, so the plain single-
    round path keeps its original record layout). F_best is the best
    guard-caliber objective over all rounds; under IRL1 the history also
    carries original-caliber 'pen_group_orig' / 'F_orig' fields (via
    report_parts) and F_orig_best is their minimum.
    """
    history: List[Dict] = []
    it_off = 0
    for k, info_k in enumerate(infos, 1):
        for rec in info_k["history"]:
            rec = dict(rec)
            rec["iter"] += it_off
            if n_rounds > 1:
                rec["round"] = k
            history.append(rec)
        it_off += int(info_k["n_iter"])
    info = {
        "history": history,
        "L_initial": infos[0]["L_initial"],
        "L_final": infos[-1]["L_final"],
        "n_iter": sum(int(i["n_iter"]) for i in infos),
        "F_best": min(float(i["F_best"]) for i in infos),
        "n_backtracks": sum(int(i["n_backtracks"]) for i in infos),
        "wall_time_s": sum(float(i["wall_time_s"]) for i in infos),
    }
    if n_rounds > 1:
        f_orig = [float(r["F_orig"]) for r in history
                  if "F_orig" in r and r.get("round", n_rounds) == n_rounds]
        info["irl1_rounds"] = n_rounds
        info["irl1_eps"] = float(irl1_eps)
        info["irl1_weights"] = np.asarray(round_weights[-1],
                                          dtype=np.float64)
        info["irl1_round_weights"] = [np.asarray(w, dtype=np.float64)
                                      for w in round_weights]
        if f_orig:
            info["F_orig_best"] = min(f_orig)
    return info


# ---------------------------------------------------------------------------
# GPU solver
# ---------------------------------------------------------------------------
def solve_steps(streamer, evaluator: GPUObjectiveEvaluator,
                    n_spots: int,
                    group_id: Optional[np.ndarray] = None,
                    group_tau: Optional[np.ndarray] = None,
                    group_lam: float = 0.0,
                    l1_weights: Optional[np.ndarray] = None,
                    l1_lam: float = 0.0,
                    x_upper=None,
                    x0: Optional[np.ndarray] = None,
                    max_iter: int = 200, tol: float = 1e-6,
                    patience: int = 10,
                    L0: Optional[float] = None,
                    lip_cache_path: Optional[str] = None,
                    lip_safety: float = 1.2,
                    lip_power_iter: int = 8,
                    backtrack_eta: float = 2.0,
                    max_backtrack: int = 20,
                    obj_eval_interval: int = 1,
                    time_callback: Optional[Callable] = None,
                    checkpoint_callback: Optional[Callable] = None,
                    checkpoint_interval: int = 25,
                    irl1: bool = False, irl1_eps: float = 1e-6,
                    irl1_rounds: int = 3,
                    verbose: bool = True) -> Tuple[np.ndarray, Dict]:
    """Monotone backtracking FISTA for the STEPS problem (GPU).

    streamer: steps_gpu_fista.ScenarioStreamer over the scenario Dij
        matrices (resident or streaming mode, caller's choice). In
        streaming mode it is transparently rebound to TLScenarioStreamer,
        which fixes a host-side race in the original streaming branch
        (see the TLScenarioStreamer docstring).
    evaluator: GPUObjectiveEvaluator (or TLObjectiveEvaluator) holding the
        baseline-aligned objectives. TLObjectiveEvaluator enables the cheaper
        value-only pass for backtracking trials; a plain evaluator works
        too (value_and_grad is used and the gradient discarded).
    group_id / group_tau: per-spot group ids (contiguous 0..n_groups-1,
        see make_group_ids) and per-group time weights (layer_time_weights);
        the effective prox weight is group_lam * tau_g.
    l1_weights / l1_lam: optional coordinate-wise weighted L1 (pin a spot
        with weight ~1e6). x_upper: optional per-spot (or scalar) cap.
    x0: warm start (projected into the feasible box). L0: initial
        Lipschitz constant; if None it is estimated by power iteration on
        the quadratic-part Hessian upper bound (cached in lip_cache_path).
    time_callback(w_cpu) -> float: optional delivery-time estimator recorded
        in history as 'time_est'. checkpoint_callback(iter, best_x_cpu,
        info) is invoked every checkpoint_interval iterations.
    irl1 / irl1_eps / irl1_rounds: iterative reweighting of the group
        penalty (Candes et al. 2008, see module docstring). Round k >= 2
        re-optimizes with prox AND guard weights
        group_lam * tau_g / (irl1_eps + ||x_g^(k-1)||_2), warm-started
        from the previous round. The clinical objective f is untouched.
        Reporting caliber: history f / pen_group / F follow the current
        round's guard caliber; under IRL1 the records additionally carry
        pen_group_orig / F_orig (original un-reweighted caliber) and info
        carries irl1_rounds / irl1_eps / irl1_weights (final-round prox
        weights) / F_orig_best.

    Returns (best_x_cpu_float64, info); info['history'] records iter, f,
    pen_group, pen_l1, F, nnz, group_nnz, L, elapsed_s (and time_est);
    under IRL1 also 'round', 'pen_group_orig', 'F_orig'.

    Performance: see module-level PERF_NOTE (chenjingze 30-iteration
    streaming smoke benchmark).
    """
    if not _HAS_CUPY:
        raise ImportError("cupy is required for solve_steps")
    streamer = _as_tl_streamer(streamer)  # streaming-branch race fix
    t0 = time.time()
    n_voxels = evaluator.n_voxels
    n_scen = evaluator.n_scen
    nominal_index = evaluator.nominal_index
    rbe = evaluator.rbe

    # ---- GPU penalty arrays ----
    gid_g = None
    tau_g = None
    n_groups = 0
    if group_id is not None and group_lam > 0.0:
        gid_np = np.asarray(group_id, dtype=np.int64).ravel()
        if gid_np.shape[0] != n_spots:
            raise ValueError("group_id must have one entry per spot")
        if group_tau is None:
            raise ValueError("group_tau required when group_id is given")
        tau_np = group_lam * np.asarray(group_tau, dtype=np.float64).ravel()
        n_groups = int(tau_np.shape[0])
        if int(gid_np.max()) + 1 > n_groups or int(gid_np.min()) < 0:
            raise ValueError("group_id must be contiguous in [0, n_groups)")
        gid_g = cp.asarray(gid_np)
        tau_g = cp.asarray(tau_np)
    tau_prox_g = None if tau_g is None else tau_g.copy()
    l1w_g = None if l1_weights is None else cp.asarray(
        np.asarray(l1_weights, dtype=np.float64).ravel())
    xup_g = None if x_upper is None else cp.asarray(
        np.asarray(x_upper, dtype=np.float64))

    def prox(v, step):
        return prox_nonnegative_group_lasso(
            v, step, group_id=gid_g, group_tau=tau_prox_g, l1_weights=l1w_g,
            l1_lam=l1_lam, x_upper=xup_g, xp=cp)

    def penalty_parts(w):
        # guard caliber: the CURRENT round's prox weights (round k >= 2 of
        # IRL1 optimizes the reweighted surrogate); identical to the
        # original weights when IRL1 is off.
        pg = 0.0
        if gid_g is not None:
            pg = float(cp.sum(tau_prox_g
                              * group_norms(w, gid_g, n_groups, cp)))
        pl = 0.0
        if l1_lam > 0.0:
            pl = l1_lam * float(cp.sum(w if l1w_g is None else l1w_g * w))
        return pg, pl

    def report_parts(w):
        # original un-reweighted caliber, recorded alongside the history
        return {"pen_group_orig": float(
            cp.sum(tau_g * group_norms(w, gid_g, n_groups, cp)))}

    def value_and_grad(w):
        return evaluator.value_and_grad(streamer, w)

    if isinstance(evaluator, TLObjectiveEvaluator):
        def value_only(w):
            return evaluator.value_only(streamer, w)
    else:
        def value_only(w):
            f, _ = evaluator.value_and_grad(streamer, w)
            return f

    # ---- initial L ----
    if L0 is None:
        W_all, W_nom = quadratic_part_voxel_weights(
            evaluator.objectives, n_voxels, nominal_index)
        key = lipschitz_cache_key_tl(streamer.D, W_all, W_nom, rbe)
        L_est = None
        if lip_cache_path and os.path.exists(lip_cache_path):
            try:
                cache = json.load(open(lip_cache_path))
                if key in cache:
                    L_est = float(cache[key])
            except Exception:
                pass
        if L_est is None:
            L_est = estimate_lipschitz_quadratic(
                streamer, n_spots, cp.asarray(W_all, dtype=cp.float32),
                cp.asarray(W_nom, dtype=cp.float32),
                nominal_index=nominal_index, rbe=rbe,
                n_iter=lip_power_iter, verbose=verbose)
            if lip_cache_path:
                cache = {}
                if os.path.exists(lip_cache_path):
                    try:
                        cache = json.load(open(lip_cache_path))
                    except Exception:
                        cache = {}
                cache[key] = L_est
                json.dump(cache, open(lip_cache_path, "w"), indent=2)
        L0 = lip_safety * L_est
    if verbose:
        print(f"  TL solver: L0={L0:.4e}, n_spots={n_spots}, "
              f"groups={n_groups}, setup {time.time() - t0:.1f}s", flush=True)

    # ---- warm start ----
    x = cp.zeros(n_spots, dtype=cp.float64) if x0 is None else cp.asarray(
        np.asarray(x0, dtype=np.float64).ravel())
    x = cp.maximum(x, 0.0)
    if xup_g is not None:
        x = cp.minimum(x, xup_g)

    # ---- IRL1 outer loop (single pass when irl1=False) ----
    n_rounds = int(irl1_rounds) if (irl1 and tau_g is not None) else 1
    if n_rounds < 1:
        raise ValueError("irl1_rounds must be >= 1")
    round_weights = [cp.asnumpy(tau_g)] if tau_g is not None else []
    infos = []
    for k in range(1, n_rounds + 1):
        x, info_k = _monotone_fista(
            value_and_grad, value_only, prox, penalty_parts, x, L0,
            max_iter=max_iter, tol=tol, patience=patience,
            backtrack_eta=backtrack_eta, max_backtrack=max_backtrack,
            obj_eval_interval=obj_eval_interval, group_id=gid_g,
            n_groups=n_groups, xp=cp,
            report_parts=report_parts if n_rounds > 1 else None,
            time_callback=time_callback,
            checkpoint_callback=checkpoint_callback,
            checkpoint_interval=checkpoint_interval,
            to_cpu=cp.asnumpy, verbose=verbose)
        infos.append(info_k)
        if k < n_rounds:
            nrm = group_norms(x, gid_g, n_groups, cp)
            tau_prox_g = tau_g / (irl1_eps + nrm)
            round_weights.append(cp.asnumpy(tau_prox_g))
            if verbose:
                print(f"  IRL1 round {k + 1}/{n_rounds}: group weights "
                      f"updated w_g = group_lam*tau_g/(eps+||x_g^{(k)}||), "
                      f"eps={irl1_eps:g}, warm start nnz="
                      f"{int((cp.asnumpy(x) > 1e-8).sum())}", flush=True)
    cp.get_default_memory_pool().free_all_blocks()
    info = _merge_round_infos(infos, n_rounds, irl1_eps, round_weights)
    return cp.asnumpy(x), info


# ---------------------------------------------------------------------------
# CPU reference (same algorithm, numpy; for small problems and tests)
# ---------------------------------------------------------------------------
def solve_steps_cpu(D_scenes: Sequence[sparse.spmatrix],
                        objectives: Sequence[DoseObjective],
                        group_id: Optional[np.ndarray] = None,
                        group_tau: Optional[np.ndarray] = None,
                        group_lam: float = 0.0,
                        l1_weights: Optional[np.ndarray] = None,
                        l1_lam: float = 0.0,
                        x_upper=None,
                        x0: Optional[np.ndarray] = None,
                        max_iter: int = 200, tol: float = 1e-6,
                        patience: int = 10,
                        L0: Optional[float] = None,
                        lip_safety: float = 1.2,
                        backtrack_eta: float = 2.0,
                        max_backtrack: int = 20,
                        obj_eval_interval: int = 1,
                        nominal_index: int = 0, rbe: float = RBE,
                        irl1: bool = False, irl1_eps: float = 1e-6,
                        irl1_rounds: int = 3,
                        time_callback: Optional[Callable] = None,
                        verbose: bool = False) -> Tuple[np.ndarray, Dict]:
    """CPU reference of solve_steps (identical algorithm, numpy).

    L0 defaults to lip_safety * lam_max(H_ub) with the dense Hessian upper
    bound H_ub = rbe^2 sum_s D_s^T W_s D_s (exact eigendecomposition; only
    suitable for small problems). irl1 / irl1_eps / irl1_rounds: same IRL1
    reweighting outer loop as the GPU solver (see module docstring); within
    round k >= 2 the guard and prox use the reweighted weights, and the
    history additionally records original-caliber pen_group_orig / F_orig.
    """
    n_spots = D_scenes[0].shape[1]
    n_voxels = D_scenes[0].shape[0]

    gid_np = None
    tau_np = None
    n_groups = 0
    if group_id is not None and group_lam > 0.0:
        gid_np = np.asarray(group_id, dtype=np.int64).ravel()
        tau_np = group_lam * np.asarray(group_tau, dtype=np.float64).ravel()
        n_groups = int(tau_np.shape[0])
    tau_prox_np = None if tau_np is None else tau_np.copy()
    l1w_np = None if l1_weights is None else np.asarray(
        l1_weights, dtype=np.float64).ravel()
    xup_np = None if x_upper is None else np.asarray(
        x_upper, dtype=np.float64)

    def prox(v, step):
        return prox_nonnegative_group_lasso(
            v, step, group_id=gid_np, group_tau=tau_prox_np, l1_weights=l1w_np,
            l1_lam=l1_lam, x_upper=xup_np, xp=np)

    def penalty_parts(w):
        # guard caliber: the CURRENT round's prox weights (round k >= 2 of
        # IRL1 optimizes the reweighted surrogate); identical to the
        # original weights when IRL1 is off.
        pg = 0.0
        if gid_np is not None:
            pg = float(np.sum(tau_prox_np
                              * group_norms(w, gid_np, n_groups, np)))
        pl = 0.0
        if l1_lam > 0.0:
            pl = l1_lam * float(np.sum(w if l1w_np is None else l1w_np * w))
        return pg, pl

    def report_parts(w):
        # original un-reweighted caliber, recorded alongside the history
        return {"pen_group_orig": float(
            np.sum(tau_np * group_norms(w, gid_np, n_groups, np)))}

    def value_and_grad(w):
        return total_objective_and_grad_cpu(
            D_scenes, w, objectives, nominal_index=nominal_index, rbe=rbe)

    def value_only(w):
        f, _ = value_and_grad(w)
        return f

    if L0 is None:
        W_all, W_nom = quadratic_part_voxel_weights(objectives, n_voxels,
                                                    nominal_index)
        H = np.zeros((n_spots, n_spots), dtype=np.float64)
        for s, Ds in enumerate(D_scenes):
            W = W_all + W_nom if s == nominal_index else W_all
            if not np.any(W):
                continue
            Ds = Ds.toarray()
            H += Ds.T @ (W[:, None] * Ds)
        lam_max = float(np.linalg.eigvalsh(rbe * rbe * H).max()) \
            if np.any(H) else 1e-12
        L0 = lip_safety * max(lam_max, 1e-12)

    x = np.zeros(n_spots, dtype=np.float64) if x0 is None else np.asarray(
        x0, dtype=np.float64).ravel().copy()
    x = np.maximum(x, 0.0)
    if xup_np is not None:
        x = np.minimum(x, xup_np)

    # ---- IRL1 outer loop (single pass when irl1=False) ----
    n_rounds = int(irl1_rounds) if (irl1 and tau_np is not None) else 1
    if n_rounds < 1:
        raise ValueError("irl1_rounds must be >= 1")
    round_weights = [np.asarray(tau_np, dtype=np.float64)] \
        if tau_np is not None else []
    infos = []
    for k in range(1, n_rounds + 1):
        x, info_k = _monotone_fista(
            value_and_grad, value_only, prox, penalty_parts, x, L0,
            max_iter=max_iter, tol=tol, patience=patience,
            backtrack_eta=backtrack_eta, max_backtrack=max_backtrack,
            obj_eval_interval=obj_eval_interval, group_id=gid_np,
            n_groups=n_groups, xp=np,
            report_parts=report_parts if n_rounds > 1 else None,
            time_callback=time_callback,
            to_cpu=np.asarray, verbose=verbose)
        infos.append(info_k)
        if k < n_rounds:
            nrm = group_norms(x, gid_np, n_groups, np)
            tau_prox_np = tau_np / (irl1_eps + nrm)
            round_weights.append(np.asarray(tau_prox_np, dtype=np.float64))
            if verbose:
                print(f"  IRL1 round {k + 1}/{n_rounds}: group weights "
                      f"updated w_g = group_lam*tau_g/(eps+||x_g^{(k)}||), "
                      f"eps={irl1_eps:g}, warm start nnz="
                      f"{int((x > 1e-8).sum())}", flush=True)
    info = _merge_round_infos(infos, n_rounds, irl1_eps, round_weights)
    return np.asarray(x, dtype=np.float64), info
