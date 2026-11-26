"""
GPU-accelerated robust QP solver (monotone FISTA) for SCULPT.

Same objective as the reference QP solver:
    min_{x >= 0}  sum_u p_u * 0.5 * ||D_u x - d_pres||^2_W  +  lambda_l1 * ||x||_1

Strategy:
  - Scenario Dij matrices (CSR float32, ~8.3 GB each) do NOT fit in VRAM as a
    whole (124 GB), so they are streamed one at a time through a pinned-memory
    double buffer: a prefetch thread copies scenario u+1 (mmap -> pinned,
    multithreaded) and queues its async H2D upload while the GPU computes on
    scenario u. SpMV itself is ~15 ms; the pipeline hides the transfer.
  - Iterate vectors (n_spots ~ 95k) live on the GPU in float64; gradient is
    accumulated in float64 from float32 per-scenario contributions.
  - One Lipschitz estimate per problem, optionally cached to disk. Because the
    restricted Hessian of any column subset (with W-zero rows dropped) is a
    principal submatrix of the full H, the full-problem L is a valid
    conservative step size for all downstream subproblems (CPAS re-opt,
    polish) -- estimate once, reuse.

Requires CuPy. Falls back to nothing: callers decide CPU/GPU explicitly.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

import cupy as cp
from cupyx.scipy import sparse as csp

try:
    from cupyx import empty_pinned as _empty_pinned
except Exception:  # very old cupy: plain numpy staging (slower H2D)
    def _empty_pinned(shape, dtype):
        return np.empty(shape, dtype)


# ------------------------------------------------------------ GPU streaming
class ScenarioStreamer:
    """Streams scenario CSR matrices through pinned double buffers to the GPU.

    Usage: map_scenarios(fn, x_g, extra_g) runs
        fn(D_gpu, u, x_g, extra_g) -> (grad_u_gpu, f_u_float)
    for every scenario u (in order) and returns (sum_grad_float64, sum_f).
    """

    def __init__(self, D_scenes: List[sparse.csr_matrix],
                 n_copy_threads: int = 6, resident_bytes: float = 25e9,
                 verbose: bool = False):
        self.D = [Du.tocsr() for Du in D_scenes]
        self.n_scen = len(self.D)
        self.n_copy_threads = n_copy_threads
        self.verbose = verbose
        total = sum(int(Du.nnz) for Du in self.D) * 8
        self.resident_mode = total < resident_bytes
        self._resident: Optional[list] = None
        max_nnz = max(int(Du.nnz) for Du in self.D)
        n_rows = self.D[0].shape[0]
        idt = self.D[0].indices.dtype
        pdt = self.D[0].indptr.dtype
        # two slots: pinned staging + gpu buffers (streaming mode only)
        self.pin = [(_empty_pinned(max_nnz, np.float32),
                     _empty_pinned(max_nnz, idt),
                     _empty_pinned(n_rows + 1, pdt)) for _ in range(2)]
        self.evt_compute = [cp.cuda.Event() for _ in range(self.n_scen)]
        self.evt_ready = [cp.cuda.Event() for _ in range(self.n_scen)]
        self.stream = cp.cuda.Stream(non_blocking=True)
        self._copy_pool = ThreadPoolExecutor(max_workers=n_copy_threads)
        if not self.resident_mode:
            self.gpu = [(cp.empty(max_nnz, cp.float32),
                         cp.empty(max_nnz, idt),
                         cp.empty(n_rows + 1, pdt)) for _ in range(2)]

    def _copy_to_pinned(self, u: int, slot: int):
        """mmap -> pinned, multithreaded slices (numpy releases the GIL)."""
        Du = self.D[u]
        dsts = self.pin[slot]
        srcs = (Du.data, Du.indices, Du.indptr)
        jobs = []
        for dst, src in zip(dsts, srcs):
            n = src.shape[0]
            bounds = np.linspace(0, n, self.n_copy_threads + 1).astype(np.int64)
            for i in range(self.n_copy_threads):
                lo, hi = int(bounds[i]), int(bounds[i + 1])
                jobs.append((dst[lo:hi], src[lo:hi]))
        list(self._copy_pool.map(lambda a: np.copyto(a[0], a[1]), jobs))

    def map_scenarios(self, fn: Callable, x_g, extra_g):
        grad = cp.zeros(x_g.shape[0], dtype=cp.float64)
        f_tot = 0.0
        if self.resident_mode:
            if self._resident is None:
                self._resident = []
                for u, Du in enumerate(self.D):
                    self._copy_to_pinned(u, 0)
                    pd, pi, pp = self.pin[0]
                    gd = cp.asarray(pd[:Du.nnz])
                    gi = cp.asarray(pi[:Du.nnz])
                    gp = cp.asarray(pp[:Du.shape[0] + 1])
                    # pinned H2D copies are async: without this sync the next
                    # scenario's _copy_to_pinned would overwrite the staging
                    # buffer while the copy is still in flight (data race)
                    cp.cuda.Stream.null.synchronize()
                    self._resident.append(csp.csr_matrix(
                        (gd, gi, gp), shape=Du.shape))
            cp.cuda.Stream.null.synchronize()
            for u, Dg in enumerate(self._resident):
                g_u, f_u = fn(Dg, u, x_g, extra_g)
                grad += g_u.astype(cp.float64)
                f_tot += float(f_u)
            return grad, f_tot

        ready_q: "queue.Queue[int]" = queue.Queue()
        started_q: "queue.Queue[int]" = queue.Queue()

        def prefetch():
            for u in range(self.n_scen):
                slot = u % 2
                if u >= 2:
                    started_q.get()              # main took u-2 ...
                    self.evt_compute[u - 2].synchronize()  # ... and finished it
                self._copy_to_pinned(u, slot)
                srcs = (self.D[u].data, self.D[u].indices, self.D[u].indptr)
                for g_arr, p_arr, src in zip(self.gpu[slot], self.pin[slot], srcs):
                    g_arr[:src.shape[0]].set(p_arr[:src.shape[0]], self.stream)
                self.evt_ready[u].record(self.stream)
                ready_q.put(u)

        th = threading.Thread(target=prefetch, daemon=True)
        th.start()
        cp.cuda.Stream.null.synchronize()   # x_g may be written on default stream
        for _ in range(self.n_scen):
            u = ready_q.get()
            slot = u % 2
            Du = self.D[u]
            # The csr_matrix constructor validates indptr[-1] on the legacy
            # default stream, which is not ordered against self.stream: make
            # the default stream wait for this scenario's H2D copies first,
            # otherwise it may read the slot's previous tenant (race).
            cp.cuda.Stream.null.wait_event(self.evt_ready[u])
            gd, gi, gp = self.gpu[slot]
            Dg = csp.csr_matrix((gd[:Du.nnz], gi[:Du.nnz], gp[:Du.shape[0] + 1]),
                                shape=Du.shape)
            with self.stream:
                g_u, f_u = fn(Dg, u, x_g, extra_g)
                grad += g_u.astype(cp.float64)
            self.stream.synchronize()       # non-blocking stream: explicit sync
            f_tot += float(f_u)             # (also paces the prefetch pipeline)
            self.evt_compute[u].record(self.stream)
            started_q.put(u)
        th.join()
        self.stream.synchronize()
        return grad, f_tot


def _make_fns(W_g, d_g, p: float,
              oar_mask_g=None, oar_threshold: float = 0.0, oar_weight: float = 0.0):
    """Gradient/objective closures for grad-and-value at a point.

    Optional OAR max-dose penalty (nominal scenario only):
        pen = 0.5 * oar_weight * sum_v max(0, (D_0 x)_v - oar_threshold)^2
    applied to rows indexed by oar_mask_g.
    """
    use_oar = (oar_mask_g is not None and oar_mask_g.size > 0 and oar_weight > 0.0)

    def grad_obj(Dg, u, x_g, _):
        r = Dg @ x_g.astype(cp.float32)
        r = r - d_g
        f_u = 0.5 * p * cp.sum(W_g * r * r)
        g_u = p * (Dg.T @ (W_g * r))
        if use_oar and u == 0:
            r_oar = r[oar_mask_g] - oar_threshold
            r_oar_clip = cp.maximum(r_oar, 0.0)
            f_u += 0.5 * oar_weight * cp.sum(r_oar_clip * r_oar_clip)
            q = cp.zeros_like(r)
            q[oar_mask_g] = oar_weight * r_oar_clip
            g_u += Dg.T @ q
        return g_u, f_u

    def grad_only(Dg, u, x_g, _):
        r = Dg @ x_g.astype(cp.float32) - d_g
        g_u = p * (Dg.T @ (W_g * r))
        if use_oar and u == 0:
            r_oar = r[oar_mask_g] - oar_threshold
            r_oar_clip = cp.maximum(r_oar, 0.0)
            q = cp.zeros_like(r)
            q[oar_mask_g] = oar_weight * r_oar_clip
            g_u += Dg.T @ q
        return g_u, 0.0

    return grad_obj, grad_only


# ------------------------------------------------------------ Lipschitz
def _matvec_H(Dg, u, v_g, pW_g):
    """p_u * D_u^T W D_u v  (p*W passed as `extra`)."""
    y = Dg @ v_g.astype(cp.float32)
    return Dg.T @ (pW_g * y), 0.0


def estimate_lipschitz_gpu(streamer: ScenarioStreamer, n_spots: int,
                           W_g, p: float, n_iter: int = 5, seed: int = 0,
                           verbose: bool = True) -> float:
    """Power iteration on H = sum_u p_u D_u^T W D_u (GPU matvec only)."""
    rng = np.random.default_rng(seed)
    v = cp.asarray(rng.standard_normal(n_spots))
    v /= cp.linalg.norm(v)
    lam = 1.0
    pW_g = p * W_g
    for it in range(n_iter):
        Hv, _ = streamer.map_scenarios(_matvec_H, v, pW_g)
        norm = float(cp.linalg.norm(Hv))
        if norm < 1e-12:
            break
        v = Hv / norm
        lam = norm
        if verbose:
            print(f"  power iter {it + 1}/{n_iter}: lambda={lam:.6e}", flush=True)
    return max(lam, 1e-12)


def lipschitz_cache_key(D_scenes, W_diag, p: float) -> str:
    nnz = sum(int(Du.nnz) for Du in D_scenes)
    return (f"{D_scenes[0].shape[0]}x{D_scenes[0].shape[1]}_nnz{nnz}"
            f"_n{len(D_scenes)}_p{p:.6e}_W{float(np.sum(W_diag)):.6e}")


# ------------------------------------------------------------ solver
def solve_robust_qp_gpu(D_scenes: List[sparse.csr_matrix], W_diag: np.ndarray,
                        d_pres: np.ndarray, lambda_reg: float = 1e-3,
                        p_u: Optional[np.ndarray] = None,
                        max_iter: int = 100, tol: float = 1e-5,
                        x0: Optional[np.ndarray] = None,
                        n_copy_threads: int = 6,
                        L_cached: Optional[float] = None,
                        lip_cache_path: Optional[str] = None,
                        obj_eval_interval: int = 5, patience: int = 4,
                        verbose: bool = True,
                        checkpoint_path: Optional[str] = None,
                        l1_weights: Optional[np.ndarray] = None,
                        group_lam: float = 0.0,
                        group_ids: Optional[np.ndarray] = None,
                        n_groups: int = 0,
                        oar_mask: Optional[np.ndarray] = None,
                        oar_threshold: float = 0.0,
                        oar_weight: float = 0.0,
                        x_lower: float = 0.0,
                        x_upper: Optional[float] = None,
                        resident_bytes: float = float(
                            os.environ.get("STEPS_RESIDENT_BYTES", "25000000000.0")),
                        ) -> Tuple[np.ndarray, List[Tuple[int, float]]]:
    """Monotone FISTA on GPU. Returns (x_star_cpu_float64, obj_history).

    Objective: sum_u p_u * 0.5 * ||D_u x - d||^2_W
               + lambda_reg * sum_i w_i |x_i|        (w = l1_weights, default 1)
               + group_lam * sum_g ||x_g||_2        (beam group sparsity)
               + 0.5 * oar_weight * sum_{v in oar_mask} max(0, (D_0 x)_v - threshold)^2
               + I_{[x_lower, x_upper]}(x)          (box constraints)
    Prox per iteration (exact for this tree-structured penalty):
    elementwise weighted soft-threshold, then optional box projection
    [x_lower, x_upper], then block soft-threshold per group.
    Non-negativity is enforced by x_lower >= 0.
    """
    n_scen = len(D_scenes)
    n_spots = D_scenes[0].shape[1]
    p = float(p_u[0]) if p_u is not None else 1.0 / n_scen
    W = np.maximum(np.asarray(W_diag, dtype=np.float32), 0.0)
    d = np.asarray(d_pres, dtype=np.float32)

    t0 = time.time()
    streamer = ScenarioStreamer(D_scenes, n_copy_threads=n_copy_threads,
                                resident_bytes=resident_bytes)
    W_g = cp.asarray(W)
    d_g = cp.asarray(d)
    oar_mask_g = None
    if oar_mask is not None and oar_mask.size > 0 and oar_weight > 0.0:
        oar_mask_g = cp.asarray(oar_mask, dtype=cp.int64)
    grad_obj, grad_only = _make_fns(W_g, d_g, p, oar_mask_g,
                                    oar_threshold, oar_weight)
    l1w_g = None if l1_weights is None else cp.asarray(
        np.asarray(l1_weights, dtype=np.float64))
    gid_g = None
    if group_lam > 0.0:
        assert group_ids is not None and n_groups > 0
        gid_g = cp.asarray(np.asarray(group_ids), dtype=cp.int64)
    if verbose:
        print(f"  streamer ready, setup {time.time() - t0:.1f}s", flush=True)

    # ---- Lipschitz (cached) ----
    L = None
    key = lipschitz_cache_key(D_scenes, W_diag, p)
    if L_cached is not None:
        L = float(L_cached)
    elif lip_cache_path and os.path.exists(lip_cache_path):
        try:
            cache = json.load(open(lip_cache_path))
            if key in cache:
                L = float(cache[key])
        except Exception:
            pass
    if L is None:
        L = estimate_lipschitz_gpu(streamer, n_spots, W_g, p, n_iter=5,
                                   verbose=verbose) * 1.5
        if lip_cache_path:
            cache = {}
            if os.path.exists(lip_cache_path):
                try:
                    cache = json.load(open(lip_cache_path))
                except Exception:
                    cache = {}
            cache[key] = L
            json.dump(cache, open(lip_cache_path, "w"), indent=2)
    if verbose:
        print(f"  Lipschitz L={L:.4e}, step={1 / L:.3e}", flush=True)

    x = cp.zeros(n_spots, dtype=cp.float64) if x0 is None \
        else cp.asarray(np.asarray(x0, dtype=np.float64))
    # Project warm start into feasible box before starting.
    if x_upper is not None:
        x = cp.minimum(cp.maximum(x, x_lower), x_upper)
    y = x.copy()
    t = 1.0
    best_f, best_x = np.inf, x.copy()
    history: List[Tuple[int, float]] = []
    no_improve = 0

    def prox(z):
        """Weighted soft-threshold + box projection + beam block soft-threshold."""
        thr = (lambda_reg / L) if l1w_g is None else (lambda_reg * l1w_g / L)
        xn = cp.maximum(cp.sign(z) * cp.maximum(cp.abs(z) - thr, 0.0), 0.0)
        if x_upper is not None:
            xn = cp.minimum(cp.maximum(xn, x_lower), x_upper)
        if gid_g is not None:
            nrm = cp.sqrt(cp.bincount(gid_g, weights=xn * xn,
                                      minlength=n_groups))
            scale = cp.maximum(1.0 - (group_lam / L)
                               / cp.maximum(nrm, 1e-30), 0.0)
            xn = xn * scale[gid_g]
            # Box must be re-applied after group shrinkage can push values up.
            if x_upper is not None:
                xn = cp.minimum(cp.maximum(xn, x_lower), x_upper)
        return xn

    def penalty(xv):
        pen = lambda_reg * float(xv.sum() if l1w_g is None
                                 else (l1w_g * xv).sum())
        if gid_g is not None:
            pen += group_lam * float(cp.sqrt(cp.bincount(
                gid_g, weights=xv * xv, minlength=n_groups)).sum())
        return pen

    for it in range(1, max_iter + 1):
        g, _ = streamer.map_scenarios(grad_only, y, None)
        x_new = prox(y - g / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x, t = x_new, t_new

        if it % obj_eval_interval == 0 or it == 1:
            _, f_smooth = streamer.map_scenarios(grad_obj, x, None)
            f = f_smooth + penalty(x)
            history.append((it, f))
            if f > best_f:
                L *= 2.0
                x = best_x.copy()
                y = x.copy()
                t = 1.0
                if verbose:
                    print(f"  iter {it:4d}: f increased, restart L={L:.3e}",
                          flush=True)
                history.append((it, best_f))
                continue
            rel_improve = ((best_f - f) / max(abs(best_f), 1e-12)
                           if np.isfinite(best_f) else np.inf)
            if f < best_f:
                best_f, best_x = f, x.copy()
            no_improve = 0 if rel_improve > tol else no_improve + 1
            if checkpoint_path:
                np.save(checkpoint_path, cp.asnumpy(best_x))
            if verbose:
                print(f"  iter {it:4d}/{max_iter} f={f:.6e} best={best_f:.6e} "
                      f"nnz={int((x > 1e-6).sum())} t={time.time() - t0:.0f}s",
                      flush=True)
            if no_improve >= patience:
                print(f"  early stop at iter {it} (rel_improve<{tol} x{patience})",
                      flush=True)
                break

    cp.get_default_memory_pool().free_all_blocks()
    return cp.asnumpy(best_x), history


def kkt_residual_l1_gpu(D_scenes, x, d_pres, W_diag, lambda_reg, p_u,
                        n_copy_threads: int = 6,
                        resident_bytes: float = 0.0) -> Dict:
    """KKT residual definition (same as the reference QP solver)."""
    n_scen = len(D_scenes)
    p = float(p_u[0]) if p_u is not None else 1.0 / n_scen
    W = np.maximum(np.asarray(W_diag, dtype=np.float32), 0.0)
    d = np.asarray(d_pres, dtype=np.float32)
    streamer = ScenarioStreamer(D_scenes, n_copy_threads=n_copy_threads,
                                resident_bytes=resident_bytes)
    W_g, d_g = cp.asarray(W), cp.asarray(d)
    _, grad_only = _make_fns(W_g, d_g, p)
    g, _ = streamer.map_scenarios(grad_only, cp.asarray(np.asarray(x, np.float64)), None)
    gb, _ = streamer.map_scenarios(grad_only, cp.zeros(x.shape[0], cp.float64), None)
    g, gb = cp.asnumpy(g), cp.asnumpy(gb)
    viol = np.where(x > 1e-10, np.abs(g + lambda_reg),
                    np.maximum(-(g + lambda_reg), 0.0))
    scale = max(float(np.abs(gb).max()), 1e-12)
    return {"kkt_inf_norm": float(viol.max()), "kkt_2norm": float(np.linalg.norm(viol)),
            "grad_scale_inf": scale, "kkt_inf_rel": float(viol.max() / scale),
            "is_converged": bool(viol.max() / scale < 1e-2)}
