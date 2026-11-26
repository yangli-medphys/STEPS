"""
SCULPT MVE-6: full pipeline assembly and evaluation.

Flow:
  1. load data (MVE-0)
  2. full robust QP (MVE-1 result reused from results/mve1_qp_solver/x_star.npz)
  3. CPAS active set (B1 + cold-voxel coverage + endpoint protection)
  4. re-optimize on CPAS set (FISTA warm start)
  5. robust Hessian + Cholesky inverse on CPAS set (MVE-2, GPU optional)
  6. three-level elimination (MVE-5 functions, full-scale parameters)
  7. final polish QP on retained set (OSQP)
  8. evaluation + artifacts

Hard constraints: nominal CTV D95 >= 97.2%, worst-case CTV D95 >= 95.5%.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from steps_data_loader import (
    build_index_mapping, evaluate_dvh, extract_ctv_mask, load_aux, load_dij_fast,
    reconstruct_dose,
)

OUT = "results/mve6_full_pipeline"
LAMBDA_REG = 1e-4


# ---------------------------------------------------------------- cached reduced matrices
def _cached_reduced(D_list: List[sparse.csr_matrix], rows: np.ndarray,
                    cols: np.ndarray, cache_name: str,
                    cache_dir: str = "results/cache") -> List[sparse.csr_matrix]:
    """Return [D[rows][:, cols] for D in D_list], optionally caching to disk."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{cache_name}_r{rows.size}_c{cols.size}"
    paths = [os.path.join(cache_dir, f"{tag}_{u}.npz") for u in range(len(D_list))]
    out = []
    for u, (D, p) in enumerate(zip(D_list, paths)):
        if os.path.exists(p):
            out.append(sparse.load_npz(p))
        else:
            R = D[rows, :][:, cols].tocsr().astype(np.float32, copy=False)
            sparse.save_npz(p, R)
            out.append(R)
    return out


# ---------------------------------------------------------------- CPAS
def select_active_set_cpas(x_full: np.ndarray,
                           D_nom: sparse.csr_matrix,
                           aux: Dict, idx: Dict, B1: int = 35000,
                           tau: float = 1e-6, k: int = 8,
                           protect_endpoints: bool = True,
                           verbose: bool = True,
                           D_scenes_ctv: List[sparse.csr_matrix] = None
                           ) -> np.ndarray:
    """Coverage-Preserving Active Set.

    By default coverage is computed on the nominal scenario only.  If
    D_scenes_ctv is provided (list of CTV-row submatrices for one or more
    robust scenarios), a voxel is considered covered only when it receives
    at least k contributions in *every* provided scenario.  This yields an
    active set that is robust to setup/range errors.
    """
    # ---- cache active set (same x_star + params => same active set) ----
    cache_dir = os.path.join("results", "cache", "cpas")
    os.makedirs(cache_dir, exist_ok=True)
    robust_flag = 1 if D_scenes_ctv is not None else 0
    key = hashlib.md5(
        x_full.tobytes() +
        np.array([B1, k, tau, protect_endpoints, robust_flag],
                 dtype=np.float64).tobytes()
    ).hexdigest()
    cache_path = os.path.join(cache_dir, f"active_{key}.npy")
    if os.path.exists(cache_path):
        if verbose:
            print(f"  CPAS cache hit: {cache_path}", flush=True)
        return np.load(cache_path)

    t0 = time.time()
    ctv = aux["roi_indices"]["CTV"]
    spot_beam = idx["spot_to_beam"] - 1          # 0-based
    spot_layer = idx["spot_to_layer"]            # 1-based
    spot_energy = idx["spot_to_energy"]
    layer_to_spots = aux["layer_to_spots"]       # keys (beam0, layer1)

    nonzero = np.where(x_full > 1e-6)[0]
    if B1 >= nonzero.size:
        selected = set(nonzero.tolist())
    else:
        top = nonzero[np.argsort(x_full[nonzero])[::-1][:B1]]
        selected = set(top.tolist())
    if verbose:
        print(f"  CPAS seed: {len(selected)} spots")

    # Build coverage matrices for all requested scenarios.
    D_list = [D_nom] if D_scenes_ctv is None else list(D_scenes_ctv)
    C_list: List[sparse.csr_matrix] = []
    for D_u in D_list:
        D_ctv_u = D_u[ctv, :][:, nonzero].tocsr()
        C_u = sparse.csr_matrix(((np.abs(D_ctv_u.data) > tau).astype(np.int8),
                                 D_ctv_u.indices, D_ctv_u.indptr),
                                shape=D_ctv_u.shape)
        C_list.append(C_u)

    pos = {int(g): i for i, g in enumerate(nonzero)}
    sel_cols = np.array([pos[g] for g in selected], dtype=np.int64)
    counts_list = [np.asarray(C_u[:, sel_cols].sum(axis=1)).ravel().astype(np.int64)
                   for C_u in C_list]
    alive = np.ones(nonzero.size, dtype=bool)
    alive[sel_cols] = False

    def uncovered_indices():
        mask = counts_list[0] < k
        for c in counts_list[1:]:
            mask |= (c < k)
        return np.where(mask)[0]

    uncovered = uncovered_indices()
    rounds = 0
    while uncovered.size > 0 and alive.any():
        cand = np.where(alive)[0]
        scores = np.zeros(cand.size, dtype=np.int64)
        for C_u in C_list:
            scores += np.asarray(C_u[uncovered][:, cand].sum(axis=0)).ravel()
        best = int(np.argmax(scores))
        if scores[best] == 0:
            break
        g = int(nonzero[cand[best]])
        selected.add(g)
        alive[cand[best]] = False
        for C_u, counts_u in zip(C_list, counts_list):
            counts_u += np.asarray(C_u[:, cand[best]].toarray()).ravel().astype(np.int64)
        uncovered = uncovered_indices()
        rounds += 1
    if verbose:
        print(f"  CPAS coverage: +{rounds} spots, size={len(selected)}, "
              f"uncovered={uncovered.size}, scenarios={len(D_list)}, "
              f"t={time.time()-t0:.0f}s")

    # endpoint energy-layer protection per beam
    if protect_endpoints:
        beam_layers: Dict[int, Dict[int, float]] = {}
        for g in selected:
            b, lyr = int(spot_beam[g]), int(spot_layer[g])
            beam_layers.setdefault(b, {})[lyr] = float(spot_energy[g])
        added = 0
        for b, lyr_e in beam_layers.items():
            if len(lyr_e) < 2:
                continue
            hi = max(lyr_e, key=lyr_e.get)
            lo = min(lyr_e, key=lyr_e.get)
            for lyr in (hi, lo):
                for s in layer_to_spots.get((b, lyr), []):
                    s = int(s)
                    if s not in selected and x_full[s] > 1e-12:
                        selected.add(s)
                        added += 1
        if verbose:
            print(f"  CPAS endpoint protection: +{added} spots, size={len(selected)}")

    active = np.array(sorted(selected), dtype=np.int64)
    np.save(cache_path, active)
    return active


# ------------------------------------------------------------- evaluation
def scenario_d95s(D_scenes_ctv: List[sparse.csr_matrix], x: np.ndarray,
                  cols: np.ndarray, pres: float) -> np.ndarray:
    """D95 for every scenario on CTV (columns = current active global ids)."""
    out = []
    for Dc in D_scenes_ctv:
        dose = np.asarray(Dc[:, cols] @ x).ravel()
        out.append(evaluate_dvh(dose, np.arange(dose.size), pres)["d95"])
    return np.array(out)


def full_metrics(dose: np.ndarray, ctv: np.ndarray, pres: float) -> Dict:
    d = dose[ctv]
    m = evaluate_dvh(dose, ctv, pres)
    d2 = float(np.percentile(d, 98))
    d98 = float(np.percentile(d, 2))
    d50 = float(np.percentile(d, 50))
    m["hi"] = float((d2 - d98) / max(d50, 1e-12))
    m["coverage_v95"] = float((d >= 0.95 * pres).mean())
    return m
