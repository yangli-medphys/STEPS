"""STEPS plan-evaluation metrics: exact Python reproduction of code_the baseline's
full_metrics_eval_15scen.m (SPArc-AES baseline, baseline).

Conventions reproduced verbatim (MATLAB source line refs in comments):
  * Evaluation doses are PHYSICAL doses: dose_s = D_s @ w_final with
    w_final = 27 * w_star_perFx * normScale  (no RBE 1.1 factor; the factor is
    absorbed by normScale, full_metrics_eval_15scen.m L96-122).
  * normScale = 54 / D95_raw, D95_raw = sorted CTV nominal dose at index
    ceil(0.05*n) (MATLAB 1-based) -> python sd[ceil(0.05*n)-1]   (L116-117).
  * Metric D-indices use floor(p*n)+1 (1-based) -> sd[floor(p*n)] (L214-218).
  * OAR D0.03cc/D0.05cc use DVH linear interpolation at the exact partial
    volume (k = vol/voxelVol between adjacent descending-sorted voxels)
    instead of the baseline's voxel-count rounding (L254-257); at 0.027 cc/voxel the
    rounding makes both metrics identical (sdd(2)), so it is replaced.
  * HI denominator is the TOTAL dose 54 Gy (L220); CI is Paddick (L493-501);
    R50 counts voxels >= 27 Gy over the ENTIRE dose grid divided by n_CTV
    (L226); IntegralDose sums over the entire grid (L227).
  * Seven statistics with MATLAB std (ddof=1) and the worst-direction table
    (L140-142, L267-298).
  * AUC-RVH: voxel-wise RMSD across the 15 scenarios (divide by 15, L300-310).
  * robust_cov_met: worst (min) D95 >= 0.95 * 54 (L311).

Inputs are plain numpy arrays; all dose inputs must already be normalized
total-plan physical doses (Gy). w_star inputs elsewhere are PER-FRACTION
weights in 10^6-proton batches (matRad resultGUI.w convention).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np

from steps_config import N_FRACTIONS, OAR_EVAL_ORDER, TOTAL_DOSE_GY

# Metric name lists (full_metrics_eval_15scen.m L136-138)
CTV_METRICS: List[str] = [
    "D98", "D95", "D50", "Dmean", "D5", "D2", "HI", "CI", "MSE",
    "V95", "V100", "V107", "R50", "IntegralDose",
]
OAR_METRICS: List[str] = [
    "Dmean", "Dmax", "D2", "D003cc", "D005cc",
    "V5", "V10", "V20", "V30", "V40", "V50", "V54",
]
V_LEVELS: List[int] = [5, 10, 20, 30, 40, 50, 54]

# worst-case direction: +1 -> max is worst, -1 -> min is worst (L140-142).
# All OAR metrics: higher is worse (L296).
CTV_WORST_DIR: Dict[str, int] = {
    "D98": -1, "D95": -1, "D50": -1, "Dmean": -1, "D5": 1, "D2": 1,
    "HI": 1, "CI": -1, "MSE": 1, "V95": -1, "V100": -1, "V107": 1,
    "R50": 1, "IntegralDose": 1,
}

STAT_NAMES: List[str] = ["nominal", "mean", "std", "min", "max", "bandwidth", "worst"]


# ---------------------------------------------------------------------------
# Index conventions (kept as separate functions so the conventions are
# unit-testable in isolation)
# ---------------------------------------------------------------------------
def idx_norm_d95(n: int) -> int:
    """0-based index of D95 used by the D95=54 normalization (L116):
    MATLAB sd(ceil(0.05*n)) 1-based."""
    return int(np.ceil(0.05 * n)) - 1


def idx_metric(n: int, p: float) -> int:
    """0-based index used by the metric D-indices (L214-218):
    MATLAB sd(floor(p*n)+1) 1-based."""
    return int(np.floor(p * n))


def idx_oar_d2(no: int) -> int:
    """0-based index of the OAR D2 (L253): MATLAB sdd(ceil(0.02*no)) 1-based,
    sdd sorted DESCENDING."""
    return int(np.ceil(0.02 * no)) - 1


def idx_small_volume_baseline(no: int, vol_cc: float, voxel_vol_cc: float) -> int:
    """0-based index of D0.03cc / D0.05cc, the baseline's original voxel-count
    convention (full_metrics_eval_15scen.m L254-257):
    MATLAB i = min(no, max(1, ceil(vol_cc/voxelVol_cc))), sdd(i) 1-based."""
    i = min(no, max(1, int(np.ceil(vol_cc / voxel_vol_cc))))
    return i - 1


def dose_at_volume_cc(sdd_desc: np.ndarray, vol_cc: float,
                      voxel_vol_cc: float) -> float:
    """DVH-interpolated dose at exactly vol_cc (replaces the voxel-count
    rounding of full_metrics_eval_15scen.m L254-257, which collapses
    D0.03cc and D0.05cc onto the same voxel at 0.027 cc/voxel).

    sdd_desc: doses sorted DESCENDING. k = vol_cc / voxel_vol_cc (1-based
    partial-voxel count); dose is linearly interpolated between sdd(floor k)
    and sdd(floor k + 1). k <= 1 -> Dmax, k >= no -> min dose.
    """
    sdd_desc = np.asarray(sdd_desc, dtype=np.float64)
    no = sdd_desc.size
    if no == 0:
        return 0.0
    k = vol_cc / voxel_vol_cc
    if k <= 1.0:
        return float(sdd_desc[0])
    if k >= no:
        return float(sdd_desc[-1])
    lo = int(np.floor(k))
    frac = k - lo
    return float(sdd_desc[lo - 1] * (1.0 - frac) + sdd_desc[lo] * frac)


# ---------------------------------------------------------------------------
# Normalization (full_metrics_eval_15scen.m L96-122)
# ---------------------------------------------------------------------------
def compute_norm_scale(dose_nom_raw: np.ndarray, ctv_idx: np.ndarray,
                       total_dose: float = TOTAL_DOSE_GY) -> float:
    """normScale = total_dose / D95_raw, D95_raw at ceil(0.05*n) (1-based).

    dose_nom_raw must be the nominal physical dose of the TOTAL plan,
    i.e. D_nominal @ (n_fractions * w_star_perFx), WITHOUT any RBE factor.
    """
    d = np.sort(np.asarray(dose_nom_raw, dtype=np.float64)[ctv_idx])
    d95_raw = d[idx_norm_d95(d.size)]
    return float(total_dose / d95_raw)


def normalized_total_weight(w_star_per_fx: np.ndarray, norm_scale: float,
                            n_fractions: int = N_FRACTIONS) -> np.ndarray:
    """w_final = w_star_perFx * n_fractions * normScale (L59, L119-120)."""
    return np.asarray(w_star_per_fx, dtype=np.float64).ravel() * n_fractions * norm_scale


# ---------------------------------------------------------------------------
# CTV metrics (L209-227, L493-501)
# ---------------------------------------------------------------------------
def paddick_ci(dose_full: np.ndarray, ctv_idx: np.ndarray,
               total_dose: float = TOTAL_DOSE_GY) -> float:
    """Paddick CI = V_TP^2 / (V_T * V_P), threshold >= (L493-501)."""
    dose_full = np.asarray(dose_full, dtype=np.float64)
    mask_ctv = np.zeros(dose_full.shape, dtype=bool)
    mask_ctv[ctv_idx] = True
    ge = dose_full >= total_dose
    v_t = float(mask_ctv.sum())
    v_tp = float(np.count_nonzero(mask_ctv & ge))
    v_p = float(np.count_nonzero(ge))
    return float(v_tp ** 2 / max(v_t * v_p, np.finfo(float).eps))


def ctv_metrics(dose_full: np.ndarray, ctv_idx: np.ndarray,
                voxel_vol_cc: float,
                total_dose: float = TOTAL_DOSE_GY) -> Dict[str, float]:
    """All 14 CTV metrics for one scenario (L210-227)."""
    dose_full = np.asarray(dose_full, dtype=np.float64)
    d = dose_full[ctv_idx]
    sd = np.sort(d)
    n = sd.size
    d98 = sd[idx_metric(n, 0.02)]
    d95 = sd[idx_metric(n, 0.05)]
    d50 = sd[idx_metric(n, 0.50)]
    d5 = sd[idx_metric(n, 0.95)]
    d2 = sd[idx_metric(n, 0.98)]
    return {
        "D98": float(d98),
        "D95": float(d95),
        "D50": float(d50),
        "Dmean": float(d.mean()),
        "D5": float(d5),
        "D2": float(d2),
        "HI": float(100.0 * (d2 - d98) / total_dose),
        "CI": paddick_ci(dose_full, ctv_idx, total_dose),
        "MSE": float(np.mean((d - total_dose) ** 2)),
        "V95": float(100.0 * np.mean(d >= 0.95 * total_dose)),
        "V100": float(100.0 * np.mean(d >= 1.00 * total_dose)),
        "V107": float(100.0 * np.mean(d >= 1.07 * total_dose)),
        "R50": float(np.count_nonzero(dose_full >= 0.50 * total_dose) / n),
        "IntegralDose": float(dose_full.sum() * voxel_vol_cc),
    }


# ---------------------------------------------------------------------------
# OAR metrics (L244-261)
# ---------------------------------------------------------------------------
def oar_metrics(dose_full: np.ndarray, oar_idx: np.ndarray,
                voxel_vol_cc: float, small_vol: str = "interp") -> Dict[str, float]:
    """All 12 OAR metrics for one structure and one scenario (L247-260).

    small_vol: "baseline" = the baseline's original voxel-count index convention
    (full_metrics_eval_15scen.m L254-257) — required for M1 reproduction;
    "interp" = DVH-interpolated dose_at_volume_cc (project convention going
    forward, user decision 2026-09-18)."""
    dko = np.asarray(dose_full, dtype=np.float64)[oar_idx]
    sdd = np.sort(dko)[::-1]
    no = sdd.size
    if small_vol == "baseline":
        d003 = float(sdd[idx_small_volume_baseline(no, 0.03, voxel_vol_cc)])
        d005 = float(sdd[idx_small_volume_baseline(no, 0.05, voxel_vol_cc)])
    elif small_vol == "interp":
        d003 = dose_at_volume_cc(sdd, 0.03, voxel_vol_cc)
        d005 = dose_at_volume_cc(sdd, 0.05, voxel_vol_cc)
    else:
        raise ValueError(small_vol)
    out = {
        "Dmean": float(dko.mean()),
        "Dmax": float(dko.max()) if no else 0.0,
        "D2": float(sdd[idx_oar_d2(no)]),
        "D003cc": d003,
        "D005cc": d005,
    }
    for v in V_LEVELS:
        out[f"V{v}"] = float(100.0 * np.mean(dko >= v))
    return out


# ---------------------------------------------------------------------------
# Seven statistics (L267-298), std = MATLAB sample std (ddof=1)
# ---------------------------------------------------------------------------
def seven_stats(values: Sequence[float], worst_dir: int) -> Dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    st = {
        "nominal": float(v[0]),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)),
        "min": float(v.min()),
        "max": float(v.max()),
        "bandwidth": float(v.max() - v.min()),
    }
    st["worst"] = st["max"] if worst_dir > 0 else st["min"]
    return st


# ---------------------------------------------------------------------------
# AUC of RVH: voxel-wise RMSD across scenarios, divide by n_scen (L300-310)
# ---------------------------------------------------------------------------
def voxel_rmsd_auc(voxel_doses: np.ndarray) -> float:
    """voxel_doses: (n_voxels, n_scen). Returns mean voxel RMSD in Gy."""
    vd = np.asarray(voxel_doses, dtype=np.float64)
    rmsd = np.sqrt(np.mean((vd - vd.mean(axis=1, keepdims=True)) ** 2, axis=1))
    return float(rmsd.mean())


# ---------------------------------------------------------------------------
# Full 15-scenario evaluation -> dict isomorphic to the baseline's res struct
# ---------------------------------------------------------------------------
def evaluate_scenarios(doses: Sequence[np.ndarray],
                       ctv_idx: np.ndarray,
                       oar_indices: Mapping[str, np.ndarray],
                       voxel_vol_cc: float,
                       total_dose: float = TOTAL_DOSE_GY,
                       small_vol: str = "interp") -> Dict:
    """Evaluate all scenarios.

    doses: sequence of n_scen full-grid physical dose vectors (normalized).
    ctv_idx / oar_indices: 0-based linear voxel indices; OAR iteration order
    follows OAR_EVAL_ORDER filtered to present names.
    small_vol: D0.03cc/D0.05cc convention, see oar_metrics ("baseline" for M1
    reproduction of the baseline's artifacts).
    """
    n_scen = len(doses)
    oar_names = [n for n in OAR_EVAL_ORDER if n in oar_indices]
    # keep any extra structures (not in the fixed list) at the end
    oar_names += [n for n in oar_indices if n not in oar_names]
    n_oar = len(oar_names)

    ctv_raw = {m: np.zeros(n_scen) for m in CTV_METRICS}
    oar_raw = {m: np.zeros((n_oar, n_scen)) for m in OAR_METRICS}
    ctv_vd = np.zeros((ctv_idx.size, n_scen))
    oar_vd = [np.zeros((oar_indices[n].size, n_scen)) for n in oar_names]

    for s in range(n_scen):
        dose_s = np.asarray(doses[s], dtype=np.float64)
        cm = ctv_metrics(dose_s, ctv_idx, voxel_vol_cc, total_dose)
        for m in CTV_METRICS:
            ctv_raw[m][s] = cm[m]
        ctv_vd[:, s] = dose_s[ctv_idx]
        for k, name in enumerate(oar_names):
            om = oar_metrics(dose_s, oar_indices[name], voxel_vol_cc, small_vol)
            for m in OAR_METRICS:
                oar_raw[m][k, s] = om[m]
            oar_vd[k][:, s] = dose_s[oar_indices[name]]

    ctv_stats = {m: seven_stats(ctv_raw[m], CTV_WORST_DIR[m]) for m in CTV_METRICS}
    oar_stats = {}
    for m in OAR_METRICS:
        cols = list(zip(*[list(seven_stats(oar_raw[m][k, :], +1).values())
                          for k in range(n_oar)])) if n_oar else [[]] * 7
        oar_stats[m] = {sn: np.array(cols[i]) for i, sn in enumerate(STAT_NAMES)}

    auc_ctv = voxel_rmsd_auc(ctv_vd)
    auc_oar = np.array([voxel_rmsd_auc(vd) for vd in oar_vd])
    robust_cov_met = bool(ctv_stats["D95"]["worst"] >= 0.95 * total_dose)

    return {
        "totalDose": total_dose,
        "nScen": n_scen,
        "voxelVol_cc": voxel_vol_cc,
        "nCTV_voxels": int(ctv_idx.size),
        "CTV": {"raw": ctv_raw, "stats": ctv_stats, "AUC": auc_ctv,
                "robust_cov_met": robust_cov_met},
        "OAR": {"names": oar_names, "raw": oar_raw, "stats": oar_stats,
                "AUC": auc_oar},
    }
