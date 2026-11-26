"""STEPS beam delivery time (BDT): exact Python reproduction of code_the baseline's
SPArc-AES delivery-time chain (Qian et al., Med Phys 2025;52:e70011,
Sec 2.3.2 / Supp Eqs. A1-A8), i.e.
  extract_stf_perspot_param.m  (MU conversion, D95 normalization, BDL interp)
  calc_delivery_time_paper_style_correct_param.m  (Eqs. A1-A8)
plus the SA-stage T_LSW convention (sa_energy_selection_matrad_correct_param.m
L265-277).

Two historical conventions exist in the baseline's stored artifacts (see
validation/M1 report):
  * "legacy": T_SSW trajectory over ALL spots with t_y = 0.0007*E + 0.1904*dy
    (no 1.729 ms constant) + per-(beam,energy)-layer overhead nBE*1.729 ms
    (nBE over ALL spots); T_SDT summed over ALL spots.
    -> matches the xlsx Delivery Efficiency sheet for all 12 patients and the
       stored delivery_time_results.mat of the 9 non-rerun patients.
  * "paper" (current _param scripts, the spec): delivery sequence = ACTIVE
    spots only (MU >= 0.02); t_y includes the 1.729 ms constant PER
    transition; layer overhead removed; T_SDT over active spots only.
    -> matches the stored delivery_time_results.mat of the 3 rerun patients
       (patient_01, patient_02, patient_05).
compute_bdt() returns both so callers can compare against either artifact.

MU conversion (extract_stf_perspot_param.m L176-177):
    spot_MU = w_star_perFx * normScale * 1e6 / ProtonsPerMU(E)
with w_star PER FRACTION (no /27) and ProtonsPerMU linearly interpolated
(extrapolated) from BDL column 1 (NominalEnergy) -> column 4 (ProtonsMU).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from steps_config import BDL_PATH

# Eq. A8 / paper Eq. 1 polynomial (descending powers), sa_..param.m L40
# 2026-11-21 S5 修正: 首项系数回到 -3.968e-8（与 code_baseline MATLAB、Qian 原文及
# 用户核定的补充材料 Eq. (S5) 一致）。2026-10-16 曾按 v2 附件误改为 -3.9368e-8。
POLY_T = np.array([-3.968e-8, 1.652e-5, -0.002477, 0.165, 0.4641])

# Mechanical parameters (calc_delivery_time_.._param.m L73-77)
OMEGA_MAX = 6.0    # deg/s
ALPHA_MAX = 0.6    # deg/s^2
D_CP = 5.0         # deg per CP
N_CPS = 72

ACTIVE_MU_THRESHOLD = 0.02   # active spot判定 (L116)
N_BDL_ENERGIES = 158         # rows read by the MATLAB BDL parser (L139)


# ---------------------------------------------------------------------------
# BDL parsing (extract_stf_perspot_param.m L117-144)
# ---------------------------------------------------------------------------
def load_bdl(path: str = str(BDL_PATH),
             n_energies: int = N_BDL_ENERGIES) -> Tuple[np.ndarray, np.ndarray]:
    """Return (NominalEnergy[MeV], ProtonsMU) from the BDL file.

    Data starts after the line beginning with 'NominalEnergy'; column 1 is
    energy, column 4 is protons/MU. At most n_energies rows are read.
    """
    energies, protons = [], []
    in_data = False
    with open(path, "r") as fid:
        for line in fid:
            if not in_data:
                if line.strip().startswith("NominalEnergy"):
                    in_data = True
                continue
            vals = line.split()
            if len(vals) >= 4:
                try:
                    energies.append(float(vals[0]))
                    protons.append(float(vals[3]))
                except ValueError:
                    continue
            if len(energies) >= n_energies:
                break
    if len(energies) < 150:
        raise ValueError(f"BDL parse failed: only {len(energies)} energies read")
    return np.array(energies), np.array(protons)


def protons_per_mu(energy_mev: np.ndarray,
                   bdl: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Linear interpolation with linear extrapolation (MATLAB interp1
    'linear','extrap', L176)."""
    e_tab, p_tab = bdl
    e = np.asarray(energy_mev, dtype=np.float64)
    p = np.interp(e, e_tab, p_tab)
    lo = e < e_tab[0]
    hi = e > e_tab[-1]
    if np.any(lo):
        slope = (p_tab[1] - p_tab[0]) / (e_tab[1] - e_tab[0])
        p[lo] = p_tab[0] + slope * (e[lo] - e_tab[0])
    if np.any(hi):
        slope = (p_tab[-1] - p_tab[-2]) / (e_tab[-1] - e_tab[-2])
        p[hi] = p_tab[-1] + slope * (e[hi] - e_tab[-1])
    return p


def compute_spot_mu(w_star_per_fx: np.ndarray, energy_mev: np.ndarray,
                    norm_scale: float,
                    bdl: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """spot_MU = w_star_perFx * normScale * 1e6 / ProtonsPerMU(E) (L176-177).
    w_star is PER FRACTION in 10^6-proton batches; no /nFractions here."""
    ppm = protons_per_mu(energy_mev, bdl)
    return (np.asarray(w_star_per_fx, dtype=np.float64).ravel()
            * norm_scale * 1e6 / ppm)


# ---------------------------------------------------------------------------
# Supplementary equations (element-wise, ms unless noted)
# ---------------------------------------------------------------------------
def t_ssw_x_ms(dx: np.ndarray) -> np.ndarray:
    """Eq. A5, x-component of T_SSW (L82-86). Four branches."""
    x = np.asarray(dx, dtype=np.float64)
    return np.piecewise(x, [x < 7, (x >= 7) & (x < 12), (x >= 12) & (x < 14), x >= 14],
                        [0.25,
                         lambda v: 0.1648 * v - 0.09191,
                         lambda v: 1.944 * v - 21.82,
                         lambda v: 0.2548 * v + 1.892])


def t_ssw_y_ms(e_mean: float, dy: np.ndarray, const_ms: float = 1.729,
               docx: bool = True) -> np.ndarray:
    """Eq. A6, y-component of T_SSW.

    docx=True (paper convention, 2026-10-09 switch): the supplementary PDF's
    OMML equation is t_y(E) = (0.0007/E + 0.1904) * dy + 1.729 ms — 0.0007 is
    DIVIDED by E and the whole bracket scales with dy. (The baseline authors' own
    MATLAB code instead computes 0.0007*E + 0.1904*dy + 1.729; impact measured
    ~0.11-0.14 s per plan, symmetric across methods.)
    docx=False: legacy trajectory term 0.0007*E + 0.1904*dy (no constant),
    matching the baseline's stored legacy artifacts."""
    if docx:
        return (0.0007 / e_mean + 0.1904) * np.asarray(dy, dtype=np.float64) + const_ms
    return 0.0007 * e_mean + 0.1904 * np.asarray(dy, dtype=np.float64) + const_ms


def t_sdt_ms(mu: np.ndarray, mu_k: np.ndarray,
             formula: str = "v2") -> np.ndarray:
    """Eq. A7 per spot (ms). MU == 0 -> 0.

    formula="v2" (current paper convention, suppmat v2 2026-10):
        0 < mu < 1 : 3.469 / mu^0.00089        (flat ~3.47 ms minimum)
        mu >= 1    : mu * (2588.986/(mu+1.256)^16.721 + 4.995)
                     (the power term vanishes -> drill time ~4.995 ms/MU,
                     i.e. dose-rate-limited, physically sensible)
    formula="legacy": the baseline authors' MATLAB variant
        (mu/2588.986 + 16.721/mu + 4.995) / (3.469·mu/(...)) — kept only to
        reproduce historical artifacts; mu_k enters only this branch."""
    mu = np.asarray(mu, dtype=np.float64)
    if formula == "v2":
        lo = 3.469 / np.power(np.maximum(mu, 1e-12), 0.00089)
        hi = mu * (2588.986 / np.power(mu + 1.256, 16.721) + 4.995)
        return np.where(mu >= 1.0, hi, np.where(mu > 0.0, lo, 0.0))
    mu_k = np.asarray(mu_k, dtype=np.float64)
    inv = np.zeros_like(mu)
    np.divide(16.721, mu, out=inv, where=mu > 0)
    hi = mu / 2588.986 + inv + 4.995
    lo = 3.469 * mu / (0.00089 * mu + 0.2588 * mu_k + 1.256)
    return np.where(mu >= 1.0, hi, np.where(mu > 0.0, lo, 0.0))


def t_lsw_poly_s(de: np.ndarray) -> np.ndarray:
    """Eq. A2/A8 polynomial branch applied to ALL transitions (SA-stage
    convention, sa_..param.m L265-277): polyval(POLY_T, |dE|).
    dE = 0 -> 0.4641 s."""
    return np.polyval(POLY_T, np.abs(np.asarray(de, dtype=np.float64)))


def t_lsw_piecewise_s(de: np.ndarray) -> np.ndarray:
    """Eq. A8 piecewise report version (calc_delivery L108-109): dE<=0 -> 0,
    0<dE<1 -> 0.008358*dE-0.01771, dE>=1 -> polynomial. NOT part of T_BDT."""
    de = np.asarray(de, dtype=np.float64)
    small = 0.008358 * de - 0.01771
    poly = np.polyval(POLY_T, np.abs(de))
    return np.where((de > 0) & (de < 1), small, np.where(de >= 1, poly, 0.0))


# ---------------------------------------------------------------------------
# Component totals
# ---------------------------------------------------------------------------
def active_mask(spot_mu: np.ndarray) -> np.ndarray:
    return np.asarray(spot_mu, dtype=np.float64) >= ACTIVE_MU_THRESHOLD


def scanrow_mu_sums(beam_ix: np.ndarray, ray_ix: np.ndarray,
                    spot_mu: np.ndarray) -> np.ndarray:
    """MU_k per spot = total MU of its (beam, ray) scan row, INCLUDING
    inactive spots (accumarray, L118-121)."""
    key = np.asarray(beam_ix, dtype=np.int64) * 10000 + np.asarray(ray_ix, dtype=np.int64)
    _, inv = np.unique(key, return_inverse=True)
    sums = np.zeros(inv.max() + 1)
    np.add.at(sums, inv, np.asarray(spot_mu, dtype=np.float64))
    return sums[inv]


def t_sdt_total_s(beam_ix: np.ndarray, ray_ix: np.ndarray,
                  spot_mu: np.ndarray,
                  active_only: bool) -> float:
    """Eq. A7 total (s). active_only=True sums over MU>=0.02 spots only
    (paper convention); False sums over all spots (legacy). The legacy
    convention also keeps the legacy A7 formula; paper uses the v2 formula."""
    mu = np.asarray(spot_mu, dtype=np.float64)
    t = t_sdt_ms(mu, scanrow_mu_sums(beam_ix, ray_ix, mu),
                 formula="v2" if active_only else "legacy")
    if active_only:
        t = t * active_mask(mu)
    return float(t.sum() / 1000.0)


def n_beam_energy_layers(beam_ix: np.ndarray, energy_mev: np.ndarray) -> int:
    """Unique (beam, energy) layers, energies rounded to 0.01 MeV (L137-140)."""
    key = (np.asarray(beam_ix, dtype=np.int64) * 100000
           + np.round(np.asarray(energy_mev, dtype=np.float64) * 100).astype(np.int64))
    return int(np.unique(key).size)


def t_ssw_per_beam_ms(beam_ix: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray,
                      energy_mev: np.ndarray,
                      mask: Optional[np.ndarray] = None,
                      const_ms: float = 1.729,
                      n_beams: int = N_CPS,
                      docx: bool = True) -> np.ndarray:
    """Per-beam trajectory time (ms) following L143-156: unique (x,y) scan
    rows of the selected spots, sortrows ascending (x then y), sum
    t_x(|dx|) + t_y(E_mean, |dy|) over adjacent-row transitions.
    E_mean = mean energy of the beam's selected spots (L152)."""
    beam = np.asarray(beam_ix, dtype=np.int64)
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    e = np.asarray(energy_mev, dtype=np.float64)
    sel = np.ones(beam.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    out = np.zeros(n_beams)
    for b in range(1, n_beams + 1):
        mb = (beam == b) & sel
        if mb.sum() < 2:
            continue
        xy = np.unique(np.column_stack([x[mb], y[mb]]), axis=0)
        xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))]   # MATLAB sortrows: x then y
        dx = np.abs(np.diff(xy[:, 0]))
        dy = np.abs(np.diff(xy[:, 1]))
        e_mean = e[mb].mean()
        out[b - 1] = t_ssw_x_ms(dx).sum() + t_ssw_y_ms(e_mean, dy, const_ms, docx=docx).sum()
    return out


def t_ssw_total(beam_ix: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray,
                energy_mev: np.ndarray, spot_mu: np.ndarray,
                convention: str = "paper") -> Dict[str, np.ndarray]:
    """T_SSW (Eqs. A3-A6). Returns dict with per-beam ms, traj_s, layer_s,
    total_s.

    convention="paper": active spots only, 1.729 ms constant inside t_y per
        transition, layer overhead = 0 (calc_.._param.m L128-165).
    convention="legacy": all spots, t_y without the constant, layer overhead
        = nBE(all spots) * 1.729 ms (deprecated calc_.._correct.m L124-159).
    """
    if convention == "paper":
        mask = active_mask(spot_mu)
        const, layer_ms = 1.729, 0.0
    elif convention == "legacy":
        mask = None
        const = 0.0
        layer_ms = n_beam_energy_layers(beam_ix, energy_mev) * 1.729
    else:
        raise ValueError(f"unknown convention: {convention}")
    per_beam_ms = t_ssw_per_beam_ms(beam_ix, x_mm, y_mm, energy_mev,
                                    mask=mask, const_ms=const,
                                    docx=(convention == "paper"))
    traj_s = float(per_beam_ms.sum() / 1000.0)
    layer_s = float(layer_ms / 1000.0)
    return {"per_beam_ms": per_beam_ms, "traj_s": traj_s,
            "layer_s": layer_s, "total_s": traj_s + layer_s}


def t_lsw_total_from_sa(e_best: np.ndarray, gantry_angles: np.ndarray) -> float:
    """Eq. A2 total LSW (s): sort CPs by gantry angle ascending, sum
    polyval(POLY_T, |dE|) over EVERY adjacent CP pair, including dE = 0
    (-> 0.4641 s) (sa_..param.m L265-277). NaN energies are skipped."""
    angles = np.asarray(gantry_angles, dtype=np.float64).ravel()
    e = np.asarray(e_best, dtype=np.float64).ravel()
    order = np.argsort(angles, kind="stable")
    e_del = e[order]
    e_del = e_del[~np.isnan(e_del)]
    if e_del.size < 2:
        return 0.0
    return float(t_lsw_poly_s(np.diff(e_del)).sum())


def t_lsw_transition_v2(e_prev: float, e_cur: float) -> float:
    """Supplementary v2 Eq. A8 (2026-10): direction-dependent layer switching.
    dE = e_cur - e_prev >= 0 (ascending): polynomial of dE;
    dE < 0 (descending): 0.008358 * e_prev - 0.01771 (linear in the energy
    being LEFT, not in |dE|)."""
    dE = e_cur - e_prev
    if dE >= 0:
        return float(np.polyval(POLY_T, dE))
    return 0.008358 * e_prev - 0.01771


def t_lsw_total_v2(e_per_cp: np.ndarray, gantry_angles: np.ndarray) -> float:
    """v2 Eq. A2 total: CPs sorted by gantry angle, direction-dependent
    per-transition rule. NaN energies (undelivered CPs) are skipped."""
    angles = np.asarray(gantry_angles, dtype=np.float64).ravel()
    e = np.asarray(e_per_cp, dtype=np.float64).ravel()
    order = np.argsort(angles, kind="stable")
    seq = e[order]
    seq = seq[~np.isnan(seq)]
    tot = 0.0
    for i in range(1, seq.size):
        tot += t_lsw_transition_v2(seq[i - 1], seq[i])
    return tot


def t_gantry_s(n_cps: int = N_CPS, omega: float = OMEGA_MAX,
               alpha: float = ALPHA_MAX, dcp: float = D_CP) -> float:
    """DynamicARC gantry rotation overhead (L221-228): 69.88 s for 72 CPs."""
    t_seg = dcp / omega
    t_end = 2.0 * np.sqrt(dcp / alpha)
    return float(2 * t_end + (n_cps - 2) * t_seg)


def tv_profile(n_cps: int = N_CPS, omega: float = OMEGA_MAX) -> Tuple[float, float]:
    """TV(v) (Eq. 10, L245-256): constant-velocity and start-stop profiles."""
    tv_const = 0.0
    tv_startstop = 2.0 * omega
    return tv_const, tv_startstop


# ---------------------------------------------------------------------------
# Full BDT (Eq. A1)
# ---------------------------------------------------------------------------
def compute_bdt(beam_ix: np.ndarray, ray_ix: np.ndarray,
                energy_mev: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray,
                spot_mu: np.ndarray,
                e_best: Optional[np.ndarray] = None,
                gantry_angles: Optional[np.ndarray] = None,
                t_lsw_total: Optional[float] = None,
                convention: str = "paper") -> Dict[str, float]:
    """T_BDT_fixed = T_LSW + T_SSW + T_SDT; T_BDT_arc = + T_gantry.

    T_LSW comes from the SA stage: pass either t_lsw_total (read from
    sa_energy_selection.mat) or e_best + gantry_angles to recompute it with
    the SA convention.
    """
    if t_lsw_total is None:
        if e_best is None or gantry_angles is None:
            raise ValueError("need t_lsw_total or (e_best, gantry_angles)")
        t_lsw_total = t_lsw_total_from_sa(e_best, gantry_angles)
    ssw = t_ssw_total(beam_ix, x_mm, y_mm, energy_mev, spot_mu, convention)
    sdt = t_sdt_total_s(beam_ix, ray_ix, spot_mu,
                        active_only=(convention == "paper"))
    fixed = t_lsw_total + ssw["total_s"] + sdt
    gantry = t_gantry_s()
    tv_const, tv_startstop = tv_profile()
    return {
        "convention": convention,
        "T_LSW": float(t_lsw_total),
        "T_SSW_traj_s": ssw["traj_s"],
        "T_SSW_layer_s": ssw["layer_s"],
        "T_SSW": ssw["total_s"],
        "T_SDT": sdt,
        "T_BDT_fixed": float(fixed),
        "T_gantry": gantry,
        "T_BDT_arc": float(fixed + gantry),
        "TV_const": tv_const,
        "TV_startstop": tv_startstop,
        "n_active": int(active_mask(spot_mu).sum()),
        "total_MU": float(np.asarray(spot_mu, dtype=np.float64).sum()),
        "nBE": n_beam_energy_layers(beam_ix, energy_mev),
        "n_spots": int(np.asarray(spot_mu).size),
    }
