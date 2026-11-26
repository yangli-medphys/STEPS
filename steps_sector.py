"""STEPS sector partitioning (pipeline step C1): K-Medoids on
(sin a, cos a, b_norm) control-point features.

Faithful CPU re-implementation of baseline Stage 2
(code_baseline/kmedoids_sectors_matrad_param.m, Qian et al., Med Phys
2025;52:e70011, §2.2.1 Eq.2-4):

  * feature x_i = (sin a_i, cos a_i, b_i), a_i gantry angle (deg),
    b_i normalized WET proxy in [0, 1] (min-max over CPs);
  * squared Euclidean distance (paper Eq.2);
  * k-means++ seeding adapted to medoids (paper §2.2.1);
  * PAM steepest-descent swap phase (same as the baseline's local_kmedoids);
  * k scanned over k_range (default 2..10), k_best = argmax mean
    Silhouette Coefficient with squared Euclidean distance (Eq.4);
    singleton clusters get s = 0 (MATLAB convention).

baseline result files (read for fair alignment):
  {BASELINE_RESULT_ROOT}/{patient}/delivery/kmedoids_sectors.mat  (MATLAB v7)
    fields used: idx (72x1 uint8, 1-based cluster id per CP), k_best,
    SC_table, gantry_angles, meanSC_final.
  {BASELINE_RESULT_ROOT}/{patient}/delivery/wet_per_controlpoint.mat (v7)
    fields used: b_normalized (72x1, min-max normalized WET in [0,1]),
    b_raw (72x1 mm), gantry_angles.

Label convention: all labels returned by this module are 0-based
(0..k-1); baseline stores 1-based, converted on load. Cluster ids are
arbitrary (order of first appearance), never geometric; use
match_sectors() to align two label sets before comparing them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse, io as sio

from steps_config import (
    BASELINE_RESULT_ROOT, N_CONTROL_POINTS, patient_cache_dir,
)

# Bragg-Kleeman range-energy relation for protons in water,
# R[mm] = ALPHA_RANGE * E[MeV]^P_RANGE (Bortfeld 1997 fit).
ALPHA_RANGE = 2.2e-3 * 10.0   # 0.0022 cm/MeV^p -> mm/MeV^p
P_RANGE = 1.77


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------
def build_features(angles_deg: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """Feature matrix X (nCP, 3) = [sin a, cos a, b_norm].

    wet is min-max normalized to [0, 1] over the given CPs (same as
    the baseline's b_normalized); constant WET maps to zeros.
    """
    a = np.deg2rad(np.asarray(angles_deg, dtype=np.float64).ravel())
    w = np.asarray(wet, dtype=np.float64).ravel()
    if a.size != w.size:
        raise ValueError("angles_deg and wet must have equal length")
    span = w.max() - w.min()
    b = (w - w.min()) / span if span > 0 else np.zeros_like(w)
    return np.column_stack([np.sin(a), np.cos(a), b])


def energy_to_range_mm(energy_mev: np.ndarray) -> np.ndarray:
    """Water-equivalent range of a proton beam, Bragg-Kleeman power law."""
    return ALPHA_RANGE * np.asarray(energy_mev, dtype=np.float64) ** P_RANGE


# ---------------------------------------------------------------------------
# K-Medoids core (ports of the baseline's local_kmedoids / local_silhouette)
# ---------------------------------------------------------------------------
def _sqdist(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance matrix between rows of X and rows of M."""
    nx = np.sum(X * X, axis=1, keepdims=True)
    nm = np.sum(M * M, axis=1)
    return np.maximum(0.0, nx + nm[None, :] - 2.0 * (X @ M.T))


def _kmeanspp_medoids(X: np.ndarray, k: int,
                      rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding returning k medoid indices into X."""
    n = X.shape[0]
    med = np.empty(k, dtype=np.int64)
    med[0] = rng.integers(n)
    d2min = _sqdist(X, X[med[:1]])[:, 0]
    for j in range(1, k):
        total = d2min.sum()
        probs = d2min / total if total > 0 else np.full(n, 1.0 / n)
        med[j] = int(np.searchsorted(np.cumsum(probs), rng.random(),
                                     side="right"))
        med[j] = min(med[j], n - 1)
        d2min = np.minimum(d2min, _sqdist(X, X[med[j:j + 1]])[:, 0])
    return med


def pam_kmedoids(X: np.ndarray, k: int, n_replicates: int = 5,
                 max_iter: int = 1000, seed: int = 42
                 ) -> Tuple[np.ndarray, np.ndarray, float]:
    """PAM K-Medoids with squared Euclidean distance and k-means++ seeding.

    Steepest-descent swap phase: repeatedly apply the single
    (medoid, non-medoid) swap with the largest cost reduction until no
    swap improves (identical to the baseline's local_kmedoids). n_replicates
    random restarts; best total within-cluster squared distance wins.

    Returns (labels 0-based int64 (n,), medoid indices (k,), cost).
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k={k} out of range for n={n}")
    rng = np.random.default_rng(seed)
    best_cost = np.inf
    best_labels = np.zeros(n, dtype=np.int64)
    best_medoids = np.arange(k, dtype=np.int64)

    for _ in range(n_replicates):
        med = _kmeanspp_medoids(X, k, rng)
        D2 = _sqdist(X, X[med])
        nearest = D2.min(axis=1)
        labels = D2.argmin(axis=1)
        cost = float(nearest.sum())

        for _ in range(max_iter):
            best_gain, best_swap = 0.0, None
            for mi in range(k):
                for oi in range(n):
                    if oi in med:
                        continue
                    trial = med.copy()
                    trial[mi] = oi
                    ct = float(_sqdist(X, X[trial]).min(axis=1).sum())
                    if cost - ct > best_gain:
                        best_gain, best_swap = cost - ct, (mi, oi)
            if best_swap is None:
                break
            med[best_swap[0]] = best_swap[1]
            D2 = _sqdist(X, X[med])
            nearest = D2.min(axis=1)
            labels = D2.argmin(axis=1)
            cost = float(nearest.sum())

        if cost < best_cost:
            best_cost, best_labels, best_medoids = cost, labels.copy(), med.copy()
    return best_labels, best_medoids, best_cost


def silhouette_scores(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-point Silhouette Coefficient with squared Euclidean distance.

    a(i) = mean sq-distance to own cluster (excluding i), b(i) = min over
    other clusters of the mean sq-distance, s = (b - a)/max(a, b).
    Singleton clusters get s = 0 (MATLAB convention).
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels).ravel()
    n = X.shape[0]
    D2 = _sqdist(X, X)
    clusters = np.unique(labels)
    silh = np.zeros(n, dtype=np.float64)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        ns = int(same.sum())
        if ns == 0:
            continue
        a = D2[i, same].sum() / ns
        b = np.inf
        for c in clusters:
            if c == labels[i]:
                continue
            mask = labels == c
            if mask.any():
                b = min(b, D2[i, mask].sum() / int(mask.sum()))
        if np.isfinite(b):
            silh[i] = (b - a) / max(a, b)
    return silh


def kmedoids_sectors(angles_deg: np.ndarray, wet: np.ndarray,
                     k_range=range(2, 11), seed: int = 42,
                     details: Optional[dict] = None
                     ) -> Tuple[np.ndarray, int, float]:
    """Sector labels by K-Medoids, k selected by max mean silhouette.

    Replicates baseline Stage 2: per k in k_range, 5 k-means++ restarts;
    k_best = argmax mean SC; final run at k_best with 50 restarts.

    details: optional dict filled with 'sc_table' (list of (k, mean_SC)),
    'medoid_idx', 'features'. Returns (labels 0-based (nCP,), k_best,
    mean silhouette at k_best).
    """
    angles = np.asarray(angles_deg, dtype=np.float64).ravel()
    wet = np.asarray(wet, dtype=np.float64).ravel()
    X = build_features(angles, wet)

    sc_table: List[Tuple[int, float]] = []
    for k in k_range:
        lab, _, _ = pam_kmedoids(X, k, n_replicates=5, max_iter=1000,
                                 seed=seed)
        sc_table.append((int(k), float(silhouette_scores(X, lab).mean())))
    k_best = max(sc_table, key=lambda t: t[1])[0]

    labels, medoid_idx, _ = pam_kmedoids(X, k_best, n_replicates=50,
                                         max_iter=5000, seed=seed)
    mean_sc = float(silhouette_scores(X, labels).mean())
    if details is not None:
        details["sc_table"] = sc_table
        details["medoid_idx"] = medoid_idx
        details["features"] = X
    return labels, k_best, mean_sc


# ---------------------------------------------------------------------------
# WET proxy from the dij cache
# ---------------------------------------------------------------------------
def wet_proxy_from_dij(D_ctv: sparse.spmatrix, ctv_mask: np.ndarray,
                       spot_beam: np.ndarray, spot_energy: np.ndarray,
                       n_beams: int = N_CONTROL_POINTS) -> np.ndarray:
    """Per-beam WET proxy (mm) from the nominal Dij, CPU only.

    Semantics: for beam b, take the highest energy layer among spots
    that deposit any dose in the CTV (column of D restricted to CTV
    voxels has nnz > 0); the proxy WET is the water-equivalent range of
    that energy (energy_to_range_mm). Rationale: the deepest layer the
    optimizer can use at angle b must reach the distal CTV edge, so its
    range approximates the radiological path length (the baseline's b_raw uses
    the mean CT-derived spot WET + RS WET instead; the proxy tracks the
    same angular trend).

    D_ctv: dose-influence matrix (n_voxels, n_spots), any scenario with
    CTV geometry of the nominal plan (nominal D_0 is the convention).
    ctv_mask: linear voxel indices of the CTV.
    spot_beam: 1-based beam (== control point) index per spot.
    Returns wet_proxy (n_beams,) mm; beams without CTV dose get 0.
    """
    D = D_ctv.tocsr()[np.asarray(ctv_mask, dtype=np.int64), :].tocsc()
    has_ctv = np.diff(D.indptr) > 0
    sb = np.asarray(spot_beam).ravel().astype(np.int64)
    en = np.asarray(spot_energy).ravel().astype(np.float64)
    wet = np.zeros(n_beams, dtype=np.float64)
    for b in range(1, n_beams + 1):
        m = has_ctv & (sb == b)
        if m.any():
            wet[b - 1] = energy_to_range_mm(en[m].max())
    return wet


def wet_proxy_from_cache(patient: str) -> np.ndarray:
    """WET proxy (n_beams,) mm straight from the patient's dij cache."""
    from steps_data_loader import _csr_from_npy, extract_ctv_mask

    cache = str(patient_cache_dir(patient))
    D = _csr_from_npy("D", cache, _cache_shape(cache))
    return wet_proxy_from_dij(
        D, extract_ctv_mask(str(Path(cache) / "main_data.npz")),
        np.load(str(Path(cache) / "spot_beam_info.npy")),
        np.load(str(Path(cache) / "spot_energies.npy")),
        n_beams=int(np.load(str(Path(cache) / "gantry_angles.npy")).size),
    )


def _cache_shape(cache: str) -> Tuple[int, int]:
    import json
    with open(str(Path(cache) / "robust_meta.json")) as f:
        return tuple(json.load(f)["shape"])


# ---------------------------------------------------------------------------
# baseline result loading
# ---------------------------------------------------------------------------
@dataclass
class baselineSectorData:
    """baseline Stage-2 K-Medoids result (kmedoids_sectors.mat)."""
    labels: np.ndarray        # (72,) 0-based sector id per CP
    k_best: int
    gantry_angles: np.ndarray
    sc_table: np.ndarray      # (n_k, 2) [k, mean_SC]
    mean_sc: float


def load_baseline_sector_data(patient: str) -> Optional[baselineSectorData]:
    """Full baseline sector result, or None if unavailable."""
    path = BASELINE_RESULT_ROOT / patient / "delivery" / "kmedoids_sectors.mat"
    if not path.exists():
        return None
    m = sio.loadmat(str(path))
    return baselineSectorData(
        labels=m["idx"].ravel().astype(np.int64) - 1,   # 1-based -> 0-based
        k_best=int(m["k_best"].ravel()[0]),
        gantry_angles=m["gantry_angles"].ravel().astype(np.float64),
        sc_table=np.asarray(m["SC_table"], dtype=np.float64),
        mean_sc=float(m["meanSC_final"].ravel()[0]),
    )


def load_baseline_sectors(patient: str) -> Optional[np.ndarray]:
    """baseline sector labels (72,) 0-based from kmedoids_sectors.mat.

    Reads {BASELINE_RESULT_ROOT}/{patient}/delivery/kmedoids_sectors.mat
    (MATLAB v7, scipy.io) field 'idx' (72x1 uint8, 1-based cluster id
    per control point, CP order = gantry angle 0..355 deg). Returns
    None if the file or field is missing.
    """
    data = load_baseline_sector_data(patient)
    return None if data is None else data.labels


def load_baseline_wet(patient: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """the baseline's (gantry_angles, b_normalized) from wet_per_controlpoint.mat.

    b_normalized is the min-max normalized mean spot WET baseline clustered
    on; using it as the wet input of kmedoids_sectors() reproduces the
    baseline feature space exactly. None if unavailable.
    """
    path = BASELINE_RESULT_ROOT / patient / "delivery" / "wet_per_controlpoint.mat"
    if not path.exists():
        return None
    m = sio.loadmat(str(path))
    return (m["gantry_angles"].ravel().astype(np.float64),
            m["b_normalized"].ravel().astype(np.float64))


# ---------------------------------------------------------------------------
# Label-set comparison (cluster ids are arbitrary -> greedy matching)
# ---------------------------------------------------------------------------
def match_sectors(labels_ref: np.ndarray, labels_new: np.ndarray
                  ) -> Tuple[np.ndarray, Dict[int, int], float]:
    """Align arbitrary cluster ids of labels_new onto labels_ref.

    Greedy matching by descending contingency-table count (clusters are
    unordered). Returns (labels_new remapped, mapping new->ref,
    agreement fraction).
    """
    ref = np.asarray(labels_ref).ravel()
    new = np.asarray(labels_new).ravel()
    if ref.size != new.size:
        raise ValueError("label arrays must have equal length")
    counts: Dict[Tuple[int, int], int] = {}
    for a, b in zip(ref, new):
        counts[(int(b), int(a))] = counts.get((int(b), int(a)), 0) + 1
    pairs = sorted(counts.items(), key=lambda kv: -kv[1])
    mapping: Dict[int, int] = {}
    used_ref = set()
    for (b, a), _ in pairs:
        if b not in mapping and a not in used_ref:
            mapping[b] = a
            used_ref.add(a)
    for b in np.unique(new):  # unmatched new clusters (different k)
        mapping.setdefault(int(b), -1)
    remapped = np.array([mapping[int(b)] for b in new], dtype=np.int64)
    agreement = float(np.mean(remapped == ref))
    return remapped, mapping, agreement


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
@dataclass
class SectorResult:
    """Sector assignment for one patient."""
    labels: np.ndarray        # (nCP,) 0-based sector id
    source: str               # 'baseline' | 'kmedoids'
    k: int
    gantry_angles: np.ndarray
    silhouette: Optional[float] = None
    details: dict = field(default_factory=dict)


def get_sectors(patient: str, wet: Optional[np.ndarray] = None,
                angles: Optional[np.ndarray] = None,
                k_range=range(2, 11), seed: int = 42) -> SectorResult:
    """Sector labels for a patient: the baseline's own result first (fair
    alignment with the baseline), fallback to our K-Medoids.

    wet: per-CP WET for the fallback path; if None it is estimated by
    wet_proxy_from_cache(patient). angles: per-CP gantry angles for the
    fallback path; if None they are read from the patient's dij cache.
    """
    baseline = load_baseline_sector_data(patient)
    if baseline is not None:
        return SectorResult(labels=baseline.labels, source="baseline",
                            k=baseline.k_best,
                            gantry_angles=baseline.gantry_angles,
                            silhouette=baseline.mean_sc,
                            details={"sc_table": baseline.sc_table})

    if angles is None:
        angles = np.load(str(patient_cache_dir(patient) /
                             "gantry_angles.npy")).astype(np.float64)
    if wet is None:
        wet = wet_proxy_from_cache(patient)
    details: dict = {}
    labels, k_best, mean_sc = kmedoids_sectors(angles, wet, k_range=k_range,
                                               seed=seed, details=details)
    return SectorResult(labels=labels, source="kmedoids", k=k_best,
                        gantry_angles=angles, silhouette=mean_sc,
                        details=details)
