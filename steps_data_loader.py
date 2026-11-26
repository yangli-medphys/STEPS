"""
SCULPT MVE-0: data loading and index mapping.

Data source: dij_cache/<patient>/ (float32 csr components, mmap-wrapped, no copies).
Scenario convention: robust scenario 0 == nominal scenario. load_dij returns the 15
scenarios; scenarios[0] is the nominal D.

For the chenjingze case, the Dij matrices were generated from the BDL
`BDL_DN_RangeShifter_GTR4_1MeV_linear.txt` (Shenzhen Proton Center GTR4, IBA nozzle).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.abspath(__file__))
# Default cache directory now points to the chenjingze BDL-based data set.
DEFAULT_CACHE_DIR = os.environ.get("STEPS_CACHE_DIR", os.path.join(ROOT, "dij_cache"))
FAST_DIR = DEFAULT_CACHE_DIR
MAIN_NPZ = os.path.join(FAST_DIR, "main_data.npz")


def get_cache_dir() -> str:
    return os.environ.get("STEPS_CACHE_DIR", os.path.join(ROOT, "dij_cache"))


def _csr_from_npy(stem: str, cache_path: str, shape) -> sparse.csr_matrix:
    """stem is e.g. 'robust_3'; files are {stem}_data.npy etc."""
    if stem.startswith("robust_"):
        names = (f"{stem}_data.npy", f"{stem}_indices.npy", f"{stem}_indptr.npy")
    else:
        names = ("D_data.npy", "D_indices.npy", "D_indptr.npy")
    data = np.load(os.path.join(cache_path, names[0]), mmap_mode="r")
    indices = np.load(os.path.join(cache_path, names[1]), mmap_mode="r")
    indptr = np.load(os.path.join(cache_path, names[2]), mmap_mode="r")
    return sparse.csr_matrix((data, indices, indptr), shape=shape)


def load_num_particles_per_mu(cache_path: str = FAST_DIR) -> np.ndarray:
    """Load per-spot particles-per-MU used to convert x (1e6 protons) to MU."""
    path = os.path.join(cache_path, "num_particles_per_mu.npy")
    if os.path.exists(path):
        return np.load(path).astype(np.float64)
    # Fallback: try legacy ad-hoc filename.
    legacy = os.path.join(cache_path, "dij_structure_numParticlesPerMU.npy")
    if os.path.exists(legacy):
        return np.load(legacy).astype(np.float64)
    raise FileNotFoundError(f"num_particles_per_mu.npy not found in {cache_path}")


def _scale_to_mu(D: sparse.csr_matrix, npm: np.ndarray) -> sparse.csr_matrix:
    """Return D_MU where D_MU[:, j] = D[:, j] * npm[j] / 1e6.

    If D is in Gy/(1e6 protons) and npm is protons/MU, then D_MU is in Gy/MU
    and x in MU satisfies D_MU @ x = D @ (x * npm / 1e6).

    Keep float32 to avoid a 2x memory blow-up and to stay compatible with the
    GPU FISTA path (which casts x to float32 for SpMV).
    """
    D = D.tocsr()
    scale = (npm / 1e6).astype(np.float32, copy=False)
    # mmap-backed D.data is read-only; create a writeable scaled copy.
    new_data = D.data.astype(np.float32, copy=False) * scale[D.indices]
    return sparse.csr_matrix((new_data, D.indices.copy(), D.indptr.copy()),
                             shape=D.shape, dtype=np.float32)


def load_dij_fast(cache_path: str = FAST_DIR, n_scenarios: int = 15,
                  mu_scaled: bool = False) -> List[sparse.csr_matrix]:
    """Return [D_0, ..., D_14] as csr matrices (mmap-backed). D_0 is nominal.

    If mu_scaled=True, columns are scaled by numParticlesPerMU/1e6 so that
    the resulting x from the QP is directly in MU.
    """
    with open(os.path.join(cache_path, "robust_meta.json")) as f:
        shape = tuple(json.load(f)["shape"])
    stems = ["D"] + [f"robust_{u}" for u in range(1, n_scenarios)]
    Ds = [_csr_from_npy(stem, cache_path, shape) for stem in stems]
    if mu_scaled:
        npm = load_num_particles_per_mu(cache_path)
        # Parallel scaling across scenarios: each is independent and large.
        with ThreadPoolExecutor(max_workers=min(8, len(Ds))) as ex:
            Ds = list(ex.map(lambda D: _scale_to_mu(D, npm), Ds))
    return Ds


def build_index_mapping(cache_path: str = FAST_DIR) -> Dict:
    """Spot/beam/layer/energy index maps. spot_beam is 1-based, layers 1-based."""
    spot_beam = np.load(os.path.join(cache_path, "spot_beam_info.npy"))
    spot_layer = np.load(os.path.join(cache_path, "spot_energy_layer.npy"))
    spot_energy = np.load(os.path.join(cache_path, "spot_energies.npy"))
    angles = np.load(os.path.join(cache_path, "gantry_angles.npy"))
    layer_energy = {}  # layer id -> energy MeV (global, beam-independent per data)
    for lyr, en in zip(spot_layer, spot_energy):
        layer_energy.setdefault(int(lyr), float(en))
    return {
        "spot_to_beam": spot_beam,
        "spot_to_layer": spot_layer,
        "spot_to_energy": spot_energy,
        "layer_to_energy_MeV": layer_energy,
        "beam_to_angle_deg": {int(b + 1): float(a) for b, a in enumerate(angles)},
        "gantry_angles": angles,
    }


def load_aux(npz_path: str = MAIN_NPZ) -> Dict:
    """Load roi_indices / beam_to_spots / layer_to_spots / voxel arrays plus OAR constraints."""
    z = np.load(npz_path, allow_pickle=True)
    out = {
        "roi_indices": {k: np.asarray(v, dtype=np.int64) for k, v in z["roi_indices"].item().items()},
        "beam_to_spots": {int(k): np.asarray(v, dtype=np.int64) for k, v in z["beam_to_spots"].item().items()},
        "layer_to_spots": {tuple(k): np.asarray(v, dtype=np.int64) for k, v in z["layer_to_spots"].item().items()},
        "voxel_weight": np.asarray(z["voxel_weight"]),
        "voxel_prescription": np.asarray(z["voxel_prescription"]),
        "ctv_name": str(z.get("ctv_name", "CTV")),
        "ctv_prescription_gy": float(z.get("ctv_prescription_gy", 54.0)),
    }
    # OAR hard max-dose constraints (nominal only).
    if "oar_max_dose_names" in z:
        names = [str(n) for n in z["oar_max_dose_names"]]
        threshold = float(z.get("oar_max_dose_gy", 54.0))
        masks = []
        for name in names:
            if name in out["roi_indices"]:
                masks.append(out["roi_indices"][name])
        if masks:
            out["oar_max_dose_mask"] = np.concatenate(masks).astype(np.int64)
        else:
            out["oar_max_dose_mask"] = np.array([], dtype=np.int64)
        out["oar_max_dose_threshold_gy"] = threshold
        out["oar_max_dose_names"] = names
    else:
        out["oar_max_dose_mask"] = np.array([], dtype=np.int64)
        out["oar_max_dose_threshold_gy"] = 54.0
        out["oar_max_dose_names"] = []
    return out


def extract_ctv_mask(npz_path: str = MAIN_NPZ) -> np.ndarray:
    """Return linear voxel indices for the CTV (used by downstream stages)."""
    z = np.load(npz_path, allow_pickle=True)
    roi_indices = z["roi_indices"].item()
    ctv_name = str(z.get("ctv_name", "CTV"))
    if ctv_name not in roi_indices:
        raise ValueError(f"CTV structure '{ctv_name}' not found in {list(roi_indices.keys())}")
    return np.asarray(roi_indices[ctv_name], dtype=np.int64)


def load_bdl(path: str = os.path.join(ROOT, "BDL_DN_RangeShifter_GTR4_1MeV_linear.txt")) -> Dict:
    """Parse the BDL text file and return a table of energy-dependent beam parameters.

    Returns dict with:
      - nominal_energy: np.ndarray of nominal energies (MeV)
      - mean_energy: np.ndarray of mean energies (MeV)
      - energy_spread: np.ndarray of sigma (MeV)
      - protons_per_mu: np.ndarray of Protons/MU
      - spot_size_x, spot_size_y, divergence_x, divergence_y: np.ndarray
      - range_shifter: dict with WET, density, material, type
    """
    lines = open(path).read().splitlines()
    # Header metadata
    rs = {}
    i = 0
    while i < len(lines) and not lines[i].startswith("Beam parameters"):
        if "Nozzle exit to Isocenter distance" in lines[i]:
            rs["nozzle_exit_to_iso"] = float(lines[i + 1])
        elif "SMX to Isocenter distance" in lines[i]:
            rs["smx_to_iso"] = float(lines[i + 1])
        elif "SMY to Isocenter distance" in lines[i]:
            rs["smy_to_iso"] = float(lines[i + 1])
        elif "RS_ID" in lines[i]:
            rs["id"] = lines[i].split("=")[1].split("#")[0].strip()
        elif "RS_type" in lines[i]:
            rs["type"] = lines[i].split("=")[1].split("#")[0].strip()
        elif "RS_material" in lines[i]:
            rs["material"] = int(lines[i].split("=")[1].split("#")[0].strip())
        elif "RS_density" in lines[i]:
            rs["density"] = float(lines[i].split("=")[1].split("#")[0].strip())
        elif "RS_WET" in lines[i]:
            rs["wet_mm"] = float(lines[i].split("=")[1].split("#")[0].strip())
        i += 1
    # Energy table
    n = int(lines[i + 1].split()[0])
    # skip blank and header
    j = i + 2
    while j < len(lines) and lines[j].strip() == "":
        j += 1
    header = lines[j].split()
    data = []
    for line in lines[j + 1:j + 1 + n]:
        if line.strip() == "":
            continue
        data.append([float(x) for x in line.split()])
    arr = np.array(data)
    return {
        "nominal_energy": arr[:, 0].astype(np.float32),
        "mean_energy": arr[:, 1].astype(np.float32),
        "energy_spread": arr[:, 2].astype(np.float32),
        "protons_per_mu": arr[:, 3].astype(np.float32),
        "spot_size_x": arr[:, 5].astype(np.float32),
        "divergence_x": arr[:, 6].astype(np.float32),
        "correlation_x": arr[:, 7].astype(np.float32),
        "spot_size_y": arr[:, 8].astype(np.float32),
        "divergence_y": arr[:, 9].astype(np.float32),
        "correlation_y": arr[:, 10].astype(np.float32),
        "range_shifter": rs,
        "columns": header,
    }


def bdl_index_for_energies(energies: np.ndarray, bdl: Dict) -> np.ndarray:
    """Return the BDL row index closest to each spot energy."""
    nom = bdl["nominal_energy"]
    return np.array([np.argmin(np.abs(nom - e)) for e in energies], dtype=np.int64)


def reconstruct_dose(D: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    """dose_vector = D @ x."""
    return np.asarray(D @ np.asarray(x, dtype=np.float64)).flatten()


def evaluate_dvh(dose: np.ndarray, mask: np.ndarray, prescription: float = 54.0) -> Dict:
    """CTV-style DVH metrics as % of prescription dose."""
    d = np.asarray(dose)[np.asarray(mask)]
    return {
        "d95": float(np.percentile(d, 5) / prescription * 100.0),
        "d98": float(np.percentile(d, 2) / prescription * 100.0),
        "dmean": float(d.mean() / prescription * 100.0),
        "dmax": float(d.max() / prescription * 100.0),
    }
