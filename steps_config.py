"""STEPS global configuration: paths, patient cohort, baseline-aligned objectives.

All STEPS modules import from here so that paths, the patient cohort and
the optimization-objective specification (mirrored from code_the baseline's
plan_weights_D1_ringpenalty.csv) live in exactly one place.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("STEPS_DATA_ROOT", r"data"))
CACHE_ROOT = Path(os.environ.get("STEPS_CACHE_ROOT", str(DATA_ROOT / "dij_cache")))
RESULT_ROOT = Path(os.environ.get("STEPS_RESULT_ROOT", r"results"))
BASELINE_CODE_DIR = Path(os.environ.get("BASELINE_CODE_DIR", r"baseline_code"))
BASELINE_RESULT_ROOT = Path(os.environ.get("BASELINE_RESULT_ROOT", r"baseline_results"))
BASELINE_WEIGHTS_CSV = BASELINE_CODE_DIR / "plan_weights_D1_ringpenalty.csv"
BASELINE_SUMMARY_XLSX = BASELINE_RESULT_ROOT / "all_patients_full_metrics_by_category.xlsx"
BDL_PATH = CODE_DIR / "BDL_DN_RangeShifter_GTR4_1MeV_linear.txt"

# ---------------------------------------------------------------------------
# Cohort (14 brain patients, all 54 Gy / 27 fx)
# 14-patient cohort (12 primary + 2 validation extension).
# ---------------------------------------------------------------------------
PATIENTS: List[str] = [
    "patient_01", "patient_02", "patient_03", "patient_04",
    "patient_05", "patient_06", "patient_07", "patient_08",
    "patient_09", "patient_10", "patient_11", "patient_12",
    "patient_13", "patient_14",
]

N_FRACTIONS = 27
DOSE_PER_FRACTION_GY = 2.0
TOTAL_DOSE_GY = 54.0
RBE = 1.1
N_SCENARIOS = 15          # 1 nominal + 14 robust (setup +/-3 mm, range +/-3%)

# Fixed OAR evaluation order (full_metrics_eval_15scen.m L127-132)
OAR_EVAL_ORDER: List[str] = [
    "BrainStem", "Eye L", "Eye R", "OpticNerve L", "OpticNerve R",
    "OpticChiasm", "Lens L", "Lens R", "Cochlea L", "Cochlea R",
]


def patient_data_dir(patient: str) -> Path:
    return DATA_ROOT / f"{patient}_robust"


def patient_cache_dir(patient: str) -> Path:
    return CACHE_ROOT / patient.lower()


def patient_result_dir(patient: str) -> Path:
    return RESULT_ROOT / patient


def baseline_patient_result_dir(patient: str) -> Path:
    return BASELINE_RESULT_ROOT / patient


# ---------------------------------------------------------------------------
# baseline-aligned optimization objectives (plan_weights_D1_ringpenalty.csv)
# ---------------------------------------------------------------------------
@dataclass
class ObjectiveSpec:
    """One matRad-style dose objective.

    dose_gy / pct are total-course values as written in the CSV; divide
    dose_gy by N_FRACTIONS for the per-fraction optimization problem.
    robustness: 'VWWC' (voxel-wise worst case) or 'none' (nominal only).
    """
    structure: str
    obj_type: str            # 'MaxDVH' | 'MinDVH' | 'SquaredDeviation' | 'SquaredOverdosing'
    dose_gy: float
    pct: float               # volume percent for DVH objectives, else 0
    penalty: float
    robustness: str

    @property
    def dose_per_fraction_gy(self) -> float:
        return self.dose_gy / N_FRACTIONS


_OBJECTIVE_NAME_MAP = {
    "dmax": "MaxDVH",
    "d95": "MinDVH",
    "d95%": "MinDVH",
    "squareddeviation": "SquaredDeviation",
    "squaredoverdosing": "SquaredOverdosing",
}


def load_objective_specs(csv_path: Optional[Path] = None) -> List[ObjectiveSpec]:
    """Parse plan_weights_D1_ringpenalty.csv into ObjectiveSpec list."""
    csv_path = csv_path or BASELINE_WEIGHTS_CSV
    specs: List[ObjectiveSpec] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            structure = row["Structure"].strip()
            if not structure or structure == "Row":
                continue
            params = row["Parameters"].strip().strip("{}").split(",")
            dose_gy = float(params[0])
            pct = float(params[1]) if len(params) > 1 else 0.0
            obj_type = _OBJECTIVE_NAME_MAP[row["Objective"].strip().lower()]
            specs.append(ObjectiveSpec(
                structure=structure,
                obj_type=obj_type,
                dose_gy=dose_gy,
                pct=pct,
                penalty=float(row["Penalty"]),
                robustness=row["Robustness"].strip(),
            ))
    return specs


# ---------------------------------------------------------------------------
# Delivery-time model constants (paper Eq. A1-A8, calc_delivery_time_paper_style)
# ---------------------------------------------------------------------------
POLY_T_LSW = (-3.968e-8, 1.652e-5, -0.002477, 0.165, 0.4641)  # Eq. A8/S5 (dE >= 0); 2026-11-21 修正(原误 -3.9368e-8)
MU_ACTIVE_THRESHOLD = 0.02
T_GANTRY_S = 69.88
GANTRY_OMEGA_DEG_S = 6.0
GANTRY_ALPHA_DEG_S2 = 0.6
N_CONTROL_POINTS = 72
CP_SPACING_DEG = 5.0


def t_lsw(delta_e_mev: float) -> float:
    """Energy-layer switching time, Eq. A8 polynomial branch (abs delta E)."""
    de = abs(delta_e_mev)
    a, b, c, d, e = POLY_T_LSW
    return a * de**4 + b * de**3 + c * de**2 + d * de + e


def ensure_result_dirs(patient: str) -> Dict[str, Path]:
    """Create and return the per-patient result directory layout (mirrors baseline)."""
    base = patient_result_dir(patient)
    dirs = {k: base / k for k in
            ("optimization", "metrics", "delivery", "figures", "logs")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs
