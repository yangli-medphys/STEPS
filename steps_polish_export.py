"""Export STEPS active-spot support masks for the IPOPT final polish.

For each patient, reads optimization/w_final_<tag>.npz (x_support on the
deliverable support, support_global column indices) and writes
optimization/sculpt_active_<tag>.mat with a logical mask over the FULL spot
domain: exactly the spots where the deliverable plan has x_support > 0.

The MATLAB polish (steps_polish_ipopt.m) re-solves the fluence on these
columns with matRad IPOPT under the same plan_weights CSV; the delivery
schedule (layers per CP) is untouched, so BDT can only move via total MU
and spots that IPOPT itself sets to zero.

Usage: python steps_polish_export.py [--tag steps] [--patients ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from steps_config import PATIENTS, patient_cache_dir, patient_result_dir


def export_patient(patient: str, tag: str = "steps") -> None:
    w_path = (patient_result_dir(patient) / "optimization" /
              f"w_final_{tag}.npz")
    w = np.load(w_path)
    x_sup = w["x_support"]
    support = w["support_global"].astype(np.int64)

    cache = patient_cache_dir(patient)
    main = np.load(cache / "main_data.npz", allow_pickle=True)
    n_spots = int(main["num_spots"])

    keep = np.zeros(n_spots, dtype=bool)
    keep[support[x_sup > 0]] = True
    out = (patient_result_dir(patient) / "optimization" /
           f"sculpt_active_{tag}.mat")
    sio.savemat(out, {"keep": keep.astype(np.uint8),
                      "support_global": support + 1,  # 1-based for MATLAB
                      "n_spots": n_spots})
    print(f"[OK] {patient}: {int(x_sup[x_sup > 0].size)} active spots / "
          f"{support.size} support / {n_spots} full -> {out.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="steps")
    ap.add_argument("--patients", nargs="+", default=None)
    args = ap.parse_args()
    for p in (args.patients or PATIENTS):
        export_patient(p, args.tag)
    print("ALL active-support masks exported")
