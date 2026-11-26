"""Assemble STEPS artifacts from the MATLAB IPOPT polish.

For each patient with optimization/plan_w_sculpt_polish_<tag>.mat (written
by steps_polish_ipopt.m, w_star on the active spot columns), this script
re-evaluates the polished plan through EXACTLY the same code path as the
STEPS pipeline (evaluate_plan + delivery_report from steps_pipeline), so
the polished metrics/BDT are convention-identical to the pipeline output:

  optimization/w_final_<tag>.npz      (x_support, support_global,
                                       norm_scale, w_final_full)
  metrics/metrics_15scen_<tag>.json
  delivery/bdt_<tag>.json             (T_LSW reused from the pipeline run:
                                       the delivery schedule is unchanged
                                       by the polish)

Usage: python steps_polish_assemble.py [--tag steps] [--patients patient_13 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from steps_config import (N_FRACTIONS, PATIENTS, ensure_result_dirs,
                              patient_result_dir)
from steps_pipeline import (delivery_report, evaluate_plan,
                                load_or_build_reduced, stage_a, _jsonable)


def assemble_patient(patient: str, tag: str = "steps", base_tag: str = "steps") -> bool:
    dirs = ensure_result_dirs(patient)
    plan_path = dirs["optimization"] / f"plan_w_sculpt_polish_{tag}.mat"
    w18_path = dirs["optimization"] / f"w_final_{base_tag}.npz"
    bdt_base_path = dirs["delivery"] / f"bdt_{base_tag}.json"
    if not plan_path.exists():
        print(f"[skip] {patient}: no polish plan yet ({plan_path.name})")
        return False

    # polished weights on kept (active) columns (v7.3 -> h5py)
    import h5py
    with h5py.File(str(plan_path), "r") as f:
        keep = np.asarray(f["keep"]).ravel().astype(bool)
        w_kept = np.asarray(f["w_star"]).ravel().astype(np.float64)

    w18 = np.load(w18_path)
    support = w18["support_global"].astype(np.int64)
    assert np.all(np.diff(support) > 0), f"{patient}: support not ascending"
    kept_global = np.flatnonzero(keep)
    pos = np.searchsorted(support, kept_global)
    assert np.all(support[pos] == kept_global), \
        f"{patient}: polished support not a subset of the base support"

    x_sup = np.zeros(support.size, dtype=np.float64)
    x_sup[pos] = w_kept

    # same evaluation path as the pipeline run
    ctx = stage_a(patient, dirs, light=True)
    D, _ = load_or_build_reduced(ctx.cache, support)
    ctv = ctx.masks["CTV"]
    metrics, norm_scale, _ = evaluate_plan(D, x_sup, ctx.masks, ctv,
                                           ctx.voxel_vol_cc)
    x_full = np.zeros(ctx.spots["beam"].size)
    x_full[support] = x_sup
    t_lsw_base = json.loads(bdt_base_path.read_text())["paper"]["T_LSW"]
    bdt = delivery_report(x_full, ctx.spots, norm_scale, t_lsw_base)

    np.savez(str(dirs["optimization"] / f"w_final_{tag}.npz"),
             x_support=x_sup, support_global=support, norm_scale=norm_scale,
             w_final_full=x_full * N_FRACTIONS * norm_scale)
    (dirs["metrics"] / f"metrics_15scen_{tag}.json").write_text(
        json.dumps(_jsonable(metrics), indent=1))
    (dirs["delivery"] / f"bdt_{tag}.json").write_text(
        json.dumps(_jsonable(bdt), indent=1))

    cs = metrics["CTV"]["stats"]
    p = bdt["paper"]
    print(f"[OK] {patient}: BDT_arc {p['T_BDT_arc']:.2f}s "
          f"(n_active {p['n_active']}, MU {p['total_MU']:.1f}) | "
          f"HI {cs['HI']['nominal']:.3f} | CI {cs['CI']['nominal']:.4f} | "
          f"D95w {cs['D95']['worst']:.3f} | CIband {cs['CI']['bandwidth']:.4f}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--tag", default="steps")
    ap.add_argument("--base-tag", default="steps")
    args = ap.parse_args()
    n_ok = sum(assemble_patient(p, args.tag, args.base_tag)
               for p in (args.patients or PATIENTS))
    print(f"assembled {n_ok} patient(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
