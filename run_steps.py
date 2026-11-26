"""STEPS batch driver: generate plans for the cohort.

Runs steps_pipeline.py for each patient with the STEPS configuration:
switching-time-weighted (beam, layer) group-LASSO sparsification,
coverage-aware simulated-annealing layer scheduling (steps_dp_sched) with
the post-polish winner rule, and IPOPT refinement.

Usage: python run_steps.py --patients patient_01 patient_02 [--group-lam-p 0.5]
       python run_steps.py            # all 14 patients
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
RESULT_ROOT = Path(os.environ.get("STEPS_RESULT_ROOT", "results"))
LOG_DIR = RESULT_ROOT / "logs"
ALL_PATIENTS = ["patient_01", "patient_02", "patient_03", "patient_04",
                "patient_05", "patient_06", "patient_07", "patient_08",
                "patient_09", "patient_10", "patient_11", "patient_12",
                "patient_13", "patient_14"]
TAG = ""


def steps_env(group_lam_p: str) -> dict:
    return {
        "STL_TAG": TAG,
        "STL_SCHEDULER": "dp",
        "STL_GROUP_LAM": "2",
        "STL_MAX_ITER_P": "2000",
        "STL_MAX_ITER_D": "1000",
        # Small-mu rungs keep cheap schedules explorable.
        "STL_MU_LADDER": "5,20,50,200,800,3000",
        # d95 worst-scenario coverage proxy.
        "STL_COV_PROXY": "d95",
        "STL_MAX_ITER_C1": "150",
        "STL_EBEST_ENVELOPE": "1",
        "STL_EBEST_HEADROOM": "8",
        "STL_CANDIDATE_CAP": "ebest",
        # Post-polish winner rule.
        "STL_SCHED_PICK": "postw",
        "STL_MU_TOPK": "3",
        "STL_WIN_D95_MIN": "51.3",
        "STL_TLSW_MAX": "70",
        "STL_BDT_ACTUAL": "1",
        "STL_N_ROUNDS": "1",
        # Optional time-weighted group-LASSO in polish stages.
        "STL_GROUP_LAM_P": group_lam_p,
    }


def bdt_of(metrics_path: Path) -> float | None:
    try:
        m = json.loads(metrics_path.read_text())
        return float(m["bdt"]["paper"]["BDT_total_s"])
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--group-lam-p", default="0")
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    patients = args.patients or ALL_PATIENTS
    for patient in patients:
        out = RESULT_ROOT / patient / "metrics" / f"metrics_15scen_{TAG}.json"
        if out.exists():
            print(f"[steps] {patient}: {TAG} metrics exist, skip", flush=True)
            continue
        env = dict(os.environ, **steps_env(args.group_lam_p))
        log_path = LOG_DIR / f"steps_{patient}.log"
        print(f"[steps] {patient}: launching (glp={args.group_lam_p}) "
              f"-> {log_path.name}", flush=True)
        t0 = time.time()
        with open(log_path, "w") as lf:
            r = subprocess.run(
                [sys.executable, "-u", str(CODE / "steps_pipeline.py"),
                 "--patient", patient],
                stdout=lf, stderr=subprocess.STDOUT, env=env)
        ok = r.returncode == 0 and out.exists()
        bdt = bdt_of(out)
        print(f"[steps] {patient}: {'OK' if ok else 'FAIL'} "
              f"({time.time() - t0:.0f}s, rc={r.returncode}, BDT {bdt})",
              flush=True)
    print("[steps] queue finished.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
