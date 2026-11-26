# STEPS: Switching-Time-weighted Energy-layer sparsification and coverage-aware Proton arc Scheduling

Source code for the STEPS proton arc therapy planning framework.
STEPS derives (beam, layer) group-sparsity weights from a machine-specific
energy-layer switching-time model and couples them with coverage-aware
simulated-annealing layer scheduling, followed by interior-point (IPOPT)
refinement, inside a scenario-wise worst-case robust planning workflow.

## Layout

| File | Role |
|---|---|
| `run_steps.py` | Batch driver: runs the full pipeline for each patient |
| `steps_pipeline.py` | Single-patient end-to-end pipeline (stages B, C1, C2, P, D, E) |
| `steps_config.py` | Global configuration: paths, cohort, physical constants |
| `steps_data_loader.py` | Dose-influence (dij) cache loading and index mapping |
| `steps_objectives.py` | Dose-fidelity objectives and switching-time-weighted group-LASSO penalty |
| `steps_solver.py` | Robust QP solvers (scenario-streamed FISTA driver) |
| `steps_gpu_fista.py` | GPU-accelerated monotone FISTA with backtracking |
| `steps_sector.py` | Sector partition handling (K-medoids, gantry angle + WET) |
| `steps_layer_sched.py` | Generic SA layer scheduler (state space, cost, coverage proxy) |
| `steps_dp_sched.py` | Direction-aware SA layer scheduling (GTR4 machine physics) |
| `steps_bdt.py` | Beam-delivery-time model (T_LSW / T_SSW / T_SDT) |
| `steps_metrics.py` | Plan-quality metrics (nominal and 15-scenario robust) |
| `steps_active_set.py` | CPAS active-set selection and reduced-matrix caching |
| `steps_polish_export.py` | Export active-spot support for the IPOPT polish (Python side) |
| `steps_polish_ipopt.m` | IPOPT final polish on the active support (MATLAB / matRad) |
| `steps_polish_batch.m` | MATLAB batch wrapper for the IPOPT polish |
| `steps_polish_assemble.py` | Re-assemble and re-evaluate the polished plan (Python side) |
| `BDL_DN_RangeShifter_GTR4_1MeV_linear.txt` | Machine beam-delivery data (GTR4) used by the timing model |

## Pipeline overview

1. **Stage B** — warm dense solve on the CPAS active set (GPU FISTA).
2. **Stage C1** — switching-time-weighted (beam, layer) group-LASSO
   continuation (monotone FISTA with backtracking and an acceptance guard).
3. **Stage C2** — coverage-aware simulated-annealing layer scheduling
   (direction-dependent switching-time cost; empty control points allowed;
   no cap on the number of selected layers per control point).
4. **Stage P** — fixed-schedule support polish; the post-polish winner rule
   selects the final schedule.
5. **Stage D** — MU cleanup and re-polish.
6. **Stage E** — prescription normalization, 15-scenario robust evaluation,
   delivery-time report, artifact export.
7. **IPOPT polish** — `steps_polish_export.py` → `steps_polish_ipopt.m` →
   `steps_polish_assemble.py` re-solves the fluence on the delivered spot
   support with matRad IPOPT; the delivery schedule is untouched.

## Configuration

All paths default to relative directories and can be overridden via
environment variables (see `steps_config.py`):

- `STEPS_DATA_ROOT` — planning data root (default `data`)
- `STEPS_CACHE_ROOT` — dose-influence cache root (default `data/dij_cache`)
- `STEPS_RESULT_ROOT` — result root (default `results`)
- `BASELINE_CODE_DIR` — reference baseline code directory (objective weights CSV)
- `BASELINE_RESULT_ROOT` — reference baseline result root

Algorithmic knobs are env-overridable `STL_*` variables defined at the top
of `steps_pipeline.py` and `run_steps.py`.

## Dependencies

- Python 3.10+ with numpy, scipy
- NVIDIA GPU with CuPy — required for the FISTA optimization stages
  (`steps_gpu_fista.py` imports CuPy unconditionally)
- MATLAB R2025b with matRad v3.2.2 and IPOPT (for the polish stage only)

## Data

This repository contains code only. Planning data are not included; the
cohort is anonymized and identified as `patient_01` … `patient_14`.

## Usage

```bash
python run_steps.py                     # full cohort
python run_steps.py --patients patient_01 patient_02
python steps_pipeline.py --patient patient_01 --from-stage C1
```

Polish chain (per patient, after the pipeline finishes):

```bash
python steps_polish_export.py --tag steps --patients patient_01
# in MATLAB:
steps_polish_batch({'patient_01'})
python steps_polish_assemble.py --tag steps --base-tag steps --patients patient_01
```
