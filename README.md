# Certified physics-consistent surrogates for multi-pass spinning

Code and data for the paper *"Distance-aware conformal certification of physics-consistent surrogates for risk-controlled design and
reliability analysis: Application to multi-pass spinning"* (submitted to *Reliability Engineering &
System Safety*).

## Contents

| Folder | Content |
|---|---|
| `code/` | Reference model (`rm.py`), independent axisymmetric finite element model (`fe.py`), surrogates, physics-consistent projection (`projection.py`), Lipschitz–conformal certificate (`cert.py`), experiments (`exp_*.py`), figures (`fig*.py`) and table/number generators (`make_tables*.py`) |
| `data/` | `datasets.npz` (reference-model data: training pool 2048, calibration 256, ID test 1000, OOD test 500) and `fe_datasets.pkl` (FE data: 312 designs; non-converged runs are kept with `ok=False` and the error message) |
| `results/` | All result files (JSON/NPZ) and run logs |
| `tex/` | Generated tables and number macros used in the manuscript |

## Requirements

Python ≥ 3.11 with numpy, scipy, scikit-learn, matplotlib; additionally jax and optax for the neural surrogates
(`surrogate.py`) and pymoo 0.6 for the design study.

## Reproduction (run inside `code/`)

```bash
python gen_data.py                                   # reference-model data sets
python exp_accuracy.py nn; python exp_accuracy.py gp; python exp_accuracy.py ens
python exp_ablation.py
python exp_cert.py 128 pcgpr; python exp_cert.py 64,256 pcgpr; python exp_cert.py 128 pcs
python exp_lw.py                                     # locally weighted conformal baselines
python exp_agnostic.py                               # regressors without a predictive variance
python exp_map.py; python exp_opt.py; python exp_sobol.py
python exp_akmcs.py R1; python exp_akmcs.py R2; python exp_akmcs.py R3
python exp_akmcs_local.py R1 R2 R3; python check_gp_noise.py
python exp_bench_cov.py                              # coverage on standard reliability benchmarks
python exp_bench_rel.py 8                            # failure-probability estimation incl. rare events (8 processes)
python exp_bench_rel2.py 8                           # ESC, AK-MCS-C2, fresh final check, AK-IS and CoS-IS baselines
python exp_opt2.py 4                                 # design loop with fresh calibration data per round
for d in R1 R2 R3; do for s in 0 1 2; do python exp_akmcs_fresh.py $d $s; done; done   # CoS-MCS with fresh final check
NPROC=8 python gen_fe_data.py; python fe_verify.py 8; python exp_fe.py   # finite element transfer study
python exp_fe_opt.py 8                               # certify-or-simulate design with the FE model
python fig1_process.py; python fig3_rm.py; python fig4_learning.py; python fig5_fields.py
python fig6_cert.py; python fig7_map.py; python fig8_opt.py; python fig9_sobol.py; python fig10_akmcs.py
python make_tables.py; python make_tables_new.py; python make_tables_fe.py; python make_tables_v7.py; python make_tables_v9.py
```

Every number quoted in the manuscript is written by the `make_tables*.py` scripts from the result files.
Run times refer to a multi-core workstation; the reference model takes about 0.2 s and the FE model about 50 s per design
on one core.

## License

MIT License (code) and CC BY 4.0 (data).
