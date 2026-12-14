"""Numerical verification of the FE model (v7): increment size and mesh refinement for the nominal design and three
further designs (high damage, high force, and a design at the 80th damage percentile of the v6 data).  Both the
regularised peak quantities used in the paper (nonlocal damage, filtered energy-based force) and the raw element /
nodal maxima are recorded.  Usage: python fe_verify.py [NPROC]"""
import numpy as np, json, time, sys, warnings
from multiprocessing import Pool
import fe

warnings.filterwarnings("ignore")
DESIGNS = {"nominal": [0.12, 800, 0.5, 0.42, 0.30, 2.9, 0.12, 620, 0.19],
           "A": [0.1111, 984.4317, 0.7452, 0.5308, 0.257, 2.6162, 0.0896, 519.0741, 0.2484],
           "B": [0.2107, 481.825, 0.2991, 0.3429, 0.2384, 3.0836, 0.1873, 604.8762, 0.1938],
           "C": [0.1534, 976.0354, 0.274, 0.35, 0.388, 2.64, 0.1434, 535.3202, 0.2081]}
LEVELS = [(128, 6, 0.02), (128, 6, 0.01), (160, 7, 0.02)]


def run(job):
    tag, (nz, nr, dd) = job
    fe.NZ, fe.NR, fe.DD = nz, nr, dd
    t = time.time()
    try:
        r = fe.simulate(np.array(DESIGNS[tag], float))
    except Exception as e:
        return dict(design=tag, nz=nz, nr=nr, dd=dd, err=str(e))
    return dict(design=tag, nz=nz, nr=nr, dd=dd, eta3=float(r["eta"][2]), D3=float(r["D"][2]), D3_raw=float(r["D_raw"][2]),
                E3=float(r["E"][2]), Fmax=float(r["F"].max()), Fmax_raw=float(r["F_raw"].max()),
                vol_resid=float(r["vol_resid"]), t=r["t_coarse"].tolist(), time=time.time() - t)


if __name__ == "__main__":
    jobs = [(d, lv) for d in DESIGNS for lv in LEVELS]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        out = p.map(run, jobs)
    for o in out:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != "t"}, flush=True)
    json.dump(out, open("../results/fe_verify.json", "w"))
