"""Generate the FE data sets (independent second simulator): training pool 128 (scrambled Sobol in Theta_ID),
calibration 64 and ID test 80 (uniform in Theta_ID), OOD test 40 (uniform in Theta_X minus Theta_ID).
Each design is also evaluated with the RM for the cross-model comparison."""
import numpy as np, time, sys, pickle, warnings
from multiprocessing import Pool
import rm, fe
from gen_data import LO_X, HI_X

warnings.filterwarnings("ignore")


def run(theta):
    out = dict(theta=theta)
    t0 = time.time()
    try:
        r = fe.simulate(theta)
        out.update(ok=True, t=r["t_coarse"], tau=r["tau_coarse"], eta=r["eta"], D=r["D"], E=r["E"], F=r["F"],
                   D_raw=r["D_raw"], F_raw=r["F_raw"],
                   fill=r["rib_fill"], vol_change=r["vol_change"], vol_resid=r["vol_resid"])
    except Exception as e:
        out.update(ok=False, err=str(e))
    out["time"] = time.time() - t0
    q = rm.simulate(theta)
    out["rm"] = dict(t=q["t_coarse"], eta=q["eta"], D=q["D"], E=q["E"], F=q["F"])
    return out


def make_sets(seed=4242):
    rng = np.random.default_rng(seed)
    pool = rm.sample_box(128, rng)
    cal = rm.LO + rng.random((64, 9)) * (rm.HI - rm.LO)
    test = rm.LO + rng.random((80, 9)) * (rm.HI - rm.LO)
    ood = []
    while len(ood) < 40:
        x = LO_X + rng.random(9) * (HI_X - LO_X)
        if (not np.all((x >= rm.LO) & (x <= rm.HI))) and (1.0 - x[3] - x[4]) >= 0.05:
            ood.append(x)
    return dict(pool=pool, cal=cal, test=test, ood=np.array(ood))


def run_safe(pool, thetas, timeout=900):
    """Run the designs in parallel; a worker that dies (e.g. a fatal BLAS error inside the sparse solver) or exceeds the
    timeout is recorded as a failed run instead of blocking the pool."""
    asy = [pool.apply_async(run, (th,)) for th in thetas]
    out = []
    for th, a in zip(thetas, asy):
        try:
            out.append(a.get(timeout=timeout))
        except Exception as e:
            out.append(dict(theta=th, ok=False, err="worker lost: %s" % type(e).__name__, time=float(timeout),
                            rm=(lambda q: dict(t=q["t_coarse"], eta=q["eta"], D=q["D"], E=q["E"], F=q["F"]))(rm.simulate(th))))
    return out


if __name__ == "__main__":
    import os
    sets = make_sets()
    res = {}
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", "2")), maxtasksperchild=1) as p:
        for k in ["test", "pool", "cal", "ood"]:
            res[k] = run_safe(p, list(sets[k]))
            nok = sum(r["ok"] for r in res[k])
            print(k, len(res[k]), "ok", nok, f"{time.time() - t0:.0f}s", flush=True)
            pickle.dump(res, open("../data/fe_datasets.pkl", "wb"))
    print("done", time.time() - t0)
