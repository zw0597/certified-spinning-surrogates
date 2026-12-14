"""Generate ID pool / calibration / ID test / OOD test datasets with the RM."""
import numpy as np, time, sys
from multiprocessing import Pool
import rm

LO_X = np.array([0.03, 300.0, 0.15, 0.25, 0.15, 2.15, 0.03, 440.0, 0.09])
HI_X = np.array([0.30, 1400.0, 0.85, 0.60, 0.45, 3.65, 0.24, 810.0, 0.30])


def run(theta):
    r = rm.simulate(theta)
    return np.concatenate([
        r["t_coarse"], r["t_fine"], r["eta"], r["D"], r["E"], r["F"], r["Tmax"],
        r["nrev"].astype(float), [r["t_form"], r["V_esc"], r["H_star"], r["d_fin"], r["vol_err"]],
        r["rib_fill"]])


def feasible_alpha(X):
    return (1.0 - X[:, 3] - X[:, 4]) >= 0.05


def make_sets(seed=2026):
    rng = np.random.default_rng(seed)
    pool = rm.sample_box(2048, rng)                      # scrambled Sobol, ID
    cal = rm.LO + rng.random((256, 9)) * (rm.HI - rm.LO)
    test = rm.LO + rng.random((1000, 9)) * (rm.HI - rm.LO)
    ood = []
    while len(ood) < 500:
        x = LO_X + rng.random(9) * (HI_X - LO_X)
        inside = np.all((x >= rm.LO) & (x <= rm.HI))
        if (not inside) and (1.0 - x[3] - x[4]) >= 0.05:
            ood.append(x)
    return dict(pool=pool, cal=cal, test=test, ood=np.array(ood))


if __name__ == "__main__":
    sets = make_sets()
    out = {}
    t0 = time.time()
    with Pool(2) as p:
        for k, X in sets.items():
            Y = np.array(p.map(run, list(X), chunksize=16))
            out[k + "_X"] = X
            out[k + "_Y"] = Y
            print(k, X.shape, Y.shape, f"{time.time() - t0:.1f}s", flush=True)
    np.savez_compressed("../data/datasets.npz", **out)
    print("done", time.time() - t0)
