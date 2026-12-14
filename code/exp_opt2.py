"""Experiment D2 (v9): certify-or-simulate design with FRESH calibration data in every round.

The 256 calibration simulations of the design study are split at random into five disjoint subsets: subset r is used
only in round r (r = 1..4) and subset 5 only for the final certification of the reported designs. Because no
calibration point is used twice, the calibration data of each round are independent of the training points added
in earlier rounds, and Theorem 1 applies exactly in every round (conditionally on the current training set).
The single-calibration CoS of exp_opt.py is rerun in the same software environment for comparison.
Usage: python exp_opt2.py NPROC"""
import numpy as np, json, time, sys
from multiprocessing import Pool
import common, gen_data
from exp_opt import (full_theta, rm_batch, SurProblem, fit_model, true_hv, build_bounds, run_nsga, certified,
                     D_LIM, F_LIM, GEN)


def add_sims(tr, Z, pool):
    TH = full_theta(Z)
    Y = np.array(pool.map(gen_data.run, list(TH)))
    I = common.IDX
    add = dict(theta=TH, x=common.to_x(TH), t=Y[:, I["t"]], eta=Y[:, I["eta"]], D=Y[:, I["D"]], E=Y[:, I["E"]],
               F=Y[:, I["F"]], t_form=Y[:, I["t_form"]], H_star=Y[:, I["H_star"]], tf=Y[:, I["tf"]], rib=Y[:, I["rib"]],
               Tmax=Y[:, I["Tmax"]], vol_err=Y[:, I["vol_err"]])
    return {k: np.concatenate([tr[k], add[k]]) for k in tr}


def cos(seed, tr0, cal, pool, fresh):
    t0 = time.time()
    tr = {k: v.copy() for k, v in tr0.items()}
    calls = len(tr0["x"])
    perm = np.random.default_rng(700 + seed).permutation(len(cal["x"]))
    chunks = np.array_split(perm, 5)
    cal_r = (lambda r: common.subset(cal, chunks[r])) if fresh else (lambda r: cal)
    model = fit_model(tr, seed)
    for rnd in range(4):
        B = build_bounds(model, tr, cal_r(rnd), "LCC-WQ")
        r = run_nsga(SurProblem(model, B), seed + 17 * rnd, gen=GEN // 4 if rnd < 3 else GEN)
        Z = r.X if r.X.ndim == 2 else r.X[None]
        if rnd == 3:
            break
        ok, _ = certified(B, common.to_x(full_theta(Z)))
        newZ = Z[~ok][:10]
        if len(newZ):
            tr = add_sims(tr, newZ, pool); calls += len(newZ)
            model = fit_model(tr, seed)
    B = build_bounds(model, tr, cal_r(4), "LCC-WQ")
    xz = common.to_x(full_theta(Z))
    ok, b = certified(B, xz)
    calls += int((~ok).sum())
    R = rm_batch(full_theta(Z), pool)                      # ground truth for assessment only
    feas_true = (R[:, 1] <= D_LIM) & (R[:, 2] <= F_LIM)
    ph = model["predict"](xz)
    err = np.c_[np.abs(ph["eta"][:, 2] - R[:, 0]), np.abs(ph["D"][:, 2] - R[:, 1]), np.abs(ph["F"].max(1) - R[:, 2])]
    tol = np.array([0.002, 0.010, 8.0])
    false_cert = float(np.mean(np.any(err[ok] > tol, 1))) if ok.any() else 0.0
    keep = ok | feas_true
    hv, feas = true_hv(Z[keep], R[keep])
    return dict(method="CoS-LCC-F" if fresh else "CoS-LCC-rerun", seed=seed, hf_calls=calls, time=time.time() - t0,
                hv=hv, feas_rate=float(feas.mean()), n_rep=int(keep.sum()), cert_rate=float(ok[keep].mean()),
                false_cert=false_cert, cert_infeasible=int(np.sum(ok & ~feas_true)))


if __name__ == "__main__":
    sets = common.load()
    pool_d, cal = sets["pool"], sets["cal"]
    out = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for seed in [0, 1, 2]:
            perm = np.random.default_rng(100 + seed).permutation(len(pool_d["x"]))
            tr0 = common.subset(pool_d, perm[:128])
            for fresh in [True, False]:
                r = cos(seed, tr0, cal, pool, fresh)
                out.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
                json.dump(out, open("../results/opt_fresh.json", "w"), indent=1)
