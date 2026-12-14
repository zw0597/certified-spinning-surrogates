"""Experiment G2 (v9): CoS-MCS with the reusable global model and a final certification on FRESH population samples.

Identical to CoS-MCS of exp_akmcs.py until its stopping rule is met. Then NF population samples that have not been
simulated are simulated once, the certificate is recalibrated on these samples only, and the stopping rule is
re-evaluated. If it fails, learning resumes with the fresh samples as calibration set, and the next stop is checked
on another fresh set. All fresh simulations are counted as task-specific. Because the fresh samples are drawn from the
population after the training set is final, they are exchangeable with the remaining population samples
conditionally on the training set, and Theorem 1 applies exactly to the final classification.
Usage: python exp_akmcs_fresh.py R1|R2|R3 SEED"""
import numpy as np, json, sys, time
import rm, common, cert as C, rel_common as RC
from exp_akmcs import fit_scalar_gpr, margins_from, system_U, DESIGNS, N_MC_D, MAX_ADD, ALPHA, rm_full

NF = 100


def certificate(P, X, Dtr, Ftr, xcal, ycal, xp):
    ptr = P(X); pcal = P(xcal)
    s = np.zeros((len(xp), 2))
    for k, lim in enumerate([RC.D_LIM, RC.F_LIM]):
        ytr = np.c_[Dtr[:, 2], Ftr.max(1)][:, k]
        rtr = np.abs(ptr[k] - ytr); ecal = np.abs(pcal[k] - ycal[:, k])
        w = C.sensitivity_weights(lambda x, k=k: P(x)[k], X)
        L = C.LCC(X, rtr, w, C.nn_scale(X, w)); L.calibrate(xcal, ecal, ALPHA / 2)
        s[:, k] = L.bound(xp) / lim
    return s


def run(dname, seed):
    ref = np.load(f"../results/rel_ref_{dname}.npz"); Ypop, pop_th = ref["Y"], ref["pop"]
    g = RC.margins(Ypop[:, 0], Ypop[:, 1]); ref_fail = g.min(1) < 0
    sets = common.load(); poolD, cal = sets["pool"], sets["cal"]
    perm = np.random.default_rng(100 + seed).permutation(len(poolD["x"]))
    tr = common.subset(poolD, perm[:128])
    X, Dtr, Ftr = tr["x"].copy(), tr["D"].copy(), tr["F"].copy()
    xp = common.to_x(pop_th)
    xcal, ycal = cal["x"], np.c_[cal["D"][:, 2], cal["F"].max(1)]
    rng = np.random.default_rng(900 + seed)
    used = np.zeros(len(xp), bool)
    added, fresh_calls, checks, t0 = 0, 0, 0, time.time()
    while True:
        P = fit_scalar_gpr(X, Dtr, Ftr, seed)
        d3, fm = P(xp)
        m = margins_from(d3, fm)
        s = certificate(P, X, Dtr, Ftr, xcal, ycal, xp)
        U = system_U(m, s, 1.0); U[used] = np.inf
        if U.min() >= 1.0 and added < MAX_ADD:
            idx = rng.choice(np.flatnonzero(~used), NF, replace=False)
            used[idx] = True; fresh_calls += NF; checks += 1
            yfr = np.c_[Ypop[idx, 0], Ypop[idx, 1]]          # RM runs of the fresh samples (simulated once)
            xcal, ycal = xp[idx], yfr
            s = certificate(P, X, Dtr, Ftr, xcal, ycal, xp)
            U = system_U(m, s, 1.0); U[used] = np.inf
            if U.min() >= 1.0:
                stopped = True
                break
        if added >= MAX_ADD:
            stopped = False
            break
        i = int(np.argmin(U))
        Dn, Fn = rm_full(pop_th[i])
        X = np.vstack([X, xp[i:i + 1]]); Dtr = np.vstack([Dtr, Dn[None]]); Ftr = np.vstack([Ftr, Fn[None]])
        used[i] = True; added += 1
    pred_fail = m.min(1) < 0
    pred_fail[used] = ref_fail[used]
    return dict(design=dname, method="CoS-LCC-F", seed=seed, calls=added + fresh_calls, added=added,
                fresh_calls=fresh_calls, checks=checks, pf=float(pred_fail.mean()),
                mis=int(np.sum(pred_fail != ref_fail)), stopped=stopped, time=time.time() - t0)


if __name__ == "__main__":
    dname, seed = sys.argv[1], int(sys.argv[2])
    r = run(dname, seed)
    print(r, flush=True)
    json.dump(r, open(f"../results/akmcs_fresh_{dname}_s{seed}.json", "w"))
