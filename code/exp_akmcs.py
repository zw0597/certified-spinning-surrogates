"""Experiment G: reliability analysis of a nominal design under process/material scatter.
Compares AK-MCS (Echard et al. 2011; system version with one Kriging model per failure mode),
AK-MCS started from the global training data, and certify-or-simulate MCS with the LCC certificate.
All methods classify the same Monte Carlo population; the RM classification of that population is the reference."""
import numpy as np, json, sys, time, os, warnings
from multiprocessing import Pool
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
import rm, common, cert as C, rel_common as RC

N_MC = 4000
MAX_ADD = 200
DESIGNS = {"R1": [0.150, 1100.0, 0.45, 0.40, 0.25], "R2": [0.160, 1179.0, 0.419, 0.406, 0.225],
           "R3": [0.115, 1100.0, 0.50, 0.40, 0.25]}         # R3 (v7): conservative design, Pf ~ 1e-3
N_MC_D = {"R1": 4000, "R2": 4000, "R3": 100000}
ALPHA = 0.1          # joint level for the two failure modes (alpha/2 each)


def gp(nd, seed=0):
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(nd), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
        + WhiteKernel(1e-6, (1e-10, 1e-2))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=seed)


def system_U(m, s, thr):
    """m: (N,2) predicted normalised margins, s: (N,2) uncertainty (sigma or certified bound, same units).
    Returns U (N,) with U >= thr meaning that the safe/fail status of the sample is settled, following
    the series-system rule of AK-SYS: a sample is safe if all modes are safe and failed if any mode fails."""
    r = np.abs(m) / np.maximum(s, 1e-12)
    pred_fail = (m < 0)
    U = np.where(pred_fail.any(1), np.where(pred_fail, r, -np.inf).max(1), r.min(1))
    return U


# ---------------------------------------------------------------- base model shared by AK-MCS-G and CoS-LCC
def fit_scalar_gpr(x, D, F, seed=0):
    """Independent GPs for D_k and F_k (k=1..3) on standardised targets -- the scalar part of POD-GPR."""
    T = np.c_[D, F]
    mu, sd = T.mean(0), T.std(0) + 1e-12
    Z = (T - mu) / sd
    models = []
    for j in range(6):
        kern = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(x.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
            + WhiteKernel(1e-4, (1e-8, 1e-1))
        g = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=0, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.fit(x, Z[:, j])
        models.append(g)

    def predict(xq, return_std=False):
        M, S = [], []
        for g in models:
            a, b = g.predict(xq, return_std=True); M.append(a); S.append(b)
        M = np.array(M).T * sd + mu; S = np.array(S).T * sd
        Dp = np.maximum.accumulate(np.maximum(M[:, :3], 0.0), axis=1)          # isotonic step (monotone, >= 0)
        Fp = M[:, 3:]
        j = np.argmax(Fp, 1)
        out = (Dp[:, 2], Fp.max(1))
        if return_std:
            return out, (S[:, 2], S[np.arange(len(j)), 3 + j])
        return out
    return predict


def margins_from(D3, Fm):
    return RC.margins(D3, Fm)


def run_global(design, seed, kind, pop_th, ref_fail, pool):
    """kind in {'AK-MCS-G', 'CoS-LCC'}."""
    sets = common.load(); poolD, cal = sets["pool"], sets["cal"]
    perm = np.random.default_rng(100 + seed).permutation(len(poolD["x"]))
    tr = common.subset(poolD, perm[:128])
    X, Dtr, Ftr = tr["x"].copy(), tr["D"].copy(), tr["F"].copy()
    xp = common.to_x(pop_th)
    truth_cal = np.c_[cal["D"][:, 2], cal["F"].max(1)]
    added, traj = 0, []
    t0 = time.time()
    while True:
        P = fit_scalar_gpr(X, Dtr, Ftr, seed)
        (d3, fm), (sd_d, sd_f) = P(xp, return_std=True)
        m = margins_from(d3, fm)
        if kind == "AK-MCS-G":
            s = np.c_[sd_d / RC.D_LIM, sd_f / RC.F_LIM]
            thr = 2.0
        else:
            ptr = P(X); pcal = P(cal["x"])
            s = np.zeros_like(m)
            for k, lim in enumerate([RC.D_LIM, RC.F_LIM]):
                ytr = np.c_[Dtr[:, 2], Ftr.max(1)][:, k]
                rtr = np.abs(ptr[k] - ytr); ecal = np.abs(pcal[k] - truth_cal[:, k])
                w = C.sensitivity_weights(lambda x, k=k: P(x)[k], X)
                L = C.LCC(X, rtr, w, C.nn_scale(X, w)); L.calibrate(cal["x"], ecal, ALPHA / 2)
                s[:, k] = L.bound(xp) / lim
            thr = 1.0
        U = system_U(m, s, thr)
        pf = float(np.mean(m.min(1) < 0))
        mis = int(np.sum((m.min(1) < 0) != ref_fail))
        traj.append([added, pf, int(np.sum(U < thr)), mis])
        if U.min() >= thr or added >= MAX_ADD:
            break
        i = int(np.argmin(U))
        y = rm_eval_one(pop_th[i], pool)
        X = np.vstack([X, xp[i:i + 1]])
        Dtr = np.vstack([Dtr, y[0][None]]); Ftr = np.vstack([Ftr, y[1][None]])
        added += 1
    return dict(design=design, method=kind, seed=seed, calls=added, pf=pf, mis=mis, stopped=bool(U.min() >= thr),
                n_uncertain=int(np.sum(U < thr)), time=time.time() - t0, traj=traj)


def rm_full(th):
    r = rm.simulate(th)
    return r["D"], r["F"]


def rm_eval_one(th, pool):
    return rm_full(th)


def run_local(design, seed, pop_th, ref_fail, pool, theta0):
    """Standard AK-MCS (system version): Kriging per failure mode in the space of the six random variables,
    12-point LHS initial design within +-3 standard deviations, U-function, stop when min U >= 2."""
    mu_rv, sd_rv = theta0[RC.RV_IDX], RC.RV_SD
    U_pop = (pop_th[:, RC.RV_IDX] - mu_rv) / sd_rv
    lhs = qmc.LatinHypercube(d=6, seed=seed).random(12) * 6 - 3
    Th0 = np.tile(theta0, (12, 1)); Th0[:, RC.RV_IDX] = mu_rv + lhs * sd_rv
    Th0 = np.clip(Th0, rm.LO, rm.HI)
    Y0 = np.array(pool.map(RC.rm_eval, list(Th0)))
    Xs = (Th0[:, RC.RV_IDX] - mu_rv) / sd_rv
    G = RC.margins(Y0[:, 0], Y0[:, 1])
    calls, traj = 12, []
    t0 = time.time()
    while True:
        m = np.zeros((len(U_pop), 2)); s = np.zeros_like(m)
        for k in range(2):
            g = gp(6, seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g.fit(Xs, G[:, k])
            m[:, k], s[:, k] = g.predict(U_pop, return_std=True)
        U = system_U(m, s, 2.0)
        pf = float(np.mean(m.min(1) < 0))
        mis = int(np.sum((m.min(1) < 0) != ref_fail))
        traj.append([calls, pf, int(np.sum(U < 2.0)), mis])
        if U.min() >= 2.0 or calls >= 12 + MAX_ADD:
            break
        i = int(np.argmin(U))
        y = RC.rm_eval(pop_th[i])
        Xs = np.vstack([Xs, U_pop[i:i + 1]]); G = np.vstack([G, RC.margins(np.array([y[0]]), np.array([y[1]]))])
        calls += 1
    return dict(design=design, method="AK-MCS", seed=seed, calls=calls, pf=pf, mis=mis, stopped=bool(U.min() >= 2.0),
                n_uncertain=int(np.sum(U < 2.0)), time=time.time() - t0, traj=traj)


if __name__ == "__main__":
    dname = sys.argv[1]
    SEEDS = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    SUFFIX = sys.argv[3] if len(sys.argv) > 3 else ""
    z = np.array(DESIGNS[dname], float)
    theta0 = RC.nominal(z)
    pop = RC.sample(theta0, N_MC_D[dname], 2026)
    ref_path = f"../results/rel_ref_{dname}.npz"
    with Pool(int(os.environ.get("NPROC", "2"))) as pool:
        if os.path.exists(ref_path):
            Y = np.load(ref_path)["Y"]
        else:
            t0 = time.time()
            Y = np.array(pool.map(RC.rm_eval, list(pop), chunksize=50))
            np.savez(ref_path, Y=Y, pop=pop, t=time.time() - t0)
            print("reference done", time.time() - t0, flush=True)
        g = RC.margins(Y[:, 0], Y[:, 1])
        ref_fail = g.min(1) < 0
        out = dict(design=dname, z=z.tolist(), pf_ref=float(ref_fail.mean()), pf_ref_D=float(np.mean(g[:, 0] < 0)),
                   pf_ref_F=float(np.mean(g[:, 1] < 0)), runs=[])
        print(dname, "Pf_ref", out["pf_ref"], flush=True)
        for seed in SEEDS:
            for kind in ["AK-MCS", "AK-MCS-G", "CoS-LCC"]:
                if kind == "AK-MCS":
                    r = run_local(dname, seed, pop, ref_fail, pool, theta0)
                else:
                    r = run_global(dname, seed, kind, pop, ref_fail, pool)
                out["runs"].append(r)
                print(dname, kind, seed, "calls", r["calls"], "pf", round(r["pf"], 4), "mis", r["mis"], "stopped", r["stopped"],
                      "time", round(r["time"], 1), flush=True)
                json.dump(out, open(f"../results/akmcs_{dname}{SUFFIX}.json", "w"))
