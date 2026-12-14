"""Experiment K (v7): failure-probability estimation on standard reliability benchmarks, including rare events.

Variance-based active learning (AK-MCS, Echard et al. 2011) is compared with certificate-based active learning
(CoS-MCS), for a Kriging surrogate and for a neural-ensemble surrogate, on
  * the four-branch series system (2 standard normal inputs, k = 6, Pf ~ 4.5e-3, N_MC = 1e6),
  * the non-linear oscillator with F1 ~ N(0.7, 0.12)  (6 inputs, Pf ~ 1.8e-4, N_MC = 2e6),
  * the non-linear oscillator with F1 ~ N(0.6, 0.10)  (6 inputs, Pf ~ 1e-5,   N_MC = 1e7; Kriging only),
the latter being the rare-event variant of the oscillator used by Echard et al. (2013).
All methods classify the same Monte Carlo population and start from the same initial design of N_INIT points
(Latin hypercube in [-5, 5]^d of the standard normal space, which also covers the tails).
  AK-MCS      : Kriging mean, u = Kriging standard deviation, U = |m|/u, stop when min U >= 2
  CoS-MCS(K)  : Kriging mean, u = Lipschitz-conformal bound B,          stop when min U >= 1
  Ens-MCS     : ensemble mean, u = ensemble standard deviation,         stop when min U >= 2
  CoS-MCS(E)  : ensemble mean, u = Lipschitz-conformal bound B,         stop when min U >= 1
The certificate is calibrated at level ALPHA on N_CAL population samples that are simulated once and never used for
training (exchangeable with the population, so Theorem 1 applies); these simulations are counted as calls.
Usage: python exp_bench_rel.py [NPROC]
"""
import numpy as np, json, sys, os, time, warnings
from multiprocessing import Pool
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
from scipy.stats import qmc
import cert as C
from exp_bench import four_branch, OSC_MU, OSC_SD

N_INIT, N_CAL, ALPHA, MAX_ADD = 12, 40, 0.05, 300
SEEDS = list(range(10))
CHUNK = 200000


def oscillator_F(mF, sF):
    def g(u):
        x = OSC_MU + OSC_SD * u
        x[:, 4] = mF + sF * u[:, 4]
        m, c1, c2, r, F1, t1 = x.T
        w0 = np.sqrt((c1 + c2) / m)
        return 3 * r - np.abs(2 * F1 / (m * w0 ** 2) * np.sin(w0 * t1 / 2))
    return g


PROBLEMS = {
    "four-branch": dict(g=lambda u: four_branch(u, 6.0), d=2, n_mc=1_000_000, bases=["krig", "ens"]),
    "oscillator-1e-4": dict(g=oscillator_F(0.7, 0.12), d=6, n_mc=2_000_000, bases=["krig", "ens"]),
    "oscillator-1e-5": dict(g=oscillator_F(0.6, 0.10), d=6, n_mc=10_000_000, bases=["krig"]),
}
METHODS = {"AK-MCS": ("krig", "native"), "CoS-MCS(K)": ("krig", "lcc"),
           "Ens-MCS": ("ens", "native"), "CoS-MCS(E)": ("ens", "lcc")}


def population(name):
    p = PROBLEMS[name]
    U = np.random.default_rng(2026).standard_normal((p["n_mc"], p["d"]))
    return U, p["g"](U)


class Krig:
    def __init__(self, X, y, seed, kernel=None):
        d = X.shape[1]
        k = kernel if kernel is not None else ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(1e-6, (1e-10, 1e-2))
        self.g = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1 if kernel is None else 0,
                                          random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.g.fit(X, y)
        self.kernel = self.g.kernel_

    def predict(self, X, return_std=False):
        if not return_std:
            return np.concatenate([self.g.predict(X[a:a + CHUNK]) for a in range(0, len(X), CHUNK)])
        out = [self.g.predict(X[a:a + CHUNK], return_std=True) for a in range(0, len(X), CHUNK)]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


class Ens:
    def __init__(self, X, y, seed, n=5):
        self.mu, self.sd = y.mean(), y.std() + 1e-12
        z = (y - self.mu) / self.sd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.ms = [MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", solver="lbfgs", max_iter=3000,
                                    alpha=1e-4, random_state=100 * seed + k).fit(X, z) for k in range(n)]

    def predict(self, X, return_std=False):
        A = np.array([m.predict(X) for m in self.ms]) * self.sd + self.mu
        return (A.mean(0), A.std(0)) if return_std else A.mean(0)


def lcc_bound(M, X, y, Xc, yc, Xq):
    pred = lambda z: M.predict(z)
    r = np.abs(pred(X) - y)
    w = C.sensitivity_weights(pred, X)
    L = C.LCC(X, r, w, C.nn_scale(X, w))
    L.calibrate(Xc, np.abs(pred(Xc) - yc), ALPHA)
    return np.concatenate([L.bound(Xq[a:a + CHUNK]) for a in range(0, len(Xq), CHUNK)])


def run(job):
    name, method, seed = job
    base, unc = METHODS[method]
    U_pop, g_pop = population(name)
    n = len(U_pop)
    ref_fail = g_pop < 0
    rng = np.random.default_rng(1000 + seed)
    X = qmc.LatinHypercube(d=U_pop.shape[1], seed=seed).random(N_INIT) * 10 - 5
    y = PROBLEMS[name]["g"](X.copy())
    known = np.zeros(n, bool)
    calls = N_INIT
    if unc == "lcc":
        cal_idx = rng.choice(n, N_CAL, replace=False)
        known[cal_idx] = True                 # status of the calibration samples is known from their simulations
        calls += N_CAL
    t0, n_added, kern, traj = time.time(), 0, None, []
    while True:
        if base == "krig":
            M = Krig(X, y, seed, kern if n_added % 10 else None)
            kern = M.kernel
        else:
            M = Ens(X, y, seed)
        if unc == "native":
            m, s = M.predict(U_pop, return_std=True)
            thr = 2.0
        else:
            m = M.predict(U_pop)
            s = lcc_bound(M, X, y, U_pop[cal_idx], g_pop[cal_idx], U_pop)
            thr = 1.0
        U = np.abs(m) / np.maximum(s, 1e-15)
        U[known] = np.inf
        fail_hat = m < 0
        fail_hat[known] = g_pop[known] < 0
        mis = int(np.sum(fail_hat != ref_fail))
        pf = float(fail_hat.mean())
        traj.append([calls, pf, mis])
        stopped = bool(U.min() >= thr)
        if stopped or n_added >= MAX_ADD:
            break
        i = int(np.argmin(U))
        X = np.vstack([X, U_pop[i:i + 1]]); y = np.r_[y, g_pop[i]]
        known[i] = True
        calls += 1; n_added += 1
    return dict(problem=name, method=method, seed=seed, calls=calls, pf=pf, pf_ref=float(ref_fail.mean()),
                mis=mis, stopped=stopped, time=time.time() - t0, traj=traj)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    fn = "../results/bench_rel.json"
    done = json.load(open(fn)) if os.path.exists(fn) else []
    have = {(r["problem"], r["method"], r["seed"]) for r in done}
    jobs = [(nm, me, s) for nm, p in PROBLEMS.items() for me, (b, _) in METHODS.items() if b in p["bases"]
            for s in SEEDS if (nm, me, s) not in have]
    jobs.sort(key=lambda j: -PROBLEMS[j[0]]["n_mc"])      # longest first
    with Pool(nproc) as pool:
        for r in pool.imap_unordered(run, jobs):
            done.append(r)
            print(f"{r['problem']:16s} {r['method']:11s} seed {r['seed']} calls {r['calls']:4d} pf {r['pf']:.3e} "
                  f"(ref {r['pf_ref']:.3e}) mis {r['mis']:5d} stopped {r['stopped']} t {r['time']:.0f}s", flush=True)
            json.dump(done, open(fn, "w"))
