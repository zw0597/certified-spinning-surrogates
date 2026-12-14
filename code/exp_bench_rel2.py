"""Experiment L (v9): additional reliability baselines and a fresh-calibration check on the rare-event benchmarks.

Methods (Kriging surrogate, same populations, initial design and learning budget as exp_bench_rel.py):
  AK-MCS-ESC  : U learning function, error-based stopping criterion ESC (Wang & Shafieezadeh 2019): stop when the
                upper bound of the relative error of P_f, computed from the probabilities of wrong sign
                Phi(-|mu|/sigma) with a 95% normal bound on the number of wrongly classified samples, is <= EPS_REL.
  AK-MCS-C2   : conformal AK-MCS of Jaber et al. (2026): J+GP cross-conformal intervals [m, M] from closed-form
                leave-one-out GP predictors at level 1-alpha (alpha = 0.1), learning = largest half-width among samples
                whose interval contains zero, stop when the certified gap (P_f^- - P_f^+) <= EPS_REL * P_f_hat.
  CoS-MCS-F   : CoS-MCS of the paper with a final certification on FRESH calibration data: after the stopping rule
                is met, NF new population samples are simulated, the certificate is recalibrated on them only, and
                learning resumes if min U < 1 (each check uses a new fresh set; all simulations are counted).
Importance-sampling variants (oscillator problems only; Echard et al. 2013):
  AK-IS       : FORM design point by HL-RF with finite-difference gradients (calls counted), importance-sampling
                population of N_IS samples from N(u*, I), U learning, stop at min U >= 2, P_f by the IS estimator.
  CoS-IS      : the same IS population and initial design, certificate calibrated on 40 IS-population samples
                (counted), stop at min U >= 1.
Usage: python exp_bench_rel2.py NPROC
"""
import numpy as np, json, sys, os, time, warnings
from multiprocessing import Pool
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
import cert as C
import exp_bench_rel as BR

N_INIT, N_CAL, NF, ALPHA_CERT, ALPHA_C2, EPS_REL, MAX_ADD = 12, 40, 40, 0.05, 0.10, 0.05, 300
N_IS = 20000
SEEDS = list(range(10))
CHUNK = 100000


class Krig:
    """Kriging with explicit access to K^{-1} for closed-form leave-one-out predictors."""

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
        self.X = X
        self.ym, self.ys = self.g._y_train_mean, self.g._y_train_std
        K = self.kernel(X)
        self.Kinv = np.linalg.inv(K + 1e-10 * np.eye(len(X)))
        self.a = self.Kinv @ ((y - self.ym) / self.ys)
        self.dK = np.diag(self.Kinv)

    def predict(self, Xq, return_std=False):
        out_m, out_s = [], []
        for s in range(0, len(Xq), CHUNK):
            m, sd = self.g.predict(Xq[s:s + CHUNK], return_std=True)
            out_m.append(m); out_s.append(sd)
        m, sd = np.concatenate(out_m), np.concatenate(out_s)
        return (m, sd) if return_std else m

    def jplus(self, Xq, alpha, R):
        """J+GP interval (Jaber et al.) in original units; R are the normalised LOO scores of the training set."""
        n = len(self.X)
        klo = int(np.floor(alpha * (n + 1))); khi = int(np.ceil((1 - alpha) * (n + 1)))
        lo, hi = np.empty(len(Xq)), np.empty(len(Xq))
        for s in range(0, len(Xq), CHUNK):
            xq = Xq[s:s + CHUNK]
            Kx = self.kernel(self.X, xq)                               # n x m (no white noise off the diagonal)
            c = self.Kinv @ Kx
            mu = Kx.T @ self.a
            var = np.maximum(self.kernel.diag(xq) - np.sum(Kx * c, 0), 1e-12)
            gl = mu[None, :] - c * (self.a / self.dK)[:, None]
            sl = np.sqrt(np.maximum(var[None, :] + c ** 2 / self.dK[:, None], 1e-12))
            L = gl - R[:, None] * sl; U = gl + R[:, None] * sl
            lo[s:s + len(xq)] = np.partition(L, max(klo - 1, 0), axis=0)[max(klo - 1, 0)] if klo >= 1 else -np.inf
            hi[s:s + len(xq)] = np.partition(U, min(khi - 1, n - 1), axis=0)[min(khi - 1, n - 1)] if khi <= n else np.inf
        return lo * self.ys + self.ym, hi * self.ys + self.ym

    def loo_scores(self, y):
        yn = (y - self.ym) / self.ys
        g_loo = yn - self.a / self.dK
        s_loo = np.sqrt(1.0 / self.dK)
        return np.abs(yn - g_loo) / np.maximum(1e-8, s_loo)


def esc_error(m, s):
    """ESC upper bound of the relative error of P_f (normal approximation of the Poisson-binomial counts)."""
    pw = norm.cdf(-np.abs(m) / np.maximum(s, 1e-15))
    f = m < 0
    Nf = f.sum()
    if Nf == 0:
        return np.inf
    z = norm.ppf(0.975)
    Sf = pw[f].sum() + z * np.sqrt(np.sum(pw[f] * (1 - pw[f])))
    Ss = pw[~f].sum() + z * np.sqrt(np.sum(pw[~f] * (1 - pw[~f])))
    return max(abs(Nf / max(Nf - Sf, 1e-12) - 1), abs(Nf / (Nf + Ss) - 1))


def init_design(d, seed, g):
    X = qmc.LatinHypercube(d=d, seed=seed).random(N_INIT) * 10 - 5
    return X, g(X.copy())


def run(job):
    name, method, seed = job
    P = BR.PROBLEMS[name]
    g = P["g"]
    U_pop, g_pop = BR.population(name)
    n = len(U_pop)
    ref_fail = g_pop < 0
    pf_ref = float(ref_fail.mean())
    rng = np.random.default_rng(1000 + seed)
    t0 = time.time()
    X, y = init_design(U_pop.shape[1], seed, g)
    calls, n_added, kern = N_INIT, 0, None
    known = np.zeros(n, bool)
    extra = {}
    if method in ("AK-MCS-ESC", "AK-MCS-C2", "CoS-MCS-F"):
        if method == "CoS-MCS-F":
            cal_idx = rng.choice(n, N_CAL, replace=False); known[cal_idx] = True; calls += N_CAL
        n_checks, stopped = 0, False
        while True:
            M = Krig(X, y, seed, kern if n_added % 10 else None); kern = M.kernel
            if method == "AK-MCS-C2":
                R = M.loo_scores(y)
                lo, hi = M.jplus(U_pop, ALPHA_C2, R)
                m = M.predict(U_pop)
                unc = (lo <= 0) & (hi >= 0) & ~known
                pf_hat = float(np.mean(np.where(known, ref_fail, m < 0)))
                gap = float(np.mean(unc))
                stop_now = (gap <= EPS_REL * max(pf_hat, 1.0 / n)) or not unc.any()
                pick = int(np.argmax(np.where(unc, hi - lo, -np.inf))) if unc.any() else None
            elif method == "AK-MCS-ESC":
                m, s = M.predict(U_pop, return_std=True)
                U = np.abs(m) / np.maximum(s, 1e-15); U[known] = np.inf
                err = esc_error(m, s)
                stop_now = err <= EPS_REL
                pick = int(np.argmin(U))
            else:
                m = M.predict(U_pop)
                B = BR.lcc_bound(M, X, y, U_pop[cal_idx], g_pop[cal_idx], U_pop)
                U = np.abs(m) / np.maximum(B, 1e-15); U[known] = np.inf
                stop_now = U.min() >= 1.0
                pick = int(np.argmin(U))
                if stop_now and n_added < MAX_ADD:
                    # final certification on fresh population samples (counted)
                    fresh = rng.choice(np.flatnonzero(~known), NF, replace=False)
                    known[fresh] = True; calls += NF; n_checks += 1
                    Bf = BR.lcc_bound(M, X, y, U_pop[fresh], g_pop[fresh], U_pop)
                    Uf = np.abs(m) / np.maximum(Bf, 1e-15); Uf[known] = np.inf
                    stop_now = Uf.min() >= 1.0
                    if not stop_now:
                        cal_idx = fresh                     # continue with the fresh set as calibration set
                        pick = int(np.argmin(Uf))
            fail_hat = m < 0
            fail_hat[known] = g_pop[known] < 0
            mis = int(np.sum(fail_hat != ref_fail))
            pf = float(fail_hat.mean())
            if stop_now or n_added >= MAX_ADD:
                stopped = bool(stop_now)
                break
            X = np.vstack([X, U_pop[pick:pick + 1]]); y = np.r_[y, g_pop[pick]]
            known[pick] = True; calls += 1; n_added += 1
        if method == "CoS-MCS-F":
            extra["n_checks"] = n_checks
        return dict(problem=name, method=method, seed=seed, calls=calls, pf=pf, pf_ref=pf_ref, mis=mis,
                    stopped=stopped, time=time.time() - t0, **extra)
    # ------------------------------------------------------------------ importance-sampling variants
    d = U_pop.shape[1]
    # FORM by HL-RF with forward finite differences (counted)
    u = np.zeros(d); h = 1e-4
    form_calls = 0
    for it in range(30):
        g0 = g(u[None].copy())[0]
        grad = np.array([(g((u + h * np.eye(d)[j])[None].copy())[0] - g0) / h for j in range(d)])
        form_calls += d + 1
        un = (grad @ u - g0) / (grad @ grad) * grad
        if np.linalg.norm(un - u) < 1e-3:
            u = un; break
        u = un
    beta = float(np.linalg.norm(u))
    rng_is = np.random.default_rng(3000 + seed)
    Z = u + rng_is.standard_normal((N_IS, d))
    w = np.exp(-0.5 * np.sum(Z ** 2, 1) + 0.5 * np.sum((Z - u) ** 2, 1))
    gz = g(Z.copy())
    pf_is_ref = float(np.mean((gz < 0) * w))                # IS estimate with the true model on the same population
    calls = N_INIT + form_calls
    X, y = init_design(d, seed, g)
    X = u + (X / 5.0) * 3.0; y = g(X.copy())                # initial LHS within +-3 around the design point
    known = np.zeros(N_IS, bool)
    if method == "CoS-IS":
        cal_idx = rng.choice(N_IS, N_CAL, replace=False); known[cal_idx] = True; calls += N_CAL
    kern = None
    while True:
        M = Krig(X, y, seed, kern if n_added % 10 else None); kern = M.kernel
        if method == "AK-IS":
            m, s = M.predict(Z, return_std=True); thr = 2.0
        else:
            m = M.predict(Z); s = BR.lcc_bound(M, X, y, Z[cal_idx], gz[cal_idx], Z); thr = 1.0
        U = np.abs(m) / np.maximum(s, 1e-15); U[known] = np.inf
        fail_hat = m < 0; fail_hat[known] = gz[known] < 0
        pf = float(np.mean(fail_hat * w))
        mis = int(np.sum(fail_hat != (gz < 0)))
        stopped = bool(U.min() >= thr)
        if stopped or n_added >= MAX_ADD:
            break
        i = int(np.argmin(U))
        X = np.vstack([X, Z[i:i + 1]]); y = np.r_[y, gz[i]]; known[i] = True; calls += 1; n_added += 1
    return dict(problem=name, method=method, seed=seed, calls=calls, form_calls=form_calls, beta=beta, pf=pf,
                pf_ref=pf_ref, pf_is_ref=pf_is_ref, mis=mis, stopped=stopped, time=time.time() - t0)


JOBS = [(p, m) for p in ["four-branch", "oscillator-1e-4", "oscillator-1e-5"] for m in ["AK-MCS-ESC", "CoS-MCS-F"]] + \
       [(p, "AK-MCS-C2") for p in ["four-branch", "oscillator-1e-4"]] + \
       [(p, m) for p in ["oscillator-1e-4", "oscillator-1e-5"] for m in ["AK-IS", "CoS-IS"]]

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    fn = "../results/bench_rel2.json"
    done = json.load(open(fn)) if os.path.exists(fn) else []
    have = {(r["problem"], r["method"], r["seed"]) for r in done}
    jobs = [(p, m, s) for p, m in JOBS for s in SEEDS if (p, m, s) not in have]
    order = {"AK-MCS-C2": 0, "CoS-MCS-F": 1, "AK-MCS-ESC": 2, "CoS-IS": 3, "AK-IS": 4}
    jobs.sort(key=lambda j: (order[j[1]], -BR.PROBLEMS[j[0]]["n_mc"]))
    with Pool(nproc, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run, jobs):
            done.append(r)
            print(f"{r['problem']:16s} {r['method']:11s} seed {r['seed']} calls {r['calls']:4d} pf {r['pf']:.3e} "
                  f"(ref {r['pf_ref']:.3e}) mis {r['mis']:6d} stopped {r['stopped']} t {r['time']:.0f}s", flush=True)
            json.dump(done, open(fn, "w"))
