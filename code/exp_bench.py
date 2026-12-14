"""Experiment H: standard structural-reliability benchmarks.

Compares variance-based active learning (AK-MCS; Echard et al. 2011) with certificate-based active learning
(LCC-MCS) for a Kriging and for a neural-ensemble surrogate on
  * the four-branch series system (2 standard normal variables), and
  * the non-linear single-degree-of-freedom oscillator (6 normal variables),
All methods classify the same Monte Carlo population and start from the same 12 population samples.
  AK-MCS     : Kriging mean, u = Kriging standard deviation, stop when min U >= 2   (U = |m|/u)
  Ens-MCS    : mean of 5 MLPs, u = ensemble standard deviation, stop when min U >= 2
  LCC-MCS(K) : Kriging mean, u = Lipschitz-conformal bound B(x), stop when min U >= 1
  LCC-MCS(E) : ensemble mean, u = Lipschitz-conformal bound B(x), stop when min U >= 1
The certificate is calibrated on N_c population samples that are simulated once and never used for
training; these simulations are counted as calls.
"""
import numpy as np, json, sys, time, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
import cert as C

MAX_ADD = 250
N_INIT = 12
N_CAL = 40
ALPHA = 0.10


# ----------------------------------------------------------------------------- limit-state functions
def four_branch(x, k=6.0):
    x1, x2 = x[:, 0], x[:, 1]
    g1 = 3 + 0.1 * (x1 - x2) ** 2 - (x1 + x2) / np.sqrt(2)
    g2 = 3 + 0.1 * (x1 - x2) ** 2 + (x1 + x2) / np.sqrt(2)
    g3 = (x1 - x2) + k / np.sqrt(2)
    g4 = (x2 - x1) + k / np.sqrt(2)
    return np.min(np.c_[g1, g2, g3, g4], axis=1)


OSC_MU = np.array([1.0, 1.0, 0.1, 0.5, 1.0, 1.0])       # m, c1, c2, r, F1, t1
OSC_SD = np.array([0.05, 0.1, 0.01, 0.05, 0.2, 0.2])


def oscillator(u):
    """u: standard normal; physical x = mu + sd * u."""
    x = OSC_MU + OSC_SD * u
    m, c1, c2, r, F1, t1 = x.T
    w0 = np.sqrt((c1 + c2) / m)
    return 3 * r - np.abs(2 * F1 / (m * w0 ** 2) * np.sin(w0 * t1 / 2))


def roughen(g, d, amp, seed=7):
    """Add a deterministic high-frequency perturbation of amplitude amp (sum of three random cosines)."""
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((3, d)) * 40.0
    ph = rng.uniform(0, 2 * np.pi, 3)

    def gr(u):
        return g(u) + amp * np.mean(np.cos(u @ V.T + ph), axis=1) * np.sqrt(2.0)
    return gr


def problems():
    P = {}
    P["four-branch"] = dict(g=four_branch, d=2, n_mc=100000)
    P["oscillator"] = dict(g=oscillator, d=6, n_mc=50000)
    # roughness amplitude ~ 2 % of the standard deviation of g over the population
    for name in ["four-branch", "oscillator"]:
        p = P[name]
        u = np.random.default_rng(0).standard_normal((20000, p["d"]))
        amp = 0.02 * np.std(p["g"](u))
        P[name + " (rough)"] = dict(g=roughen(p["g"], p["d"], amp), d=p["d"], n_mc=p["n_mc"], amp=float(amp))
    return P


# ----------------------------------------------------------------------------- models
def kriging(d, seed):
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
        + WhiteKernel(1e-6, (1e-10, 1e-1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1, random_state=seed)


def fit(X, y, seed):
    g = kriging(X.shape[1], seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.fit(X, y)
    return g


class Ens:
    def __init__(self, X, y, seed, n=5):
        self.mu, self.sd = y.mean(), y.std() + 1e-12
        z = (y - self.mu) / self.sd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.ms = [MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", solver="lbfgs", max_iter=3000,
                                    alpha=1e-4, random_state=100 * seed + k).fit(X, z) for k in range(n)]

    def all(self, X):
        return np.array([m.predict(X) for m in self.ms]) * self.sd + self.mu

    def predict(self, X, return_std=False):
        A = self.all(X)
        return (A.mean(0), A.std(0)) if return_std else A.mean(0)


def lcc_bound(g, X, y, Xc, yc, Xq, alpha):
    pred = lambda z: g.predict(z)
    r = np.abs(pred(X) - y)
    w = C.sensitivity_weights(pred, X)
    L = C.LCC(X, r, w, C.nn_scale(X, w))
    L.calibrate(Xc, np.abs(pred(Xc) - yc), alpha)
    out = np.empty(len(Xq))
    for a in range(0, len(Xq), 20000):
        out[a:a + 20000] = L.bound(Xq[a:a + 20000])
    return out


# ----------------------------------------------------------------------------- one run
METHODS = {"AK-MCS": ("krig", "native"), "LCC-MCS(K)": ("krig", "lcc"),
           "Ens-MCS": ("ens", "native"), "LCC-MCS(E)": ("ens", "lcc")}


def run(prob, method, seed, U_pop, g_pop):
    base, unc = METHODS[method]
    n = len(U_pop)
    rng = np.random.default_rng(1000 + seed)
    ref_fail = g_pop < 0
    idx0 = rng.choice(n, N_INIT, replace=False)
    X, y = U_pop[idx0].copy(), g_pop[idx0].copy()
    known = np.zeros(n, bool); known[idx0] = True
    calls = N_INIT
    if unc == "lcc":
        cal_idx = rng.choice(np.where(~known)[0], N_CAL, replace=False)
        calls += N_CAL
        known[cal_idx] = True                    # status of calibration samples is known from their simulations
    traj = []
    t0 = time.time()
    n_added = 0
    while True:
        g = fit(X, y, seed) if base == "krig" else Ens(X, y, seed)
        if unc == "native":
            m, s = g.predict(U_pop, return_std=True)
            U = np.abs(m) / np.maximum(s, 1e-15); thr = 2.0
        else:
            m = g.predict(U_pop)
            B = lcc_bound(g, X, y, U_pop[cal_idx], g_pop[cal_idx], U_pop, ALPHA)
            U = np.abs(m) / np.maximum(B, 1e-15); thr = 1.0
        U[known] = np.inf
        fail_hat = m < 0
        fail_hat[known] = g_pop[known] < 0
        mis = int(np.sum(fail_hat != ref_fail))
        traj.append([calls, float(fail_hat.mean()), mis])
        stopped = bool(U.min() >= thr)
        if stopped or n_added >= MAX_ADD:
            break
        i = int(np.argmin(U))
        X = np.vstack([X, U_pop[i:i + 1]]); y = np.r_[y, g_pop[i]]
        known[i] = True
        calls += 1; n_added += 1
    return dict(method=method, seed=seed, calls=calls, pf=float(fail_hat.mean()), mis=mis, stopped=stopped,
                time=time.time() - t0, traj=traj)


if __name__ == "__main__":
    P = problems()
    names = [a for a in sys.argv[1:] if a in P] or ["four-branch", "oscillator"]
    meths = [a for a in sys.argv[1:] if a in METHODS] or list(METHODS)
    seeds = [0, 1, 2, 3, 4]
    for name in names:
        prob = P[name]
        U_pop = np.random.default_rng(2026).standard_normal((prob["n_mc"], prob["d"]))
        g_pop = prob["g"](U_pop)
        pf_ref = float(np.mean(g_pop < 0))
        fn = "../results/bench_" + name.replace(" ", "_") + ".json"
        try:
            out = json.load(open(fn))
        except Exception:
            out = dict(problem=name, n_mc=prob["n_mc"], pf_ref=pf_ref, runs=[])
        print(name, "Pf_ref", pf_ref, flush=True)
        for meth in meths:
            out["runs"] = [r for r in out["runs"] if r["method"] != meth]
            for s in seeds:
                r = run(prob, meth, s, U_pop, g_pop)
                out["runs"].append(r)
                print(f"  {meth:11s} seed {s} calls {r['calls']:4d} pf {r['pf']:.5f} mis {r['mis']:4d} stopped {r['stopped']} "
                      f"t {r['time']:.0f}s", flush=True)
                json.dump(out, open(fn, "w"))
