"""Experiment H: error certificates on standard reliability benchmarks.

Benchmarks (input u standardised):
  four-branch series system  d=2, u ~ N(0, I)
  non-linear oscillator      d=6, u ~ N(0, I)  (physical x = mu + sd*u)
  borehole function          d=8, u ~ U[-1,1]^8 mapped to the usual ranges
Two surrogates are trained on N = 16 d points drawn from the input distribution:
  Kriging (constant x anisotropic Matern-5/2 + learned nugget) and an ensemble of five MLPs.
Error bounds at alpha = 0.1 are calibrated on N_c = 200 independent points and tested on
  ID   : 2000 points from the input distribution
  tail : 1000 points from the tail of the input distribution (Gaussian inputs: ||u||^2 above its 99 % quantile;
         borehole: enlarged box [-1.25, 1.25]^8 outside [-1, 1]^8), which is where failure regions of
         small-probability events and extrapolated designs lie.
Interval methods: native Gaussian interval (+/- z sigma), SC, NC-kNN, NC-sigma (conformalised sigma), LCC."""
import numpy as np, json, warnings
from scipy.stats import chi2, norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
import cert as C
from exp_bench import four_branch, oscillator

ALPHA = 0.1
SEEDS = list(range(10))
BH_LO = np.array([0.05, 100, 63070, 990, 63.1, 700, 1120, 9855])
BH_HI = np.array([0.15, 50000, 115600, 1110, 116, 820, 1680, 12045])


def borehole(u):
    x = BH_LO + (np.clip(u, -1.6, 1.6) + 1) / 2 * (BH_HI - BH_LO)
    x = np.maximum(x, 1e-6 * np.abs(BH_HI))
    rw, r, Tu, Hu, Tl, Hl, L, Kw = x.T
    lr = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (lr * (1 + 2 * L * Tu / (lr * rw ** 2 * Kw) + Tu / Tl))


def draw(name, kind, n, rng):
    d = DIM[name]
    if name == "borehole":
        if kind == "id":
            return rng.uniform(-1, 1, (n, d))
        out = []
        while len(out) < n:
            u = rng.uniform(-1.25, 1.25, (4 * n, d))
            u = u[np.abs(u).max(1) > 1]
            out.extend(list(u))
        return np.array(out[:n])
    if kind == "id":
        return rng.standard_normal((n, d))
    thr = chi2.ppf(0.99, d)
    out = []
    while len(out) < n:
        u = rng.standard_normal((200 * n, d))
        out.extend(list(u[(u ** 2).sum(1) > thr]))
    return np.array(out[:n])


FUN = {"four-branch": four_branch, "oscillator": oscillator, "borehole": borehole}
DIM = {"four-branch": 2, "oscillator": 6, "borehole": 8}


class Krig:
    def __init__(self, X, y, seed):
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
            + WhiteKernel(1e-6, (1e-10, 1e-1))
        self.g = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.g.fit(X, y)

    def predict(self, X, return_std=False):
        return self.g.predict(X, return_std=return_std)


class Ens:
    def __init__(self, X, y, seed, n=5):
        self.mu, self.sd = y.mean(), y.std() + 1e-12
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.ms = [MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", solver="lbfgs", max_iter=4000,
                                    alpha=1e-4, random_state=100 * seed + k).fit(X, (y - self.mu) / self.sd) for k in range(n)]

    def predict(self, X, return_std=False):
        A = np.array([m.predict(X) for m in self.ms]) * self.sd + self.mu
        return (A.mean(0), A.std(0)) if return_std else A.mean(0)


def evaluate(name, base, seed):
    d = DIM[name]; f = FUN[name]
    rng = np.random.default_rng(10 * seed + 3)
    X = draw(name, "id", 16 * d, rng); Xc = draw(name, "id", 200, rng)
    Xt = draw(name, "id", 2000, rng); Xo = draw(name, "tail", 1000, rng)
    y, yc, yt, yo = f(X), f(Xc), f(Xt), f(Xo)
    sd_y = np.std(yt)
    M = Krig(X, y, seed) if base == "Kriging" else Ens(X, y, seed)
    m_tr = M.predict(X)
    (mc, sc), (mt, st), (mo, so) = [M.predict(Z, return_std=True) for Z in (Xc, Xt, Xo)]
    ec, et, eo = np.abs(mc - yc), np.abs(mt - yt), np.abs(mo - yo)
    r = np.abs(m_tr - y)
    z = norm.ppf(1 - ALPHA / 2)
    out = {}

    def rec(bt, bo):
        return dict(cov_id=float(np.mean(et <= bt)), cov_tail=float(np.mean(eo <= bo)), w_id=float(np.mean(bt) / sd_y),
                    w_tail=float(np.mean(bo) / sd_y))
    out["native"] = rec(z * st, z * so)
    q = C.split_conformal(ec, ALPHA); out["SC"] = rec(np.full_like(et, q), np.full_like(eo, q))
    dn = [C.nn_distance(Z, X) for Z in (Xc, Xt, Xo)]
    q = C.normalized_conformal(ec, dn[0], ALPHA); out["NC-kNN"] = rec(q * dn[1], q * dn[2])
    q = C.normalized_conformal(ec, sc, ALPHA); out["NC-sigma"] = rec(q * st, q * so)
    pred = lambda Z: M.predict(Z)
    w = C.sensitivity_weights(pred, X)
    L = C.LCC(X, r, w, C.nn_scale(X, w)); L.calibrate(Xc, ec, ALPHA)
    out["LCC"] = rec(L.bound(Xt), L.bound(Xo))
    out["rel_rmse_id"] = float(np.sqrt(np.mean((mt - yt) ** 2)) / sd_y)
    return out


if __name__ == "__main__":
    res = []
    for name in ["four-branch", "oscillator", "borehole"]:
        for base in ["Kriging", "MLP ensemble"]:
            for s in SEEDS:
                o = evaluate(name, base, s)
                res.append(dict(problem=name, base=base, seed=s, res=o))
                print(name, base, s, {k: (round(v["cov_id"], 2), round(v["cov_tail"], 2), round(v["w_id"], 3))
                                       for k, v in o.items() if isinstance(v, dict)}, round(o["rel_rmse_id"], 4), flush=True)
                json.dump(res, open("../results/bench_cov.json", "w"))
