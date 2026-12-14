"""Experiment J4 (v9): certify-or-simulate process design with the independent FE model as high-fidelity simulator.

Design problem as in exp_opt.py (minimise forming time and underfill 1 - eta3 over z = (f, n, rR, phi1, phi2) for
t0 = 2.9 mm, mu = 0.12, K = 620 MPa, m = 0.19), with limits on the FE scale: D3 <= 0.14 and Fmax <= 60 kN (about the
65th percentiles of the FE data). Surrogate: POD-GPR + projection fitted to the converged FE pool designs (as in
exp_fe.py); certificate: LCC calibrated on the converged FE calibration designs at level alpha/3 per quantity.
Methods (three NSGA-II seeds): surrogate-only NSGA-II; CoS with LCC; CoS with split conformal bounds. Every reported
design is simulated with the FE model for assessment (cached; runs that fail are reported separately).
Usage: python exp_fe_opt.py NPROC"""
import numpy as np, json, sys, time, warnings, pickle, os
from multiprocessing import Pool
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV

warnings.filterwarnings("ignore")
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_fe.py")).read()
_src = _src[:_src.index("res = {")]
exec(compile(_src, "exp_fe_helpers", "exec"))            # data loading, POD-GPR fit, projection, tau helpers
import fe, rm, common, cert as C
from exp_opt import full_theta, t_form, XL, XU

D_LIM, F_LIM = 0.14, 60.0
EPS = dict(eta3=0.01, D3=0.01, Fmax=5.0)
REF = np.array([2.0, 0.7])
POP, GEN = 40, 40
CACHE = "../results/fe_opt_cache.pkl"


def fe_run(th):
    try:
        r = fe.simulate(np.asarray(th, float))
        return dict(ok=True, eta3=float(r["eta"][2]), D3=float(r["D"][2]), Fmax=float(r["F"].max()),
                    tau=r["tau_coarse"], t=r["t_coarse"], eta=r["eta"], D=r["D"], E=r["E"], F=r["F"],
                    vres=float(r["vol_resid"]))
    except Exception as e:
        return dict(ok=False, err=str(e))


class FECache:
    def __init__(self, pool):
        self.pool = pool
        self.c = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}

    def __call__(self, TH):
        keys = [tuple(np.round(t, 10)) for t in TH]
        todo = [k for k in dict.fromkeys(keys) if k not in self.c]
        if todo:
            for k, r in zip(todo, self.pool.map(fe_run, [np.array(k) for k in todo], chunksize=1)):
                self.c[k] = r
            pickle.dump(self.c, open(CACHE, "wb"))
        return [self.c[k] for k in keys]


def make_model(Y, seed):
    pr = fit("gpr", Y["x"], Y, seed)
    off = contact_tolerance(Y)

    def predict(x):
        th = common.from_x(x)
        return project(pr(x), th, tau_upper(th) + off)
    return predict


def q3(P):
    return {"eta3": P["eta"][:, 2], "D3": P["D"][:, 2], "Fmax": P["F"].max(1)}


def bounds(pred, Y, cal, kind, alpha=0.1 / 3):
    ptr, pcal = q3(pred(Y["x"])), q3(pred(cal["x"]))
    ttr, tcal = qoi(Y), qoi(cal)
    B = {}
    for k in ["eta3", "D3", "Fmax"]:
        rtr = np.abs(ptr[k] - ttr[k]); ecal = np.abs(pcal[k] - tcal[k])
        if kind == "LCC":
            w = C.sensitivity_weights(lambda x, k=k: q3(pred(x))[k], Y["x"])
            L = C.LCC(Y["x"], rtr, w, C.nn_scale(Y["x"], w)); L.calibrate(cal["x"], ecal, alpha)
            B[k] = L.bound
        else:
            qh = C.split_conformal(ecal, alpha)
            B[k] = (lambda qh: (lambda x: np.full(len(x), qh)))(qh)
    return B


class SurProblem(Problem):
    def __init__(self, pred, B=None):
        super().__init__(n_var=5, n_obj=2, n_ieq_constr=2, xl=XL, xu=XU)
        self.pred, self.B = pred, B

    def _evaluate(self, Z, out, *a, **k):
        x = common.to_x(full_theta(Z))
        q = q3(self.pred(x))
        eta, D, F = q["eta3"], q["D3"], q["Fmax"]
        if self.B is not None:
            eta, D, F = eta - self.B["eta3"](x), D + self.B["D3"](x), F + self.B["Fmax"](x)
        out["F"] = np.c_[t_form(Z), 1 - eta]
        out["G"] = np.c_[D - D_LIM, F - F_LIM]


def nsga(problem, seed, gen):
    """Non-dominated feasible designs; if the (robust) problem has no feasible design, the least-violating
    population members are returned and flagged, so that the loop can simulate them and learn."""
    r = minimize(problem, NSGA2(pop_size=POP), ("n_gen", gen), seed=seed, verbose=False)
    if r.X is not None:
        return (r.X if r.X.ndim == 2 else r.X[None]), True
    cv = r.pop.get("CV").ravel()
    return r.pop.get("X")[np.argsort(cv)], False


def add_to(Y, TH, res):
    ok = [i for i, r in enumerate(res) if r["ok"]]
    if not ok:
        return Y
    th = TH[ok]
    new = dict(theta=th, x=common.to_x(th), tau=np.array([res[i]["tau"] for i in ok]), t=np.array([res[i]["t"] for i in ok]),
               eta=np.array([res[i]["eta"] for i in ok]), D=np.array([res[i]["D"] for i in ok]),
               E=np.array([res[i]["E"] for i in ok]), F=np.array([res[i]["F"] for i in ok]),
               vres=np.array([res[i]["vres"] for i in ok]))
    new["dV"] = new["vres"] * th[:, 5] * rm.L_WALL
    new["tau_up"] = tau_upper(th)
    return {k: (np.concatenate([Y[k], new[k]]) if k in new else Y[k]) for k in Y}


def assess(Z, truth, pred, ok_cert):
    x = common.to_x(full_theta(Z))
    q = q3(pred(x))
    done = np.array([r["ok"] for r in truth])
    T = np.array([[r["eta3"], r["D3"], r["Fmax"]] if r["ok"] else [np.nan] * 3 for r in truth])
    feas = done & (T[:, 1] <= D_LIM) & (T[:, 2] <= F_LIM)
    err = np.abs(np.c_[q["eta3"], q["D3"], q["Fmax"]] - T)
    tol = np.array([EPS["eta3"], EPS["D3"], EPS["Fmax"]])
    fc = ok_cert & done
    false_cert = float(np.mean(np.any(err[fc] > tol, 1))) if fc.any() else 0.0
    Fobj = np.c_[t_form(Z), 1 - T[:, 0]]
    hv = float(HV(ref_point=REF)(Fobj[feas]) / np.prod(REF)) if feas.any() else 0.0
    return dict(n_rep=len(Z), n_fe_ok=int(done.sum()), feas_rate=float(feas[done].mean()) if done.any() else 0.0,
                hv=hv, false_cert=false_cert, cert_infeasible=int(np.sum(ok_cert & done & ~feas)))


if __name__ == "__main__":
    Y0 = {k: v for k, v in S["pool"].items()}
    cal = S["cal"]
    out = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        sim = FECache(pool)
        for seed in [0, 1, 2]:
            # ---------------- surrogate-only
            pred = make_model(Y0, seed)
            Z, _ = nsga(SurProblem(pred), seed, GEN)
            truth = sim(full_theta(Z))
            rec = dict(method="SUR", seed=seed, fe_calls=0, cert_rate=0.0, **assess(Z, truth, pred, np.zeros(len(Z), bool)))
            out.append(rec); print(rec, flush=True)
            # ---------------- certify-or-simulate
            for kind in ["LCC", "SC"]:
                Y = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in Y0.items()}
                calls = 0
                pred = make_model(Y, seed)
                for rnd in range(4):
                    B = bounds(pred, Y, cal, kind)
                    Z, feasible = nsga(SurProblem(pred, B), seed + 17 * rnd, GEN // 4 if rnd < 3 else GEN)
                    if rnd == 3:
                        break
                    x = common.to_x(full_theta(Z))
                    ok = np.all([B[k](x) <= EPS[k] for k in B], 0) & feasible
                    newZ = Z[~ok][:10]
                    if len(newZ):
                        TH = full_theta(newZ); res = sim(TH); calls += len(newZ)
                        Y = add_to(Y, TH, res); pred = make_model(Y, seed)
                if not feasible:                               # no design satisfies the robust constraints
                    rec = dict(method=f"CoS-{kind}", seed=seed, fe_calls=calls, cert_rate=0.0, n_discarded=0, n_rep=0,
                               n_fe_ok=0, feas_rate=float("nan"), hv=0.0, false_cert=0.0, cert_infeasible=0)
                    out.append(rec); print(rec, flush=True)
                    continue
                B = bounds(pred, Y, cal, kind)
                x = common.to_x(full_theta(Z))
                ok = np.all([B[k](x) <= EPS[k] for k in B], 0)
                truth = sim(full_theta(Z))                     # assessment of all reported designs
                calls += int((~ok).sum())                      # verification simulations of uncertified designs
                done = np.array([r["ok"] for r in truth])
                feasT = np.array([r["ok"] and r["D3"] <= D_LIM and r["Fmax"] <= F_LIM for r in truth])
                keep = ok | feasT                              # uncertified designs that fail or are infeasible are discarded
                a = assess(Z[keep], [truth[i] for i in np.flatnonzero(keep)], pred, ok[keep])
                rec = dict(method=f"CoS-{kind}", seed=seed, fe_calls=calls, cert_rate=float(ok[keep].mean()) if keep.any() else 0.0,
                           n_discarded=int((~keep).sum()), **a)
                out.append(rec); print(rec, flush=True)
            json.dump(out, open("../results/fe_opt.json", "w"), indent=1)
