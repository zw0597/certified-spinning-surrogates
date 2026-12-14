"""Experiment D: certify-or-simulate (CoS) multi-objective process design vs. HF-only and
surrogate-only NSGA-II.  Objectives: forming time t_form (analytic) and underfill 1-eta3.
Constraints: D3 <= D_LIM, Fmax <= F_LIM."""
import numpy as np, json, time, sys
from multiprocessing import Pool
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.indicators.hv import HV
import rm, common, surrogate as S, cert as C, baselines as Bl, projection as PR

D_LIM, F_LIM = 0.30, 130.0
FIX = dict(t0=2.9, mu=0.12, K=620.0, m=0.19)
XL = np.array([0.05, 400.0, 0.25, 0.30, 0.20])
XU = np.array([0.25, 1200.0, 0.75, 0.55, 0.40])
EPS = dict(eta3=0.002, D3=0.010, Fmax=8.0)
REF = np.array([2.0, 0.06])
POP, GEN = 40, 40


def full_theta(z):
    z = np.atleast_2d(z)
    th = np.zeros((len(z), 9))
    th[:, [0, 1, 2, 3, 4]] = z
    th[:, 5], th[:, 6], th[:, 7], th[:, 8] = FIX["t0"], FIX["mu"], FIX["K"], FIX["m"]
    return th


def t_form(z):
    z = np.atleast_2d(z)
    dfin = np.interp(z[:, 2], common.RR_GRID, common.DFIN_TABLE)
    return dfin / z[:, 0] * 60.0 / z[:, 1]


def rm_eval(th):
    r = rm.simulate(th)
    return [r["eta"][2], r["D"][2], r["F"].max(), r["t_form"]]


def rm_batch(TH, pool):
    return np.array(pool.map(rm_eval, list(TH)))


class HFProblem(Problem):
    def __init__(self, pool):
        super().__init__(n_var=5, n_obj=2, n_ieq_constr=2, xl=XL, xu=XU)
        self.pool, self.calls = pool, 0

    def _evaluate(self, Z, out, *a, **k):
        R = rm_batch(full_theta(Z), self.pool); self.calls += len(Z)
        out["F"] = np.c_[R[:, 3], 1 - R[:, 0]]
        out["G"] = np.c_[R[:, 1] - D_LIM, R[:, 2] - F_LIM]


class SurProblem(Problem):
    def __init__(self, model, bounds=None):
        super().__init__(n_var=5, n_obj=2, n_ieq_constr=2, xl=XL, xu=XU)
        self.model, self.cert = model, bounds

    def _evaluate(self, Z, out, *a, **k):
        x = common.to_x(full_theta(Z))
        p = self.model["predict"](x)
        eta, D, F = p["eta"][:, 2], p["D"][:, 2], p["F"].max(1)
        if self.cert is not None:
            b = {q: self.cert[q](x) for q in ["eta3", "D3", "Fmax"]}
            eta, D, F = eta - b["eta3"], D + b["D3"], F + b["Fmax"]
        out["F"] = np.c_[t_form(Z), 1 - eta]
        out["G"] = np.c_[D - D_LIM, F - F_LIM]


def fit_model(tr, seed):
    gp = Bl.fit_gpr(tr["x"], tr, seed=seed)
    return {"predict": lambda x: PR.project(gp(x), common.from_x(x))}


def nondominated(Fv, Gv):
    feas = np.all(Gv <= 0, 1)
    idx = np.flatnonzero(feas)
    if idx.size == 0:
        return idx
    nd = NonDominatedSorting().do(Fv[idx], only_non_dominated_front=True)
    return idx[nd]


def true_hv(Z, R):
    """HV (normalised by REF) of the truly feasible, truly non-dominated subset of reported designs."""
    F = np.c_[R[:, 3], 1 - R[:, 0]]
    feas = (R[:, 1] <= D_LIM) & (R[:, 2] <= F_LIM)
    if not feas.any():
        return 0.0, feas
    return float(HV(ref_point=REF)(F[feas]) / np.prod(REF)), feas


def build_bounds(model, tr, cal, kind, alpha=0.1 / 3):
    P = model["predict"]
    def q(p, k):
        return {"eta3": p["eta"][:, 2], "D3": p["D"][:, 2], "Fmax": p["F"].max(1)}[k]
    ptr, pcal = P(tr["x"]), P(cal["x"])
    truth_tr, truth_cal = common.qoi(tr), common.qoi(cal)
    B = {}
    for k in ["eta3", "D3", "Fmax"]:
        rtr = np.abs(q(ptr, k) - truth_tr[k]); ecal = np.abs(q(pcal, k) - truth_cal[k])
        if kind == "LCC-WQ":
            w = C.sensitivity_weights(lambda x: q(P(x), k), tr["x"])
            L = C.LCC(tr["x"], rtr, w, C.nn_scale(tr["x"], w)); L.calibrate(cal["x"], ecal, alpha)
            B[k] = L.bound
        else:
            qh = C.split_conformal(ecal, alpha)
            B[k] = (lambda qh: (lambda x: np.full(len(x), qh)))(qh)
    return B


def run_nsga(problem, seed, gen=GEN):
    alg = NSGA2(pop_size=POP)
    return minimize(problem, alg, ("n_gen", gen), seed=seed, verbose=False, save_history=False)


def certified(B, x):
    b = {k: B[k](x) for k in B}
    return (b["eta3"] <= EPS["eta3"]) & (b["D3"] <= EPS["D3"]) & (b["Fmax"] <= EPS["Fmax"]), b


if __name__ == "__main__":
    seeds = [0, 1, 2]
    n0 = 128
    sets = common.load()
    pool_d, cal = sets["pool"], sets["cal"]
    out = []
    with Pool(2) as pool:
        for seed in seeds:
            perm = np.random.default_rng(100 + seed).permutation(len(pool_d["x"]))
            tr0 = common.subset(pool_d, perm[:n0])
            # ---------------- HF-only
            t0 = time.time(); prob = HFProblem(pool); r = run_nsga(prob, seed)
            Z = r.X if r.X.ndim == 2 else r.X[None]
            R = rm_batch(full_theta(Z), pool)
            hv, feas = true_hv(Z, R)
            out.append(dict(method="HF-NSGA-II", seed=seed, hf_calls=prob.calls, time=time.time() - t0,
                            hv=hv, feas_rate=float(feas.mean()), n_rep=len(Z), Z=Z.tolist(), R=R.tolist()))
            print(out[-1]["method"], seed, prob.calls, round(hv, 4), flush=True)
            # ---------------- surrogate-only
            t0 = time.time(); model = fit_model(tr0, seed)
            r = run_nsga(SurProblem(model), seed)
            Z = r.X if r.X.ndim == 2 else r.X[None]
            R = rm_batch(full_theta(Z), pool)
            hv, feas = true_hv(Z, R)
            ph = model["predict"](common.to_x(full_theta(Z)))
            out.append(dict(method="SUR-NSGA-II", seed=seed, hf_calls=n0, time=time.time() - t0, hv=hv,
                            feas_rate=float(feas.mean()), n_rep=len(Z),
                            eta_err=float(np.max(np.abs(ph["eta"][:, 2] - R[:, 0]))), Z=Z.tolist(), R=R.tolist()))
            print(out[-1]["method"], seed, round(hv, 4), out[-1]["feas_rate"], flush=True)
            # ---------------- certify-or-simulate (LCC-WQ and SC variants)
            for kind in ["LCC-WQ", "SC"]:
                t0 = time.time(); tr = {k: v.copy() for k, v in tr0.items()}
                calls = n0
                model = fit_model(tr, seed)
                for rnd in range(4):
                    B = build_bounds(model, tr, cal, kind)
                    r = run_nsga(SurProblem(model, B), seed + 17 * rnd, gen=GEN // 4 if rnd < 3 else GEN)
                    Z = r.X if r.X.ndim == 2 else r.X[None]
                    if rnd == 3:
                        break
                    ok, _ = certified(B, common.to_x(full_theta(Z)))
                    newZ = Z[~ok][:10]
                    if len(newZ) == 0:
                        continue
                    TH = full_theta(newZ)
                    Ynew = np.array(pool.map(__import__("gen_data").run, list(TH)))
                    calls += len(newZ)
                    add = dict(theta=TH, x=common.to_x(TH), t=Ynew[:, common.IDX["t"]], eta=Ynew[:, common.IDX["eta"]],
                               D=Ynew[:, common.IDX["D"]], E=Ynew[:, common.IDX["E"]], F=Ynew[:, common.IDX["F"]],
                               t_form=Ynew[:, common.IDX["t_form"]], H_star=Ynew[:, common.IDX["H_star"]],
                               tf=Ynew[:, common.IDX["tf"]], rib=Ynew[:, common.IDX["rib"]],
                               Tmax=Ynew[:, common.IDX["Tmax"]], vol_err=Ynew[:, common.IDX["vol_err"]])
                    tr = {k: np.concatenate([tr[k], add[k]]) for k in tr}
                    model = fit_model(tr, seed)
                # final: certify or simulate reported designs
                B = build_bounds(model, tr, cal, kind)
                xz = common.to_x(full_theta(Z))
                ok, b = certified(B, xz)
                calls += int((~ok).sum())
                R = rm_batch(full_theta(Z), pool)          # ground truth for assessment only
                feas_true = (R[:, 1] <= D_LIM) & (R[:, 2] <= F_LIM)
                keep = ok | feas_true                       # simulated-and-infeasible designs are discarded
                Z, R, ok = Z[keep], R[keep], ok[keep]
                xz = xz[keep]
                hv, feas = true_hv(Z, R)
                ph = model["predict"](xz)
                out.append(dict(method=f"CoS-{kind}", seed=seed, hf_calls=calls, time=time.time() - t0, hv=hv,
                                feas_rate=float(feas.mean()), n_rep=len(Z), cert_rate=float(ok.mean()),
                                eta_err=float(np.max(np.abs(ph["eta"][:, 2] - R[:, 0]))), Z=Z.tolist(), R=R.tolist(),
                                ok=ok.tolist()))
                print(out[-1]["method"], seed, calls, round(hv, 4), out[-1]["feas_rate"], out[-1]["cert_rate"], flush=True)
            json.dump(out, open("../results/opt.json", "w"))
