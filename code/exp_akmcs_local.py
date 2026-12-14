"""Experiment G (continued): certify-or-simulate MCS with a *local* Kriging model and a locally calibrated
certificate. The calibration points are drawn at random from the Monte Carlo population itself, so they are
exchangeable with the population and Theorem 1 applies to the reliability problem directly."""
import numpy as np, json, sys, time, warnings
from scipy.stats import qmc
import rm, cert as C, rel_common as RC
from exp_akmcs import gp, system_U, N_MC, N_MC_D, DESIGNS, MAX_ADD

N_CAL = 40
ALPHA = 0.1


def run_local_cos(design, seed, pop_th, Ypop, ref_fail, theta0):
    mu_rv, sd_rv = theta0[RC.RV_IDX], RC.RV_SD
    U_pop = (pop_th[:, RC.RV_IDX] - mu_rv) / sd_rv
    rng = np.random.default_rng(500 + seed)
    cal_idx = rng.choice(len(pop_th), N_CAL, replace=False)
    is_cal = np.zeros(len(pop_th), bool); is_cal[cal_idx] = True
    G_cal = RC.margins(Ypop[cal_idx, 0], Ypop[cal_idx, 1])           # RM runs of the calibration points
    lhs = qmc.LatinHypercube(d=6, seed=seed).random(12) * 6 - 3     # same initial design as AK-MCS
    Th0 = np.tile(theta0, (12, 1)); Th0[:, RC.RV_IDX] = mu_rv + lhs * sd_rv
    Th0 = np.clip(Th0, rm.LO, rm.HI)
    Y0 = np.array([RC.rm_eval(t) for t in Th0])
    Xs = (Th0[:, RC.RV_IDX] - mu_rv) / sd_rv
    G = RC.margins(Y0[:, 0], Y0[:, 1])
    calls, traj = 12 + N_CAL, []
    t0 = time.time()
    while True:
        m = np.zeros((len(U_pop), 2)); b = np.zeros_like(m)
        for k in range(2):
            g = gp(6, seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g.fit(Xs, G[:, k])
            pred = lambda x, g=g: g.predict(x)
            m[:, k] = pred(U_pop)
            rtr = np.abs(pred(Xs) - G[:, k])
            ecal = np.abs(pred(U_pop[cal_idx]) - G_cal[:, k])
            w = C.sensitivity_weights(pred, Xs)
            L = C.LCC(Xs, rtr, w, C.nn_scale(Xs, w)); L.calibrate(U_pop[cal_idx], ecal, ALPHA / 2)
            b[:, k] = L.bound(U_pop)
        U = system_U(m, b, 1.0)
        U[is_cal] = np.inf                                           # status of calibration points is known
        pred_fail = m.min(1) < 0
        pred_fail[is_cal] = G_cal.min(1) < 0
        pf = float(np.mean(pred_fail))
        mis = int(np.sum(pred_fail != ref_fail))
        traj.append([calls, pf, int(np.sum(U < 1.0)), mis])
        if U.min() >= 1.0 or calls >= 12 + N_CAL + MAX_ADD:
            break
        i = int(np.argmin(U))
        y = RC.rm_eval(pop_th[i])
        Xs = np.vstack([Xs, U_pop[i:i + 1]]); G = np.vstack([G, RC.margins(np.array([y[0]]), np.array([y[1]]))])
        calls += 1
    return dict(design=design, method="CoS-LCC-L", seed=seed, calls=calls, pf=pf, mis=mis, stopped=bool(U.min() >= 1.0),
                n_uncertain=int(np.sum(U < 1.0)), time=time.time() - t0, traj=traj)


if __name__ == "__main__":
    for dname in sys.argv[1:]:
        z = np.array(DESIGNS[dname], float); theta0 = RC.nominal(z)
        ref = np.load(f"../results/rel_ref_{dname}.npz"); Y = ref["Y"]; pop = ref["pop"]
        assert np.allclose(pop, RC.sample(theta0, N_MC_D[dname], 2026))
        g = RC.margins(Y[:, 0], Y[:, 1]); ref_fail = g.min(1) < 0
        out = dict(design=dname, runs=[])
        for seed in [0, 1, 2]:
            r = run_local_cos(dname, seed, pop, Y, ref_fail, theta0)
            out["runs"].append(r)
            print(dname, "CoS-LCC-L", seed, "calls", r["calls"], "pf", round(r["pf"], 4), "mis", r["mis"], "stopped", r["stopped"],
                  "time", round(r["time"], 1), flush=True)
            json.dump(out, open(f"../results/akmcs_local_{dname}.json", "w"))
