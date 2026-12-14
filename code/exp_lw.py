"""Experiment B2 (v7): localised conformal baselines for PC-GPR with N = 128 (same seeds, calibration and test sets
as exp_cert.py).  Added on reviewer-anticipated request:
  LW-CP   locally weighted split conformal prediction (Lei et al. 2018): the score |e| / rho(x) is normalised by a
          residual model rho fitted to 5-fold cross-fitted absolute residuals of the training set (k-nearest-neighbour
          regression, k = 10, in the normalised inputs; floor 1e-3 of the mean residual).
  LW-CP-W the same with the residual model in the sensitivity-weighted metric of the certificate.
SC and LCC are recomputed in the same run as a consistency check against cert_pcgpr_128.json.
Usage: python exp_lw.py [NPROC]"""
import numpy as np, json, sys
from multiprocessing import Pool
from sklearn.neighbors import KNeighborsRegressor
import common, baselines as B, cert as C, projection as PR

SEEDS = [0, 1, 2, 3, 4]
ALPHA = 0.1
N = 128
QS = ["eta3", "D3", "Fmax", "E3", "tsup"]


def q_of(p):
    return dict(eta3=p["eta"][:, 2], D3=p["D"][:, 2], Fmax=p["F"].max(1), E3=p["E"][:, 2])


def errors(P, s):
    e = {k: np.abs(v - common.qoi(s)[k]) for k, v in q_of(P).items()}
    e["tsup"] = np.abs(P["t"] - s["t"]).max(1)
    return e


def run(seed):
    sets = common.load()
    pool, cal, test, ood = sets["pool"], sets["cal"], sets["test"], sets["ood"]
    perm = np.random.default_rng(100 + seed).permutation(len(pool["x"]))
    tr = common.subset(pool, perm[:N])
    gp = B.fit_gpr(tr["x"], tr, seed=seed)
    pred = lambda x: PR.project(gp(x), common.from_x(x))
    E = {k: errors(pred(s["x"]), s) for k, s in [("tr", tr), ("cal", cal), ("test", test), ("ood", ood)]}
    # 5-fold cross-fitted training residuals
    cv = {q: np.zeros(N) for q in QS}
    folds = np.array_split(np.random.default_rng(7 + seed).permutation(N), 5)
    for f in folds:
        keep = np.setdiff1d(np.arange(N), f)
        sub = common.subset(tr, keep)
        g2 = B.fit_gpr(sub["x"], sub, seed=seed)
        e2 = errors(PR.project(g2(tr["x"][f]), common.from_x(tr["x"][f])), common.subset(tr, f))
        for q in QS:
            cv[q][f] = e2[q]
    out = {}
    for q in QS:
        qfun = (lambda x: pred(x)["t"].max(1)) if q == "tsup" else (lambda x, q=q: q_of(pred(x))[q])
        w = C.sensitivity_weights(qfun, tr["x"])
        rec = {}

        def cov(bt, bo):
            return dict(cov_id=float(np.mean(E["test"][q] <= bt)), cov_ood=float(np.mean(E["ood"][q] <= bo)),
                        w_id=float(np.mean(bt)), w_ood=float(np.mean(bo)))
        qh = C.split_conformal(E["cal"][q], ALPHA)
        rec["SC"] = cov(np.full(len(test["x"]), qh), np.full(len(ood["x"]), qh))
        L = C.LCC(tr["x"], E["tr"][q], w, C.nn_scale(tr["x"], w)); L.calibrate(cal["x"], E["cal"][q], ALPHA)
        rec["LCC"] = cov(L.bound(test["x"]), L.bound(ood["x"]))
        for tag, ww in [("LW-CP", np.ones(9)), ("LW-CP-W", w)]:
            knn = KNeighborsRegressor(10, weights="distance").fit(tr["x"] * ww, cv[q])
            floor = 1e-3 * cv[q].mean() + 1e-15
            rho = {k: np.maximum(knn.predict(s["x"] * ww), floor) for k, s in [("cal", cal), ("test", test), ("ood", ood)]}
            qq = C.normalized_conformal(E["cal"][q], rho["cal"], ALPHA)
            rec[tag] = cov(qq * rho["test"], qq * rho["ood"])
        sd_q = np.std(common.qoi(test)[q]) if q != "tsup" else 1.0
        for m in rec.values():
            m["w_id_n"] = m["w_id"] / sd_q
        out[q] = rec
    return dict(seed=seed, res=out)


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        res = p.map(run, SEEDS)
    json.dump(res, open("../results/cert_lw_128.json", "w"))
    for q in QS:
        print(q, {m: (round(np.mean([r["res"][q][m]["cov_id"] for r in res]), 3),
                      round(np.mean([r["res"][q][m]["cov_ood"] for r in res]), 3),
                      round(np.mean([r["res"][q][m]["w_id_n"] for r in res]), 4)) for m in res[0]["res"][q]}, flush=True)
