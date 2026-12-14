"""Experiment E: first-order and total Sobol indices from the RM and from the surrogate."""
import numpy as np, json, time
from multiprocessing import Pool
import rm, common, baselines as Bl, projection as PR, gen_data


def saltelli_matrices(N, d, rng):
    from scipy.stats import qmc
    base = qmc.Sobol(d=2 * d, scramble=True, seed=rng).random(N)
    A, Bm = base[:, :d], base[:, d:]
    ABs = []
    for i in range(d):
        AB = A.copy(); AB[:, i] = Bm[:, i]; ABs.append(AB)
    return A, Bm, ABs


def indices(fA, fB, fAB):
    """Saltelli (2010) first-order and Jansen total-effect estimators."""
    V = np.var(np.concatenate([fA, fB]))
    S1 = np.array([np.mean(fB * (fab - fA)) / V for fab in fAB])
    ST = np.array([0.5 * np.mean((fA - fab) ** 2) / V for fab in fAB])
    return S1, ST


def qois_from_Y(Y, theta):
    i = common.IDX
    return dict(eta3=Y[:, i["eta"]][:, 2], D3=Y[:, i["D"]][:, 2], Fmax=Y[:, i["F"]].max(1),
                E3=Y[:, i["E"]][:, 2], t_form=Y[:, i["t_form"]])


if __name__ == "__main__":
    d = 9
    out = {}
    # surrogate (trained on n=256)
    sets = common.load(); pool = sets["pool"]
    perm = np.random.default_rng(100).permutation(len(pool["x"]))
    tr = common.subset(pool, perm[:256])
    t0 = time.time()
    gp = Bl.fit_gpr(tr["x"], tr, seed=0)
    def sur(U):
        th = rm.LO + U * (rm.HI - rm.LO); p = PR.project(gp(common.to_x(th)), th)
        tf = np.interp(th[:, 2], common.RR_GRID, common.DFIN_TABLE) / th[:, 0] * 60 / th[:, 1]
        return dict(eta3=p["eta"][:, 2], D3=p["D"][:, 2], Fmax=p["F"].max(1), E3=p["E"][:, 2], t_form=tf)
    A, Bm, ABs = saltelli_matrices(8192, d, np.random.default_rng(7))
    fA, fB, fAB = sur(A), sur(Bm), [sur(x) for x in ABs]
    out["sur_time"] = time.time() - t0
    out["surrogate"] = {q: dict(zip(["S1", "ST"], [v.tolist() for v in indices(fA[q], fB[q], [f[q] for f in fAB])])) for q in fA}
    print("surrogate done", flush=True)
    # RM
    N = 512
    A, Bm, ABs = saltelli_matrices(N, d, np.random.default_rng(11))
    allU = np.concatenate([A, Bm] + ABs)
    TH = rm.LO + allU * (rm.HI - rm.LO)
    t0 = time.time()
    with Pool(2) as p:
        Y = np.array(p.map(gen_data.run, list(TH), chunksize=16))
    q = qois_from_Y(Y, TH)
    out["rm_time"] = time.time() - t0
    out["rm"] = {}
    for k, v in q.items():
        fA, fB = v[:N], v[N:2 * N]
        fAB = [v[(2 + i) * N:(3 + i) * N] for i in range(d)]
        S1, ST = indices(fA, fB, fAB)
        # bootstrap CI
        rng = np.random.default_rng(3); bs1, bst = [], []
        for _ in range(200):
            j = rng.integers(0, N, N)
            a, b = indices(fA[j], fB[j], [x[j] for x in fAB]); bs1.append(a); bst.append(b)
        out["rm"][k] = dict(S1=S1.tolist(), ST=ST.tolist(), S1_ci=np.std(bs1, 0).tolist(), ST_ci=np.std(bst, 0).tolist())
    json.dump(out, open("../results/sobol.json", "w"))
    print("done", out["rm_time"])
