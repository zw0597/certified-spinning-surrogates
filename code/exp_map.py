"""Experiment F: trust-region map on a 2-D design slice (f, rR) and RM illustration data."""
import numpy as np, json
from multiprocessing import Pool
import rm, common, baselines as Bl, projection as PR, cert as C, gen_data

BASE = np.array([0.12, 800, 0.5, 0.42, 0.30, 2.9, 0.12, 620, 0.19])
NG = 25

if __name__ == "__main__":
    fs = np.linspace(rm.LO[0], rm.HI[0], NG)
    rs = np.linspace(rm.LO[2], rm.HI[2], NG)
    TH = np.array([[f, BASE[1], r, *BASE[3:]] for r in rs for f in fs])
    with Pool(2) as p:
        Y = np.array(p.map(gen_data.run, list(TH), chunksize=8))
    I = common.IDX
    truth = dict(eta3=Y[:, I["eta"]][:, 2], D3=Y[:, I["D"]][:, 2], Fmax=Y[:, I["F"]].max(1))
    sets = common.load(); pool, cal = sets["pool"], sets["cal"]
    perm = np.random.default_rng(100).permutation(len(pool["x"]))
    tr = common.subset(pool, perm[:128])
    gp = Bl.fit_gpr(tr["x"], tr, seed=0)
    pred = lambda x: PR.project(gp(x), common.from_x(x))
    q = lambda p: dict(eta3=p["eta"][:, 2], D3=p["D"][:, 2], Fmax=p["F"].max(1))
    ptr, pcal, pg = q(pred(tr["x"])), q(pred(cal["x"])), q(pred(common.to_x(TH)))
    ttr, tcal = common.qoi(tr), common.qoi(cal)
    out = dict(fs=fs.tolist(), rs=rs.tolist(), truth={k: v.tolist() for k, v in truth.items()},
               pred={k: v.tolist() for k, v in pg.items()}, bound={}, lam={})
    for k in ["eta3", "D3", "Fmax"]:
        w = C.sensitivity_weights(lambda x: q(pred(x))[k], tr["x"])
        L = C.LCC(tr["x"], np.abs(ptr[k] - ttr[k]), w, C.nn_scale(tr["x"], w))
        out["lam"][k] = float(L.calibrate(cal["x"], np.abs(pcal[k] - tcal[k]), 0.1 / 3))
        out["bound"][k] = L.bound(common.to_x(TH)).tolist()
    # projection of training points onto the slice (for plotting): distance in the other dims
    xs = common.to_x(np.c_[np.full(128, 0), tr["theta"][:, 1], np.full(128, 0), tr["theta"][:, 3:]])
    out["train_f"] = tr["theta"][:, 0].tolist(); out["train_rR"] = tr["theta"][:, 2].tolist()
    other = common.to_x(tr["theta"])[:, [1, 3, 4, 5, 6, 7, 8]] - common.to_x(BASE[None])[:, [1, 3, 4, 5, 6, 7, 8]]
    out["train_offslice"] = np.linalg.norm(other, axis=1).tolist()
    # RM illustration: history for the nominal design and three contrasting designs
    r = rm.simulate(BASE, return_history=True)
    hist = r["history"]
    ends = {}
    for (k, dlt, t, T, eps) in hist:
        ends[k] = (dlt, t.tolist(), T.tolist(), eps.tolist())
    Sf, Sc, H, dfin = rm.envelope(BASE[2])
    out["illus"] = dict(s=rm.S.tolist(), Sf=Sf.tolist(), t0=float(BASE[5]), ends={str(k): v for k, v in ends.items()},
                        Dfield=r["Dfield"].tolist(), eps=r["eps"].tolist(), T=r["T"].tolist(), rib=r["rib_fill"].tolist(),
                        eta=r["eta"].tolist(), E=r["E"].tolist(), F=r["F"].tolist(), H=float(H), dfin=float(dfin),
                        teeth=rm.TEETH.tolist(), t_coarse=r["t_coarse"].tolist())
    designs = {"A (f=0.06, rR=0.70)": [0.06, 800, 0.70, 0.42, 0.30, 2.9, 0.12, 620, 0.19],
               "B (f=0.12, rR=0.50)": BASE.tolist(),
               "C (f=0.24, rR=0.30)": [0.24, 800, 0.30, 0.42, 0.30, 2.9, 0.12, 620, 0.19]}
    out["designs"] = {}
    for name, th in designs.items():
        rr = rm.simulate(np.array(th))
        out["designs"][name] = dict(eta=rr["eta"].tolist(), E=rr["E"].tolist(), F=rr["F"].tolist(), D=rr["D"].tolist(),
                                    rib=rr["rib_fill"].tolist(), t=rr["t_fine"].tolist())
    json.dump(out, open("../results/map.json", "w"))
    print("done")
