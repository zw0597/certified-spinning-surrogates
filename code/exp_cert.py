"""Experiment B: certified error bounds (coverage, sharpness, OOD behaviour, trust region)."""
import numpy as np, json, sys, time
import common, surrogate as S, baselines as B, cert as C, projection as PR

SIZES = [int(a) for a in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["128"])]
BASE = sys.argv[2] if len(sys.argv) > 2 else "pcgpr"
SEEDS = [0, 1, 2, 3, 4]
ALPHAS = [0.1, 0.05]
EPS = dict(eta3=0.002, D3=0.010, Fmax=8.0, E3=0.006, tsup=0.006)   # trust-region tolerances
sets = common.load()
pool, cal, test, ood = sets["pool"], sets["cal"], sets["test"], sets["ood"]


def q_of(p):
    return dict(eta3=p["eta"][:, 2], D3=p["D"][:, 2], Fmax=p["F"].max(1), E3=p["E"][:, 2])


def q_true(s):
    d = common.qoi(s)
    return d


res = []
for n in SIZES:
    for seed in SEEDS:
        perm = np.random.default_rng(100 + seed).permutation(len(pool["x"]))
        tr = common.subset(pool, perm[:n])
        gp = B.fit_gpr(tr["x"], tr, seed=seed)
        if BASE == "pcgpr":
            base_pred = lambda x: PR.project(gp(x), common.from_x(x))
        else:
            _m = S.train("pcs", tr["x"], tr, seed=seed, lam_jac=1e-3)
            base_pred = _m["predict"]
        pcs = {"predict": base_pred}
        ens = [S.train("mlp", tr["x"], tr, seed=1000 * seed + j) for j in range(5)]
        P = {k: pcs["predict"](s["x"]) for k, s in [("tr", tr), ("cal", cal), ("test", test), ("ood", ood)]}
        EM, ES = {}, {}
        for k, s in [("cal", cal), ("test", test), ("ood", ood)]:
            EM[k], ES[k], _ = S.predict_ensemble(ens, s["x"])
        G, GS = {}, {}
        for k, s in [("cal", cal), ("test", test), ("ood", ood)]:
            G[k], GS[k] = gp(s["x"], return_std=True)
        truth = {k: q_true(s) for k, s in [("tr", tr), ("cal", cal), ("test", test), ("ood", ood)]}
        rec = dict(n=n, seed=seed, res={})
        for qn in ["eta3", "D3", "Fmax", "E3", "tsup"]:
            if qn == "tsup":
                err = {k: np.abs(P[k]["t"] - s["t"]).max(1) for k, s in [("tr", tr), ("cal", cal), ("test", test), ("ood", ood)]}
                qfun = lambda x: pcs["predict"](x)["t"].max(1)
            else:
                err = {k: np.abs(q_of(P[k])[qn] - truth[k][qn]) for k in ["tr", "cal", "test", "ood"]}
                qfun = (lambda qn: (lambda x: q_of(pcs["predict"](x))[qn]))(qn)
            sd_q = np.std(truth["test"][qn]) if qn != "tsup" else 1.0
            out = {}
            w = C.sensitivity_weights(qfun, tr["x"])
            for a in ALPHAS:
                meth = {}
                # --- Lipschitz-conformal (ours)
                ell = C.nn_scale(tr["x"], w)
                for tag, ww, el in [("LCC-I", None, None), ("LCC-W", w, None), ("LCC-WQ", w, ell)]:
                    L = C.LCC(tr["x"], err["tr"], ww, el)
                    lam = L.calibrate(cal["x"], err["cal"], a)
                    bt, bo = L.bound(test["x"]), L.bound(ood["x"])
                    meth[tag] = dict(lam=float(lam), cov_id=float(np.mean(err["test"] <= bt)), cov_ood=float(np.mean(err["ood"] <= bo)),
                                     w_id=float(np.mean(bt)), w_ood=float(np.mean(bo)))
                    if a == 0.1:
                        eps = EPS[qn]
                        for sname, b, e in [("id", bt, err["test"]), ("ood", bo, err["ood"])]:
                            cert = b <= eps
                            meth[tag]["cert_frac_" + sname] = float(cert.mean())
                            meth[tag]["false_cert_" + sname] = float(np.mean(e[cert] > eps)) if cert.any() else 0.0
                        if tag == "LCC-WQ":
                            meth[tag]["ell"] = ell
                            meth[tag]["dist_ood"] = L.raw_dist(ood["x"]).min(1).tolist()
                            meth[tag]["b_ood"] = bo.tolist(); meth[tag]["e_ood"] = err["ood"].tolist()
                            meth[tag]["b_id"] = bt.tolist(); meth[tag]["e_id"] = err["test"].tolist()
                            meth[tag]["w"] = w.tolist()
                # --- split conformal (constant)
                qh = C.split_conformal(err["cal"], a)
                meth["SC"] = dict(cov_id=float(np.mean(err["test"] <= qh)), cov_ood=float(np.mean(err["ood"] <= qh)), w_id=float(qh), w_ood=float(qh))
                if a == 0.1:
                    for sname, e in [("id", err["test"]), ("ood", err["ood"])]:
                        cert = np.full(e.shape, qh <= EPS[qn])
                        meth["SC"]["cert_frac_" + sname] = float(cert.mean())
                        meth["SC"]["false_cert_" + sname] = float(np.mean(e[cert] > EPS[qn])) if cert.any() else 0.0
                # --- normalised by NN distance
                dn = {k: C.nn_distance(s["x"], tr["x"]) for k, s in [("cal", cal), ("test", test), ("ood", ood)]}
                qn_ = C.normalized_conformal(err["cal"], dn["cal"], a)
                bt, bo = qn_ * dn["test"], qn_ * dn["ood"]
                meth["NC-kNN"] = dict(cov_id=float(np.mean(err["test"] <= bt)), cov_ood=float(np.mean(err["ood"] <= bo)),
                                      w_id=float(bt.mean()), w_ood=float(bo.mean()))
                if a == 0.1:
                    for sname, b, e in [("id", bt, err["test"]), ("ood", bo, err["ood"])]:
                        cert = b <= EPS[qn]
                        meth["NC-kNN"]["cert_frac_" + sname] = float(cert.mean())
                        meth["NC-kNN"]["false_cert_" + sname] = float(np.mean(e[cert] > EPS[qn])) if cert.any() else 0.0
                if qn != "tsup":
                    # --- deep ensemble Gaussian and conformalised ensemble
                    def ens_q(k):
                        m, s = EM[k], ES[k]
                        if qn == "Fmax":
                            j = np.argmax(m["F"], 1); return m["F"].max(1), s["F"][np.arange(len(j)), j]
                        key, idx = qn[:-1], int(qn[-1]) - 1
                        return m[key][:, idx], s[key][:, idx]
                    mc, sc_ = ens_q("cal"); mt, st_ = ens_q("test"); mo, so = ens_q("ood")
                    ec, et, eo = np.abs(mc - truth["cal"][qn]), np.abs(mt - truth["test"][qn]), np.abs(mo - truth["ood"][qn])
                    z = C.gaussian_halfwidth(1.0, a)
                    meth["DeepEns"] = dict(cov_id=float(np.mean(et <= z * st_)), cov_ood=float(np.mean(eo <= z * so)),
                                           w_id=float(np.mean(z * st_)), w_ood=float(np.mean(z * so)))
                    qe = C.normalized_conformal(ec, sc_, a)
                    meth["NC-Ens"] = dict(cov_id=float(np.mean(et <= qe * st_)), cov_ood=float(np.mean(eo <= qe * so)),
                                          w_id=float(np.mean(qe * st_)), w_ood=float(np.mean(qe * so)))
                    if a == 0.1:
                        for sname, b, e in [("id", qe * st_, et), ("ood", qe * so, eo)]:
                            cert = b <= EPS[qn]
                            meth["NC-Ens"]["cert_frac_" + sname] = float(cert.mean())
                            meth["NC-Ens"]["false_cert_" + sname] = float(np.mean(e[cert] > EPS[qn])) if cert.any() else 0.0
                    # --- GP
                    def gp_q(k):
                        m, s = G[k], GS[k]
                        if qn == "Fmax":
                            j = np.argmax(m["F"], 1); return m["F"].max(1), s["F"][np.arange(len(j)), j]
                        key, idx = qn[:-1], int(qn[-1]) - 1
                        return m[key][:, idx], s[key][:, idx]
                    mc, sc_ = gp_q("cal"); mt, st_ = gp_q("test"); mo, so = gp_q("ood")
                    ec = np.abs(mc - truth["cal"][qn])
                    et, eo = np.abs(mt - truth["test"][qn]), np.abs(mo - truth["ood"][qn])
                    meth["GP"] = dict(cov_id=float(np.mean(et <= z * st_)), cov_ood=float(np.mean(eo <= z * so)),
                                      w_id=float(np.mean(z * st_)), w_ood=float(np.mean(z * so)))
                    qg = C.normalized_conformal(ec, sc_, a)
                    meth["NC-GP"] = dict(cov_id=float(np.mean(et <= qg * st_)), cov_ood=float(np.mean(eo <= qg * so)),
                                         w_id=float(np.mean(qg * st_)), w_ood=float(np.mean(qg * so)))
                    if a == 0.1:
                        for sname, b, e in [("id", qg * st_, et), ("ood", qg * so, eo)]:
                            cert = b <= EPS[qn]
                            meth["NC-GP"]["cert_frac_" + sname] = float(cert.mean())
                            meth["NC-GP"]["false_cert_" + sname] = float(np.mean(e[cert] > EPS[qn])) if cert.any() else 0.0
                for mm in meth.values():
                    mm["w_id_n"] = mm["w_id"] / sd_q; mm["w_ood_n"] = mm["w_ood"] / sd_q
                out[str(a)] = meth
            rec["res"][qn] = out
        res.append(rec)
        print("n", n, "seed", seed, {q: (round(rec["res"][q]["0.1"]["LCC-WQ"]["cov_id"], 3), round(rec["res"][q]["0.1"]["LCC-WQ"]["cov_ood"], 3)) for q in rec["res"]}, flush=True)
        json.dump(res, open(f"../results/cert_{BASE}_{'_'.join(map(str, SIZES))}.json", "w"))
