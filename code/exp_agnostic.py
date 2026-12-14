"""Experiment I: model-agnostic certification of regressors without a predictive variance.

The certificate is applied to two base regressors that provide no predictive variance:
  * POD-GBDT followed by the projection (PC-GBDT), and
  * a multilayer perceptron (scikit-learn, 2 x 128 tanh units, L-BFGS) followed by the projection (PC-MLP).
For such models the only distribution-free alternatives are split conformal prediction (SC) and conformal
prediction normalised by the nearest-neighbour distance (NC-kNN).  Same data, seeds, tolerances and metrics
as Experiment B (exp_cert.py)."""
import numpy as np, json, sys, warnings
from sklearn.neural_network import MLPRegressor
import common, baselines as B, cert as C, projection as PR

N = 128
SEEDS = [0, 1, 2, 3, 4]
ALPHA = 0.1
EPS = dict(eta3=0.002, D3=0.010, Fmax=8.0, E3=0.006, tsup=0.006)
sets = common.load()
pool, cal, test, ood = sets["pool"], sets["cal"], sets["test"], sets["ood"]
KEYS = ["eta", "D", "E", "F"]


def fit_mlp(x, Y, seed):
    T = np.concatenate([Y["t"]] + [Y[k] for k in KEYS], axis=1)
    mu, sd = T.mean(0), T.std(0) + 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh", solver="lbfgs", max_iter=4000,
                         alpha=1e-4, random_state=seed).fit(x, (T - mu) / sd)

    def predict(xq):
        P = m.predict(xq) * sd + mu
        out = {"t": P[:, :64]}
        o = 64
        for k in KEYS:
            out[k] = P[:, o:o + 3]; o += 3
        return out
    return predict


def qoi_pred(p):
    return dict(eta3=p["eta"][:, 2], D3=p["D"][:, 2], Fmax=p["F"].max(1), E3=p["E"][:, 2])


def metrics(b_id, b_ood, e_id, e_ood, eps):
    r = dict(cov_id=float(np.mean(e_id <= b_id)), cov_ood=float(np.mean(e_ood <= b_ood)),
             w_id=float(np.mean(b_id)), w_ood=float(np.mean(b_ood)))
    for nm, b, e in [("id", b_id, e_id), ("ood", b_ood, e_ood)]:
        b = np.broadcast_to(b, e.shape)
        cert = b <= eps
        r["cert_" + nm] = float(cert.mean())
        r["false_" + nm] = float(np.mean(e[cert] > eps)) if cert.any() else 0.0
    return r


res = []
for base in ["PC-GBDT", "PC-MLP"]:
    for seed in SEEDS:
        perm = np.random.default_rng(100 + seed).permutation(len(pool["x"]))
        tr = common.subset(pool, perm[:N])
        raw = B.fit_gbdt(tr["x"], tr, seed=seed) if base == "PC-GBDT" else fit_mlp(tr["x"], tr, seed)
        pred = lambda x, raw=raw: PR.project(raw(x), common.from_x(x))
        S = dict(tr=tr, cal=cal, test=test, ood=ood)
        P = {k: pred(s["x"]) for k, s in S.items()}
        rec = dict(base=base, seed=seed, res={})
        for qn in ["eta3", "D3", "Fmax", "E3", "tsup"]:
            if qn == "tsup":
                err = {k: np.abs(P[k]["t"] - s["t"]).max(1) for k, s in S.items()}
                qfun = lambda x: pred(x)["t"].max(1)
                sd_q = 1.0
            else:
                tru = {k: common.qoi(s)[qn] for k, s in S.items()}
                err = {k: np.abs(qoi_pred(P[k])[qn] - tru[k]) for k in S}
                qfun = (lambda qn: (lambda x: qoi_pred(pred(x))[qn]))(qn)
                sd_q = float(np.std(tru["test"]))
            w = C.sensitivity_weights(qfun, tr["x"])
            ell = C.nn_scale(tr["x"], w)
            meth = {}
            for tag, ww, el in [("LCC-I", None, None), ("LCC-W", w, None), ("LCC", w, ell)]:
                L = C.LCC(tr["x"], err["tr"], ww, el); L.calibrate(cal["x"], err["cal"], ALPHA)
                meth[tag] = metrics(L.bound(test["x"]), L.bound(ood["x"]), err["test"], err["ood"], EPS[qn])
            qh = C.split_conformal(err["cal"], ALPHA)
            meth["SC"] = metrics(np.full(len(test["x"]), qh), np.full(len(ood["x"]), qh), err["test"], err["ood"], EPS[qn])
            dn = {k: C.nn_distance(S[k]["x"], tr["x"]) for k in ["cal", "test", "ood"]}
            qk = C.normalized_conformal(err["cal"], dn["cal"], ALPHA)
            meth["NC-kNN"] = metrics(qk * dn["test"], qk * dn["ood"], err["test"], err["ood"], EPS[qn])
            for m in meth.values():
                m["w_id_n"] = m["w_id"] / sd_q
            meth["rmse_or_mae_id"] = float(np.mean(err["test"]))
            rec["res"][qn] = meth
        res.append(rec)
        print(base, seed, {q: (round(rec["res"][q]["LCC"]["cov_ood"], 2), round(rec["res"][q]["NC-kNN"]["cov_ood"], 2),
                               round(rec["res"][q]["SC"]["cov_ood"], 2)) for q in rec["res"]}, flush=True)
        json.dump(res, open("../results/cert_agnostic_128.json", "w"))
