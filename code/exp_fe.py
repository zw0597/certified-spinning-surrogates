"""Experiment J: transfer of the framework to an independent finite element (FE) simulator.

Uses ../data/fe_datasets.pkl (gen_fe_data.py).  Three studies:
  J1  cross-model comparison of the RM with the FE model on the same designs (rank correlations of the quantities
      of interest and agreement of the dominant inputs);
  J2  physics-consistent surrogates on FE data: POD-GPR and POD-GBDT with and without the projection, in the
      area-equivalent thickness coordinate tau, with the volume identity imposed with the volume change measured on the
      FE mesh (predicted as an additional output);
  J3  error certificates on FE data for PC-GPR: GP intervals, SC, NC-kNN, NC-GP and LCC, ID and OOD.
"""
import numpy as np, pickle, json, warnings
from scipy.stats import spearmanr, norm
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.ensemble import HistGradientBoostingRegressor
import rm, common, cert as C
from projection import isotonic3, simplex_proj

warnings.filterwarnings("ignore")
D = pickle.load(open("../data/fe_datasets.pkl", "rb"))
DS = common.DSC
KEYS = ["eta", "D", "E", "F"]


def pack(rows):
    ok = [r for r in rows if r["ok"]]
    th = np.array([r["theta"] for r in ok])
    out = dict(theta=th, x=common.to_x(th), tau=np.array([r["tau"] for r in ok]), t=np.array([r["t"] for r in ok]),
               eta=np.array([r["eta"] for r in ok]), D=np.array([r["D"] for r in ok]), E=np.array([r["E"] for r in ok]),
               F=np.array([r["F"] for r in ok]), vres=np.array([r["vol_resid"] for r in ok]),
               rm_eta=np.array([r["rm"]["eta"] for r in ok]), rm_D=np.array([r["rm"]["D"] for r in ok]),
               rm_E=np.array([r["rm"]["E"] for r in ok]), rm_F=np.array([r["rm"]["F"] for r in ok]),
               rm_t=np.array([r["rm"]["t"] for r in ok]), n_fail=len(rows) - len(ok),
               time=np.array([r["time"] for r in ok]))
    t0 = th[:, 5]
    out["dV"] = out["vres"] * t0 * rm.L_WALL                 # (V - V0)/R_m measured on the FE mesh [mm^2]
    return out


S = {k: pack(D[k]) for k in ["pool", "cal", "test", "ood"]}


def tau_upper(theta):
    """Area-equivalent upper bound tau(t0 + S) averaged over the coarse cells."""
    out = []
    for th in theta:
        t0, rR = th[5], th[2]
        R_in = rm.R_W - t0 / 2
        Sf = rm.envelope(rR)[0]
        tt = t0 + Sf
        tauf = ((R_in + tt) ** 2 - R_in ** 2) / (2 * rm.R_W)
        out.append(tauf.reshape(rm.M_COARSE, -1).mean(1))
    return np.array(out)


def tau_to_t(tau, theta):
    R_in = rm.R_W - theta[:, 5:6] / 2
    return np.sqrt(R_in ** 2 + 2 * rm.R_W * tau) - R_in


for s in S.values():
    s["tau_up"] = tau_upper(s["theta"])


def contact_tolerance(tr):
    """Data-driven relaxation of the contact bound: per-cell largest exceedance of the bound in the training data
    (penalty contact and cell averaging of the tooth-tip arc let the FE surface exceed the analytic envelope)."""
    return np.maximum((tr["tau"] - tr["tau_up"]).max(0), 0.0)


def project(pred, theta, tau_up):
    out = {k: np.array(v, dtype=float).copy() for k, v in pred.items()}
    out["eta"] = isotonic3(out["eta"], upper=1.0)
    out["D"] = isotonic3(out["D"], lower=0.0)
    out["E"] = isotonic3(out["E"], lower=0.0)
    t0 = theta[:, 5]
    G = (tau_up - t0[:, None]).sum(1) * DS + out["E"][:, 2] - out["dV"]
    g = simplex_proj(tau_up - out["tau"], np.maximum(G, 1e-9) / DS)
    out["tau"] = tau_up - g
    return out


def targets(Y, n_pod):
    pca = PCA(n_components=n_pod).fit(Y["tau"])
    T = np.concatenate([pca.transform(Y["tau"])] + [Y[k] for k in KEYS] + [Y["dV"][:, None]], axis=1)
    mu, sd = T.mean(0), T.std(0) + 1e-8
    return pca, (T - mu) / sd, mu, sd


def unpack(P, pca, n_pod):
    out = {"tau": pca.inverse_transform(P[:, :n_pod])}
    o = n_pod
    for k in KEYS:
        out[k] = P[:, o:o + 3]; o += 3
    out["dV"] = P[:, o]
    return out


def fit(kind, x, Y, seed, n_pod=8):
    pca, T, mu, sd = targets(Y, n_pod)
    models = []
    for j in range(T.shape[1]):
        if kind == "gpr":
            k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(9), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
                + WhiteKernel(1e-4, (1e-8, 1e-1))
            mdl = GaussianProcessRegressor(k, normalize_y=False, random_state=seed).fit(x, T[:, j])
        else:
            mdl = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=max(3, len(x) // 40), random_state=seed).fit(x, T[:, j])
        models.append(mdl)

    def predict(xq, return_std=False):
        if kind == "gpr":
            MS = [m.predict(xq, return_std=True) for m in models]
            M = np.array([a for a, b in MS]).T * sd + mu
            Sd = np.array([b for a, b in MS]).T * sd
        else:
            M = np.array([m.predict(xq) for m in models]).T * sd + mu
            Sd = None
        out = unpack(M, pca, n_pod)
        if return_std:
            o = n_pod
            std = {}
            for k in KEYS:
                std[k] = Sd[:, o:o + 3]; o += 3
            return out, std
        return out
    return predict


def qoi(Y):
    return dict(eta3=Y["eta"][:, 2], D3=Y["D"][:, 2], Fmax=Y["F"].max(1), E3=Y["E"][:, 2])


def field_err(P, s):
    t_hat = tau_to_t(P["tau"], s["theta"])
    return t_hat - s["t"]


def phys(P, s):
    pen = (P["tau"] - s["tau_up"]).max(1)
    vol = np.abs((P["tau"] - s["theta"][:, 5:6]).sum(1) * DS + P["E"][:, 2] - P["dV"]) / (s["theta"][:, 5] * rm.L_WALL)
    return dict(pen_frac=float(np.mean(pen > 1e-3)), vol=float(np.mean(vol)))


res = {"n_fail": {k: int(v["n_fail"]) for k, v in S.items()}, "n_ok": {k: int(len(v["theta"])) for k, v in S.items()},
       "fe_time_mean": float(np.mean(np.r_[[S[k]["time"] for k in S]].ravel()) if False else np.mean(np.concatenate([S[k]["time"] for k in S]))),
       "fe_vres_absmax": float(np.max(np.abs(np.concatenate([S[k]["vres"] for k in S])))),
       "fe_vres_absmean": float(np.mean(np.abs(np.concatenate([S[k]["vres"] for k in S]))))}

# ----------------------------------------------------------------------------- J1 cross-model comparison
allS = {k: np.concatenate([S["pool"][k], S["test"][k], S["cal"][k]]) for k in ["theta", "eta", "D", "E", "F", "rm_eta", "rm_D", "rm_E", "rm_F", "t", "rm_t"]}
xs = (allS["theta"] - rm.LO) / (rm.HI - rm.LO)
cm = {}
for q, a, b in [("eta3", allS["eta"][:, 2], allS["rm_eta"][:, 2]), ("D3", allS["D"][:, 2], allS["rm_D"][:, 2]),
                ("Fmax", allS["F"].max(1), allS["rm_F"].max(1)), ("E3", allS["E"][:, 2], allS["rm_E"][:, 2])]:
    rho = spearmanr(a, b).correlation
    ca = np.linalg.lstsq(np.c_[np.ones(len(xs)), xs], (a - a.mean()) / a.std(), rcond=None)[0][1:]
    cb = np.linalg.lstsq(np.c_[np.ones(len(xs)), xs], (b - b.mean()) / b.std(), rcond=None)[0][1:]
    top_fe = list(np.argsort(-np.abs(ca))[:3]); top_rm = list(np.argsort(-np.abs(cb))[:3])
    cm[q] = dict(spearman=float(rho), coef_fe=ca.tolist(), coef_rm=cb.tolist(), top_fe=[rm.NAMES[i] for i in top_fe],
                 top_rm=[rm.NAMES[i] for i in top_rm], sign_agree=int(np.sum(np.sign(ca) == np.sign(cb))),
                 mean_fe=float(a.mean()), mean_rm=float(b.mean()),
                 frac_fe_above_lim=float(np.mean(a > {"D3": 0.30, "Fmax": 130.0}.get(q, np.inf))),
                 frac_rm_above_lim=float(np.mean(b > {"D3": 0.30, "Fmax": 130.0}.get(q, np.inf))))
prof = [spearmanr(u, v).correlation for u, v in zip(allS["t"], allS["rm_t"])]
cm["profile_spearman_median"] = float(np.median(prof))
res["cross_model"] = cm
print("J1", json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ["spearman", "top_fe", "top_rm", "sign_agree"]}) for k, v in cm.items()}))

# ----------------------------------------------------------------------------- J2 accuracy and consistency
acc = []
pool = S["pool"]
NALL = len(pool["x"])                  # N = 999 denotes "all converged pool designs" (single model)
for N in [32, 64, 96, 999]:
    seeds = [0] if N == 999 else [0, 1, 2, 3, 4]
    for seed in seeds:
        idx = np.random.default_rng(300 + seed).permutation(len(pool["x"]))[:min(N, NALL)]
        tr = {k: v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(pool["x"]) else v for k, v in pool.items()}
        off = contact_tolerance(tr)
        for kind in ["gpr", "gbdt"]:
            pr = fit(kind, tr["x"], tr, seed)
            for setn in ["test", "ood"]:
                s = S[setn]
                P = pr(s["x"])
                PP = project(P, s["theta"], s["tau_up"] + off)
                for tag, Q in [("raw", P), ("proj", PP)]:
                    e = field_err(Q, s)
                    q_t, q_p = qoi(s), qoi(Q)
                    sx = dict(s); sx["tau_up"] = s["tau_up"] + off
                    acc.append(dict(N=N, seed=seed, model=kind, proj=tag, set=setn,
                                    rmse_um=float(1000 * np.sqrt(np.mean(e ** 2))),
                                    mae={k: float(np.mean(np.abs(q_p[k] - q_t[k]))) for k in q_t}, **phys(Q, sx), tol_um=float(1000 * off.max())))
res["accuracy"] = acc
for kind in ["gpr", "gbdt"]:
    for setn in ["test", "ood"]:
        line = []
        for N in [32, 64, 96, 999]:
            r = [a["rmse_um"] for a in acc if a["N"] == N and a["model"] == kind and a["set"] == setn and a["proj"] == "raw"]
            p = [a["rmse_um"] for a in acc if a["N"] == N and a["model"] == kind and a["set"] == setn and a["proj"] == "proj"]
            line.append("%d:%.1f->%.1f" % (N, np.mean(r), np.mean(p)))
        print("J2", kind, setn, " ".join(line))

# ----------------------------------------------------------------------------- J3 certificates
ALPHA = 0.1
cert = []
for seed in [0, 1, 2, 3, 4]:
    idx = np.random.default_rng(300 + seed).permutation(len(pool["x"]))[:96]
    tr = {k: v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(pool["x"]) else v for k, v in pool.items()}
    tr["tau_up"] = pool["tau_up"][idx]
    off = contact_tolerance(tr)
    pr = fit("gpr", tr["x"], tr, seed)
    sets = dict(tr=tr, cal=S["cal"], test=S["test"], ood=S["ood"])
    P, SD = {}, {}
    for k, s in sets.items():
        p, sd = pr(s["x"], return_std=True)
        P[k] = project(p, s["theta"], s["tau_up"] + off); SD[k] = sd
    rec = {}
    for qn in ["eta3", "D3", "Fmax", "E3", "tsup"]:
        if qn == "tsup":
            err = {k: np.abs(field_err(P[k], s)).max(1) for k, s in sets.items()}
            qf = lambda x: tau_to_t(project(pr(x), common.from_x(x), tau_upper(common.from_x(x)) + off)["tau"], common.from_x(x)).max(1)
            sdq = None
        else:
            err = {k: np.abs(qoi(P[k])[qn] - qoi(s)[qn]) for k, s in sets.items()}
            qf = (lambda qn: lambda x: qoi(project(pr(x), common.from_x(x), tau_upper(common.from_x(x)) + off))[qn])(qn)
            col = {"eta3": ("eta", 2), "D3": ("D", 2), "E3": ("E", 2), "Fmax": ("F", None)}[qn]
            if col[1] is None:
                sdq = {k: SD[k]["F"][np.arange(len(SD[k]["F"])), np.argmax(P[k]["F"], 1)] for k in sets}
            else:
                sdq = {k: SD[k][col[0]][:, col[1]] for k in sets}
        m = {}

        def cov(bt, bo):
            return dict(cov_id=float(np.mean(err["test"] <= bt)), cov_ood=float(np.mean(err["ood"] <= bo)),
                        w_id=float(np.mean(bt)))
        if sdq is not None:
            z = norm.ppf(1 - ALPHA / 2)
            m["GP"] = cov(z * sdq["test"], z * sdq["ood"])
            qk = C.normalized_conformal(err["cal"], sdq["cal"], ALPHA)
            m["NC-GP"] = cov(qk * sdq["test"], qk * sdq["ood"])
        q = C.split_conformal(err["cal"], ALPHA)
        m["SC"] = cov(np.full(len(err["test"]), q), np.full(len(err["ood"]), q))
        dn = {k: C.nn_distance(sets[k]["x"], tr["x"]) for k in ["cal", "test", "ood"]}
        q = C.normalized_conformal(err["cal"], dn["cal"], ALPHA)
        m["NC-kNN"] = cov(q * dn["test"], q * dn["ood"])
        w = C.sensitivity_weights(qf, tr["x"])
        L = C.LCC(tr["x"], err["tr"], w, C.nn_scale(tr["x"], w)); L.calibrate(S["cal"]["x"], err["cal"], ALPHA)
        m["LCC"] = cov(L.bound(S["test"]["x"]), L.bound(S["ood"]["x"]))
        rec[qn] = m
    cert.append(rec)
    print("J3 seed", seed, {q: {k: (round(v["cov_id"], 2), round(v["cov_ood"], 2)) for k, v in rec[q].items()} for q in rec}, flush=True)
res["cert"] = cert
json.dump(res, open("../results/fe_transfer.json", "w"), indent=1)
print("saved")
