"""Experiment A: accuracy, physics consistency and training cost vs. training-set size."""
import numpy as np, json, time, sys
import common, surrogate as S, baselines as B, metrics as M, projection as PR

SIZES = [32, 64, 128, 256, 512]
SEEDS = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2, 3, 4]
LAMJ = 1e-3
which = sys.argv[1] if len(sys.argv) > 1 else "nn"
sets = common.load()
pool, test, ood = sets["pool"], sets["test"], sets["ood"]
res = []
for seed in SEEDS:
    perm = np.random.default_rng(100 + seed).permutation(len(pool["x"]))
    for n in SIZES:
        tr = common.subset(pool, perm[:n])
        runs = []
        if which == "nn":
            runs += [("MLP", lambda: S.train("mlp", tr["x"], tr, seed=seed)),
                     ("MLP-soft", lambda: S.train("mlp", tr["x"], tr, seed=seed, lam_phys=1.0)),
                     ("PCS", lambda: S.train("pcs", tr["x"], tr, seed=seed, lam_jac=LAMJ))]
        elif which == "ens":
            runs += [("DeepEns", lambda: [S.train("mlp", tr["x"], tr, seed=1000 * seed + j) for j in range(5)])]
        elif which == "gp":
            runs += [("POD-GPR", lambda: B.fit_gpr(tr["x"], tr, seed=seed)),
                     ("POD-GBDT", lambda: B.fit_gbdt(tr["x"], tr, seed=seed))]
        for name, fit in runs:
            t0 = time.time()
            m = fit()
            ttrain = time.time() - t0
            if name == "DeepEns":
                pf = lambda x: S.predict_ensemble(m, x)[0]
            elif name in ("POD-GPR", "POD-GBDT"):
                pf = m
            else:
                pf = m["predict"]
            t1 = time.time(); pid = pf(test["x"]); tinf = (time.time() - t1) / len(test["x"])
            pood = pf(ood["x"])
            rec = dict(model=name, n=n, seed=seed, t_train=ttrain, t_inf=tinf,
                       id=M.accuracy(pid, test), ood=M.accuracy(pood, ood),
                       phys_id=M.physics_violations(pid, test["theta"]),
                       phys_ood=M.physics_violations(pood, ood["theta"]))
            res.append(rec)
            if name in ("MLP", "POD-GPR", "POD-GBDT", "DeepEns"):
                t1 = time.time(); qid = PR.project(pid, test["theta"]); tp = (time.time() - t1) / len(test["x"])
                qood = PR.project(pood, ood["theta"])
                res.append(dict(model=name + "+Proj", n=n, seed=seed, t_train=ttrain, t_inf=tinf + tp,
                                id=M.accuracy(qid, test), ood=M.accuracy(qood, ood),
                                phys_id=M.physics_violations(qid, test["theta"]),
                                phys_ood=M.physics_violations(qood, ood["theta"])))
            print(name, n, seed, f"{ttrain:.1f}s", round(rec["id"]["t_rmse_um"], 2), round(rec["id"]["eta3_mae"], 4),
                  round(rec["id"]["Fmax_mae"], 2), flush=True)
        json.dump(res, open(f"../results/acc_{which}{sys.argv[3] if len(sys.argv) > 3 else ''}.json", "w"))
