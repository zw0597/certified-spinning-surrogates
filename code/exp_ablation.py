"""Experiment C: ablation of the hard-constraint heads and Jacobian regularisation (n=128)."""
import numpy as np, json
import common, surrogate as S, metrics as M

sets = common.load()
pool, test, ood = sets["pool"], sets["test"], sets["ood"]
VARIANTS = [("PCS (full)", ("env", "mono"), 1e-3),
            ("w/o Jacobian reg.", ("env", "mono"), 0.0),
            ("w/o Jac., w/o monotone heads", ("env",), 0.0),
            ("w/o Jac., w/o envelope head", ("mono",), 0.0),
            ("w/o Jac., w/o both heads", (), 0.0)]
res = []
for n in [64, 128]:
    for seed in range(5):
        perm = np.random.default_rng(100 + seed).permutation(len(pool["x"]))
        tr = common.subset(pool, perm[:n])
        for name, var, lj in VARIANTS:
            m = S.train("pcs", tr["x"], tr, seed=seed, lam_jac=lj, variant=var)
            pid, pood = m["predict"](test["x"]), m["predict"](ood["x"])
            res.append(dict(name=name, n=n, seed=seed, id=M.accuracy(pid, test), ood=M.accuracy(pood, ood),
                            phys_id=M.physics_violations(pid, test["theta"]),
                            phys_ood=M.physics_violations(pood, ood["theta"])))
            print(name, n, seed, round(res[-1]["id"]["t_rmse_um"], 2), round(res[-1]["ood"]["t_rmse_um"], 2), flush=True)
        json.dump(res, open("../results/ablation.json", "w"))
