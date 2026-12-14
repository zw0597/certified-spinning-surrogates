"""Fig. 5: thickness-field predictions for one ID and one OOD case (n = 64 training points)."""
import numpy as np, json
from fig_style import plt, panel, COL
import common, surrogate as S, baselines as Bl, projection as PR, rm

sets = common.load(); pool, test, ood = sets["pool"], sets["test"], sets["ood"]
perm = np.random.default_rng(100).permutation(len(pool["x"]))
tr = common.subset(pool, perm[:64])
mlp = S.train("mlp", tr["x"], tr, seed=0)
pcs = S.train("pcs", tr["x"], tr, seed=0, lam_jac=1e-3)
gp = Bl.fit_gpr(tr["x"], tr, seed=0)
dist = common.ood_distance(ood["theta"])
i_id = int(np.argmin(np.abs(test["eta"][:, 2] - np.median(test["eta"][:, 2]))))
i_ood = int(np.argsort(dist)[int(0.9 * len(dist))])
sc = (np.arange(rm.M_COARSE) + 0.5) * common.DSC
fig, axs = plt.subplots(2, 2, figsize=(7.3, 4.6), gridspec_kw=dict(height_ratios=[1.25, 1]))
plt.subplots_adjust(hspace=0.16, wspace=0.28, top=0.86)
out = {}
for col, (s, i, ttl) in enumerate([(test, i_id, "ID case"), (ood, i_ood, f"OOD case (distance {dist[i_ood]:.2f})")]):
    x = s["x"][i:i + 1]; th = s["theta"][i:i + 1]
    pm, pp, pg = mlp["predict"](x), pcs["predict"](x), gp(x)
    pgp = PR.project(pg, th)
    env = th[0, 5] + common.envelope_np(th[0, 2])[0]
    ax = axs[0, col]
    ax.step(sc, env, where="mid", color="#9aa5b4", lw=0.9, ls="--", label=r"envelope $t_0+\bar S$")
    ax.plot(sc, s["t"][i], color=COL["RM"], lw=1.6, label="RM (reference)")
    ax.plot(sc, pm["t"][0], color=COL["MLP"], lw=1.0, label="MLP")
    ax.plot(sc, pg["t"][0], color=COL["GPR"], lw=1.0, ls="-.", label="POD-GPR")
    ax.plot(sc, pp["t"][0], color=COL["PCS"], lw=1.0, ls="--", label="PCS-Net")
    ax.plot(sc, pgp["t"][0], color=COL["PCGPR"], lw=1.0, ls=":", label="PC-GPR")
    ax.set_title(ttl, fontsize=8.5)
    ax.set_xticklabels([])
    if col == 0:
        ax.set_ylabel("thickness $t$ [mm]")
    panel(ax, "(a)" if col == 0 else "(b)", x=-0.15)
    ax.set_ylim(env.min() - 0.12, env.max() + 0.12)
    ax2 = axs[1, col]
    for p, c, ls, nm in [(pm, COL["MLP"], "-", "MLP"), (pg, COL["GPR"], "-.", "POD-GPR"), (pp, COL["PCS"], "--", "PCS-Net"), (pgp, COL["PCGPR"], ":", "PC-GPR")]:
        ax2.plot(sc, 1000 * (p["t"][0] - s["t"][i]), color=c, lw=1.0, ls=ls)
    ax2.axhline(0, color="k", lw=0.5)
    viol = 1000 * np.maximum(pm["t"][0] - env, 0)
    ax2.set_xlabel("axial position $s$ [mm]")
    panel(ax2, "(c)" if col == 0 else "(d)", x=-0.15)
    if col == 0:
        ax2.set_ylabel(r"error [$\mu$m]")
    for nm, p in [("MLP", pm), ("POD-GPR", pg), ("PCS", pp), ("PC-GPR", pgp)]:
        g = th[0, 5] + common.envelope_np(th[0, 2])[0] - p["t"][0]
        out[f"{ttl[:3]}_{nm}"] = dict(rmse_um=float(1000 * np.sqrt(np.mean((p["t"][0] - s["t"][i]) ** 2))),
                                      vol=float(abs((p["t"][0] - th[0, 5]).sum() * common.DSC + p["E"][0, 2]) / (th[0, 5] * rm.L_WALL)),
                                      max_pen_um=float(1000 * max(0, -g.min())))
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, 0.995), columnspacing=1.0, handlelength=2.0)
fig.savefig("../figs/fig5_fields.pdf"); fig.savefig("../figs/fig5_fields.png", dpi=200)
json.dump(dict(i_id=i_id, i_ood=i_ood, theta_id=test["theta"][i_id].tolist(), theta_ood=ood["theta"][i_ood].tolist(), stats=out),
          open("../results/fig5_stats.json", "w"))
print(json.dumps(out, indent=0))
