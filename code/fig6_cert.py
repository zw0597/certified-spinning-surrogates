"""Fig. 6: certified error bounds -- coverage, sharpness, OOD behaviour."""
import numpy as np, json
from fig_style import plt, panel, COL
import common, baselines as Bl, projection as PR, cert as C

R = json.load(open("../results/cert_pcgpr_128.json"))
METH = [("GP", "GP ($\\pm z\\sigma$)", "#7A9CC6"), ("DeepEns", "Deep ens.", COL["ENS"]),
        ("SC", "Split conf.", COL["SC"]), ("NC-kNN", "NC-kNN", COL["KNN"]), ("NC-Ens", "NC-Ens", "#E39C9A"),
        ("NC-GP", "NC-GP", "#0B3C73"), ("LCC-I", "LCC-I", COL["LCCI"]), ("LCC-W", "LCC-W", COL["LCCW"]),
        ("LCC-WQ", "LCC (ours)", "#0E5C3A")]
QOIS = [("eta3", r"$\eta_3$", "o"), ("D3", r"$D_3$", "s"), ("Fmax", r"$F_{\max}$", "^"), ("E3", r"$E_3$", "D")]


def agg(q, m, key, a="0.1"):
    v = [r["res"][q][a][m][key] for r in R if m in r["res"][q][a]]
    return np.mean(v) if v else np.nan


fig = plt.figure(figsize=(7.3, 4.9))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.30)
# (a) coverage
ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(METH))
for j, (q, ql, mk) in enumerate(QOIS):
    off = (j - 1.5) * 0.17
    cid = [agg(q, m, "cov_id") for m, _, _ in METH]
    cood = [agg(q, m, "cov_ood") for m, _, _ in METH]
    ax.scatter(x + off, cid, marker=mk, s=14, color="#1A2433", label=f"{ql}, ID" if j == 0 else None, zorder=3)
    ax.scatter(x + off, cood, marker=mk, s=14, facecolor="white", edgecolor="#C8641E", lw=0.8, zorder=3,
               label=f"{ql}, OOD" if j == 0 else None)
ax.axhline(0.9, color="k", lw=0.7, ls="--")
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in METH], rotation=35, ha="right", fontsize=6.6)
ax.set_ylabel("empirical coverage")
ax.set_ylim(0.3, 1.02)
from matplotlib.lines import Line2D
hs = [Line2D([], [], marker=mk, ls="", color="#1A2433", ms=4) for _, _, mk in QOIS]
ax.legend(hs + [Line2D([], [], marker="o", ls="", color="#1A2433", ms=4), Line2D([], [], marker="o", ls="", mfc="white", mec="#C8641E", ms=4),
               Line2D([], [], color="k", lw=0.7, ls="--")],
          [ql for _, ql, _ in QOIS] + ["ID (filled)", "OOD (open)", r"nominal $1-\alpha$"], ncol=2, fontsize=6.2, loc="lower right",
          handletextpad=0.3, columnspacing=0.8, framealpha=0.95)
panel(ax, "(a)", x=-0.17)
# (b) width
ax = fig.add_subplot(gs[0, 1])
w = 0.19
for j, (q, ql, mk) in enumerate(QOIS):
    wid = [agg(q, m, "w_id_n") for m, _, _ in METH]
    ax.bar(x + (j - 1.5) * w, wid, width=w, color=["#d5dbe3", "#b5bfcc", "#8c99aa", "#5f6d80"][j], edgecolor="none", label=ql)
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in METH], rotation=35, ha="right", fontsize=6.6)
ax.set_ylabel("normalised half-width (ID)")
ax.set_yscale("log")
from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(0.03, 0.7)
ax.legend(ncol=4, fontsize=6.5, loc="upper left", handlelength=1.0, columnspacing=0.8)
panel(ax, "(b)", x=-0.17)

# per-point analysis for n=128, seed 0
sets = common.load(); pool, cal, test, ood = sets["pool"], sets["cal"], sets["test"], sets["ood"]
perm = np.random.default_rng(100).permutation(len(pool["x"]))
tr = common.subset(pool, perm[:128])
gp = Bl.fit_gpr(tr["x"], tr, seed=0)
pred = lambda x: PR.project(gp(x), common.from_x(x))
q = lambda p: p["eta"][:, 2]
etr, ecal = np.abs(q(pred(tr["x"])) - tr["eta"][:, 2]), np.abs(q(pred(cal["x"])) - cal["eta"][:, 2])
eood, eid = np.abs(q(pred(ood["x"])) - ood["eta"][:, 2]), np.abs(q(pred(test["x"])) - test["eta"][:, 2])
wv = C.sensitivity_weights(lambda x: q(pred(x)), tr["x"])
L = C.LCC(tr["x"], etr, wv, C.nn_scale(tr["x"], wv)); L.calibrate(cal["x"], ecal, 0.1)
L1 = C.LCC(tr["x"], etr, wv); L1.calibrate(cal["x"], ecal, 0.1); bo_lin = L1.bound(ood["x"])
bo, bi = L.bound(ood["x"]), L.bound(test["x"])
dbox = common.ood_distance(ood["theta"])
draw = L.raw_dist(ood["x"]).min(1)
_, gstd_c = gp(cal["x"], return_std=True); _, gstd_o = gp(ood["x"], return_std=True)
qg = C.normalized_conformal(ecal, gstd_c["eta"][:, 2], 0.1); bo_gp = qg * gstd_o["eta"][:, 2]
qs = C.split_conformal(ecal, 0.1)
dn_c, dn_o = C.nn_distance(cal["x"], tr["x"]), C.nn_distance(ood["x"], tr["x"])
qk = C.normalized_conformal(ecal, dn_c, 0.1); bo_k = qk * dn_o

ax = fig.add_subplot(gs[1, 0])
sc = ax.scatter(bo, eood, c=dbox, s=6, cmap="viridis", lw=0, alpha=0.85)
ax.scatter(bi, eid, s=3, color="#9aa5b4", lw=0, alpha=0.5, label="ID test")
lim = [1e-5, max(bo.max(), eood.max()) * 1.3]
ax.plot(lim, lim, "k-", lw=0.7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(r"LCC bound $B(\theta)$ for $\eta_3$"); ax.set_ylabel(r"actual error $|e(\theta)|$")
ax.text(0.04, 0.95, f"points above the diagonal:\nOOD {np.mean(eood > bo):.1%}, ID {np.mean(eid > bi):.1%}",
        transform=ax.transAxes, fontsize=6.6, va="top", bbox=dict(facecolor="white", edgecolor="#9aa5b4", lw=0.5, alpha=0.92, pad=2))
cb = plt.colorbar(sc, ax=ax, pad=0.02); cb.set_label("distance to ID box", fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax.legend(loc="lower right", fontsize=6.5, markerscale=2)
panel(ax, "(c)", x=-0.17)

ax = fig.add_subplot(gs[1, 1])
edges = np.quantile(dbox, [0, 0.25, 0.5, 0.75, 1.0])
mid = []
covs = {k: [] for k in ["SC", "NC-kNN", "NC-GP", "LCC-W", "LCC"]}
for a, b in zip(edges[:-1], edges[1:]):
    m = (dbox >= a) & (dbox <= b); mid.append(0.5 * (a + b))
    covs["SC"].append(np.mean(eood[m] <= qs)); covs["NC-kNN"].append(np.mean(eood[m] <= bo_k[m]))
    covs["NC-GP"].append(np.mean(eood[m] <= bo_gp[m])); covs["LCC-W"].append(np.mean(eood[m] <= bo_lin[m])); covs["LCC"].append(np.mean(eood[m] <= bo[m]))
for k, c in [("SC", COL["SC"]), ("NC-kNN", COL["KNN"]), ("NC-GP", "#0B3C73"), ("LCC-W", COL["LCCW"]), ("LCC", "#0E5C3A")]:
    ax.plot(mid, covs[k], "-o", ms=3, color=c, label=k)
ax.axhline(0.9, color="k", lw=0.7, ls="--")
ax.set_xlabel("distance of OOD point to the ID box (quartile bins)")
ax.set_ylabel(r"coverage for $\eta_3$ (OOD)")
ax.set_ylim(0.0, 1.05)
ax.legend(fontsize=6.6, loc="lower left")
panel(ax, "(d)", x=-0.17)
fig.savefig("../figs/fig6_cert.pdf"); fig.savefig("../figs/fig6_cert.png", dpi=200)
json.dump(dict(covs=covs, mid=mid), open("../results/fig6_bins.json", "w"))
print("ok")
