"""Fig. 7: trust region on the (f, rR) slice."""
import numpy as np, json
from fig_style import plt, panel, COL
from matplotlib.colors import LogNorm

M = json.load(open("../results/map.json"))
fs, rs = np.array(M["fs"]), np.array(M["rs"])
NG = len(fs)
F, Rr = np.meshgrid(fs, rs)
T = {k: np.array(v).reshape(NG, NG) for k, v in M["truth"].items()}
P = {k: np.array(v).reshape(NG, NG) for k, v in M["pred"].items()}
B = {k: np.array(v).reshape(NG, NG) for k, v in M["bound"].items()}
EPS = dict(eta3=0.002, D3=0.010, Fmax=8.0)
D_LIM, F_LIM, ETA_T = 0.30, 130.0, 0.97

fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.6))
plt.subplots_adjust(wspace=0.62, left=0.07, right=0.80)
ax = axs[0]
err = np.abs(P["eta3"] - T["eta3"])
im = ax.pcolormesh(F, Rr, np.maximum(err, 1e-5), shading="auto", cmap="magma_r", norm=LogNorm(1e-5, 1e-2))
cs = ax.contour(F, Rr, B["eta3"], levels=[EPS["eta3"]], colors=["#0E5C3A"], linewidths=1.3)
ax.set_xlabel("feed $f$ [mm/rev]"); ax.set_ylabel(r"roller tip radius $r_R$ [mm]")
cb = plt.colorbar(im, ax=ax, pad=0.02); cb.set_label(r"$|\hat\eta_3-\eta_3|$", fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax.text(0.03, 0.97, r"line: $B_{\eta_3}=\varepsilon_\eta$", transform=ax.transAxes, va="top", fontsize=6.4, color="#0E5C3A",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
panel(ax, "(a)", x=-0.3)

ax = axs[1]
im = ax.pcolormesh(F, Rr, B["Fmax"], shading="auto", cmap="Greens_r", norm=LogNorm(1.0, 40.0))
ax.contour(F, Rr, B["Fmax"], levels=[EPS["Fmax"]], colors=["#0E5C3A"], linewidths=1.3)
tf, tr_, off = np.array(M["train_f"]), np.array(M["train_rR"]), np.array(M["train_offslice"])
near = off < np.quantile(off, 0.25)
ax.scatter(tf[near], tr_[near], s=7, c="white", edgecolor="k", lw=0.4, zorder=3, label="training pts (nearest 25%)")
cb = plt.colorbar(im, ax=ax, pad=0.02); cb.set_label(r"certified bound $B_{F}$ [kN]", fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax.set_xlabel("feed $f$ [mm/rev]")
ax.text(0.03, 0.97, r"line: $B_{F}=\varepsilon_F$", transform=ax.transAxes, va="top", fontsize=6.4, color="#0E5C3A",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
pass
panel(ax, "(b)", x=-0.3)

ax = axs[2]
cert = (B["eta3"] <= EPS["eta3"]) & (B["D3"] <= EPS["D3"]) & (B["Fmax"] <= EPS["Fmax"])
feas_t = (T["D3"] <= D_LIM) & (T["Fmax"] <= F_LIM)
feas_p = (P["D3"] <= D_LIM) & (P["Fmax"] <= F_LIM)
code = np.where(cert & feas_t, 2, np.where(cert & ~feas_t, 1, 0))
from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#eef0f3", "#f6c7c3", "#9ed3b6"])
ax.pcolormesh(F, Rr, code, shading="auto", cmap=cmap, vmin=-0.5, vmax=2.5)
wrong = cert & (feas_p != feas_t)
if wrong.any():
    ax.scatter(F[wrong], Rr[wrong], marker="x", s=10, color="k", lw=0.7, zorder=4)
ax.contour(F, Rr, T["D3"], levels=[D_LIM], colors=[COL["ENS"]], linewidths=1.0, linestyles="--")
ax.contour(F, Rr, T["Fmax"], levels=[F_LIM], colors=["#3f4a5a"], linewidths=1.0, linestyles=":")
ax.set_xlabel("feed $f$ [mm/rev]")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
hs = [Patch(color="#9ed3b6", label="certified, feasible"), Patch(color="#f6c7c3", label="certified, infeasible"),
      Patch(color="#eef0f3", label="not certified"),
      Line2D([], [], marker="x", ls="", color="k", ms=4, label="certified, wrong verdict"),
      Line2D([], [], color=COL["ENS"], ls="--", label=r"RM: $D_3=0.30$"), Line2D([], [], color="#3f4a5a", ls=":", label=r"RM: $F_{\max}=130$ kN")]
ax.legend(handles=hs, fontsize=5.9, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
panel(ax, "(c)", x=-0.3)
fig.savefig("../figs/fig7_map.pdf"); fig.savefig("../figs/fig7_map.png", dpi=200)
sub = {k: float(np.mean(B[k] <= EPS[k])) for k in EPS}
bad = {k: float(np.mean((np.abs(P[k] - T[k]) > EPS[k])[B[k] <= EPS[k]])) for k in EPS}
json.dump(dict(cert_frac=float(cert.mean()), cert_frac_each=sub, false_cert_each=bad, lam=M["lam"],
               frac_feasible=float(feas_t.mean()), frac_cert_feasible=float(np.mean(cert & feas_t)),
               frac_cert_infeasible=float(np.mean(cert & ~feas_t)), n_wrong_verdict=int(wrong.sum()),
               n_cert=int(cert.sum()), verdict_acc_cert=float(np.mean(feas_p[cert] == feas_t[cert])) if cert.any() else None,
               verdict_acc_all=float(np.mean(feas_p == feas_t))),
          open("../results/fig7_stats.json", "w"), indent=1)
print(open("../results/fig7_stats.json").read())
