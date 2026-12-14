"""Fig. 4: learning curves (ID solid, OOD dashed)."""
import numpy as np, json
from fig_style import plt, panel, COL

import res_io
R = res_io.load_acc()
MODELS = [("MLP", COL["MLP"], "MLP"), ("MLP-soft", COL["SOFT"], "MLP + soft penalties"),
          ("PCS", COL["PCS"], "PCS-Net (ours)"), ("POD-GBDT", COL["GBDT"], "POD-GBDT"),
          ("POD-GPR", COL["GPR"], "POD-GPR"), ("POD-GPR+Proj", COL["PCGPR"], "PC-GPR (ours)")]
SIZES = [32, 64, 128, 256, 512]
METRICS = [("t_rmse_um", r"field RMSE [$\mu$m]", 1.0), ("eta3_mae", r"MAE of $\eta_3$ [$\times10^{-3}$]", 1e3),
           ("D3_mae", r"MAE of $D_3$ [$\times10^{-2}$]", 1e2), ("Fmax_mae", r"MAE of $F_{\max}$ [kN]", 1.0)]
from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator


def stat(model, n, split, key, sc=1.0):
    v = [sc * r[split][key] for r in R if r["model"] == model and r["n"] == n]
    return (np.mean(v), np.std(v)) if v else (np.nan, np.nan)


fig, axs = plt.subplots(1, 4, figsize=(7.3, 2.45))
plt.subplots_adjust(wspace=0.38)
for ax, (key, lab, sc), pl in zip(axs, METRICS, "abcd"):
    for m, c, name in MODELS:
        for split, ls in [("id", "-"), ("ood", "--")]:
            mu = np.array([stat(m, n, split, key, sc)[0] for n in SIZES])
            sd = np.array([stat(m, n, split, key, sc)[1] for n in SIZES])
            if np.all(np.isnan(mu)):
                continue
            ax.plot(SIZES, mu, ls, color=c, lw=1.1, marker="o" if split == "id" else None, ms=2.6,
                    label=name if split == "id" else None)
            if split == "id":
                ax.fill_between(SIZES, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES])
    ax.set_xlabel("training size $N$"); ax.set_ylabel(lab)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    panel(ax, f"({pl})", x=-0.28)
h, l = axs[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h += [Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")]
l += ["ID test", "OOD test"]
fig.legend(h, l, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.10), fontsize=6.8, columnspacing=1.0, handlelength=1.8)
fig.savefig("../figs/fig4_learning.pdf"); fig.savefig("../figs/fig4_learning.png", dpi=200)
print("ok")
