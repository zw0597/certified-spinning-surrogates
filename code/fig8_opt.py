"""Fig. 8: process design results."""
import numpy as np, json
from fig_style import plt, panel, COL
from matplotlib.lines import Line2D

R = json.load(open("../results/opt.json"))
METH = [("HF-NSGA-II", "HF-only NSGA-II", "#1A2433", "s"), ("SUR-NSGA-II", "surrogate-only NSGA-II", COL["MLP"], "D"),
        ("CoS-SC", "CoS + split conformal", COL["SC"], "^"), ("CoS-LCC-WQ", "CoS + LCC (ours)", "#0E5C3A", "o")]
D_LIM, F_LIM = 0.30, 130.0
TICK = ["HF-only", "SUR-only", "CoS-SC", "CoS-LCC"]
fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.75), gridspec_kw=dict(width_ratios=[1.45, 1, 1]))
plt.subplots_adjust(wspace=0.42, top=0.80, bottom=0.2)
ax = axs[0]
n_inf = 0
for m, lab, c, mk in METH:
    r = [x for x in R if x["method"] == m and x["seed"] == 0][0]
    Rr = np.array(r["R"])
    feas = (Rr[:, 1] <= D_LIM) & (Rr[:, 2] <= F_LIM)
    tf, und = Rr[:, 3], 1 - Rr[:, 0]
    ax.scatter(tf[feas], und[feas], s=13, marker=mk, color=c, lw=0.3, edgecolor="k", zorder=3 if m.startswith("CoS-L") else 2,
               alpha=0.9)
    if (~feas).any():
        n_inf += int((~feas).sum())
        ax.scatter(tf[~feas], und[~feas], s=30, marker="o", facecolor="none", edgecolor="#D62728", lw=0.9, zorder=4)
ax.set_xscale("log"); ax.set_yscale("log")
ax.axvline(2.0, color="#9aa5b4", lw=0.6, ls=":"); ax.axhline(0.06, color="#9aa5b4", lw=0.6, ls=":")
ax.set_xlabel(r"forming time $t_{\mathrm{form}}$ [s]"); ax.set_ylabel(r"underfill $1-\eta_3$ [-]")
from matplotlib.ticker import FuncFormatter, NullFormatter
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.3, 0.5, 1, 2, 4])
ax.set_yticks([0.002, 0.005, 0.01, 0.02, 0.05]); ax.yaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
hs = [Line2D([], [], marker=mk, ls="", color=c, mec="k", mew=0.3, ms=4.2, label=lab) for m, lab, c, mk in METH]
hs.append(Line2D([], [], marker="o", ls="", mfc="none", mec="#D62728", mew=0.9, ms=5.5, label="infeasible when re-simulated"))
fig.legend(handles=hs, loc="upper center", ncol=5, fontsize=6.4, bbox_to_anchor=(0.5, 1.0), columnspacing=0.9, handletextpad=0.3)
panel(ax, "(a)", x=-0.2)


def agg(m, k):
    v = [x[k] for x in R if x["method"] == m]
    return np.mean(v), np.std(v)


ax = axs[1]
xs = np.arange(len(METH))
mu = [agg(m, "hf_calls")[0] for m, *_ in METH]; sd = [agg(m, "hf_calls")[1] for m, *_ in METH]
ax.bar(xs, mu, yerr=sd, color=[c for _, _, c, _ in METH], capsize=2, width=0.62, error_kw=dict(lw=0.7))
ax.set_ylabel("HF simulations per run")
ax.set_ylim(0, 1900)
ax.set_xticks(xs); ax.set_xticklabels(TICK, fontsize=6.6, rotation=20)
for i, v in enumerate(mu):
    ax.text(i, v + sd[i] + 40, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6)
panel(ax, "(b)", x=-0.36)
ax = axs[2]
hv = [agg(m, "hv") for m, *_ in METH]; fr = [agg(m, "feas_rate") for m, *_ in METH]
ax.bar(xs - 0.18, [h[0] for h in hv], yerr=[h[1] for h in hv], width=0.36, color="#7A9CC6", capsize=2, label="true hypervolume",
       error_kw=dict(lw=0.7))
ax.bar(xs + 0.18, [f[0] for f in fr], yerr=[f[1] for f in fr], width=0.36, color="#9ed3b6", capsize=2, label="feasible fraction",
       error_kw=dict(lw=0.7))
ax.set_xticks(xs); ax.set_xticklabels(TICK, fontsize=6.6, rotation=20)
ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(fontsize=5.9, loc="upper center", ncol=2, columnspacing=0.5, handlelength=0.9, handletextpad=0.3, borderaxespad=0.2)
panel(ax, "(c)", x=-0.3)
fig.savefig("../figs/fig8_opt.pdf"); fig.savefig("../figs/fig8_opt.png", dpi=200)
print("ok", n_inf)
