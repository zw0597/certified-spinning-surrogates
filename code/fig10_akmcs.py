"""Fig. 10: reliability analysis -- AK-MCS versus certify-or-simulate MCS."""
import numpy as np, json
from fig_style import plt, panel, COL
from matplotlib.lines import Line2D

import os
R = {d: json.load(open(f"../results/akmcs_{d}.json")) for d in ["R1", "R2"]}
for d in R:
    for extra in sorted(__import__("glob").glob(f"../results/akmcs_{d}_s*.json")):
        R[d]["runs"] += [r for r in json.load(open(extra))["runs"] if r["seed"] not in [x["seed"] for x in R[d]["runs"] if x["method"] == r["method"]]]
    if os.path.exists(f"../results/akmcs_local_{d}.json"):
        R[d]["runs"] += json.load(open(f"../results/akmcs_local_{d}.json"))["runs"]
METH = [("AK-MCS", "AK-MCS (local Kriging)", "#B0413E", "-"), ("AK-MCS-G", "AK-MCS-G (global GP)", COL["GPR"], "--"),
        ("CoS-LCC", "CoS-MCS, global model (ours)", "#0E5C3A", "--"), ("CoS-LCC-L", "CoS-MCS, local model (ours)", "#1F8A5B", "-")]
fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
plt.subplots_adjust(wspace=0.40, top=0.74, bottom=0.18)
for ax, d, pl in zip(axs[:2], ["R1", "R2"], "ab"):
    ref = R[d]["pf_ref"]
    for m, lab, c, ls in METH:
        for r in [x for x in R[d]["runs"] if x["method"] == m]:
            tr = np.array(r["traj"])
            calls = tr[:, 0]
            ax.plot(calls, tr[:, 1], ls, color=c, lw=0.9, alpha=0.85)
            ax.plot(calls[-1], tr[-1, 1], "o", color=c, ms=3.2, mec="k", mew=0.3)
    ax.axhline(ref, color="k", lw=0.8, ls=":")
    ax.set_xlabel("task-specific simulations")
    ax.set_ylabel(r"estimated $P_f$")
    ax.set_title(f"design {d}: $P_f$ = {ref:.4f}", fontsize=7.5, loc="right")
    ax.set_ylim((0.04, 0.08) if d == "R1" else (ref - 0.03, ref + 0.05))
    panel(ax, f"({pl})", x=-0.3)
ax = axs[2]
mk = {"R1": "o", "R2": "s"}
for m, lab, c, ls in METH:
    for d in ["R1", "R2"]:
        rr = [x for x in R[d]["runs"] if x["method"] == m]
        ax.scatter([x["calls"] for x in rr], [x["mis"] for x in rr], marker=mk[d], s=18, color=c, edgecolor="k", lw=0.3, zorder=3)
ax.set_xlabel("simulations at stop")
ax.set_ylabel("misclassified samples")
panel(ax, "(c)", x=-0.3)
hs = [Line2D([], [], color=c, ls=ls, lw=1.0, label=lab) for m, lab, c, ls in METH]
hs += [Line2D([], [], color="k", ls=":", lw=0.8, label=r"reference $P_f$ (RM)"),
       Line2D([], [], marker="o", ls="", color="#888", mec="k", mew=0.3, ms=4, label="design R1"),
       Line2D([], [], marker="s", ls="", color="#888", mec="k", mew=0.3, ms=4, label="design R2")]
fig.legend(handles=hs, loc="upper center", ncol=4, fontsize=6.4, bbox_to_anchor=(0.5, 1.0), columnspacing=0.9, handlelength=1.8)
fig.savefig("../figs/fig10_akmcs.pdf"); fig.savefig("../figs/fig10_akmcs.png", dpi=200)
print("ok")
