"""Fig. 3: behaviour of the reference model (RM)."""
import numpy as np, json
from fig_style import plt, panel, COL
import rm

M = json.load(open("../results/map.json"))
I = M["illus"]
s = np.array(I["s"]); t0 = I["t0"]; Sf = np.array(I["Sf"])
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9))
plt.subplots_adjust(hspace=0.48, wspace=0.30)

ax = axs[0, 0]
cols = ["#7BAEDC", "#1E6BB8", "#0B3C73"]
for k in ["0", "1", "2"]:
    dlt, t, T, eps = I["ends"][k]
    ax.plot(s, np.array(t), color=cols[int(k)], lw=1.0, label=f"after pass {int(k)+1}")
ax.plot(s, t0 + Sf, color=COL["MLP"], lw=0.9, ls="--", label=r"final envelope $t_0+\bar{S}(s)$")
ax.set_xlabel("axial position $s$ [mm]"); ax.set_ylabel("wall thickness $t$ [mm]")
ax.set_ylim(1.4, 4.8)
ax.legend(ncol=2, loc="upper center", fontsize=6.8, columnspacing=1.0, handlelength=1.6)
panel(ax, "(a)")

ax = axs[0, 1]
eps = np.array(I["eps"]); Dd = np.array(I["Dfield"]); T = np.array(I["ends"]["2"][2])
ax.plot(s, eps, color=COL["PCS"], lw=1.0, label=r"$\bar\varepsilon_p$")
ax.plot(s, Dd, color=COL["ENS"], lw=1.0, label=r"damage $D$")
ax.set_xlabel("axial position $s$ [mm]"); ax.set_ylabel(r"$\bar\varepsilon_p$, $D$ [-]")
for xx in I["teeth"]:
    ax.axvline(xx, color="#d5dbe3", lw=0.6, zorder=0)
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.plot(s, T, color="#8e6c8a", lw=0.9, ls=":", label=r"$T$ (end of pass 3)")
ax2.set_ylabel(r"temperature $T$ [$^\circ$C]", color="#8e6c8a")
ax2.tick_params(axis="y", colors="#8e6c8a")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.6, ncol=3, columnspacing=0.8, handlelength=1.5)
ax.set_ylim(0, max(eps.max(), Dd.max()) * 1.6)
ax2.set_ylim(T.min() - 2, T.min() + (T.max() - T.min()) * 1.6 + 2)
panel(ax, "(b)")

ax = axs[1, 0]
names = list(M["designs"].keys())
cs = ["#1F8A5B", "#1E6BB8", "#B0413E"]
xs = np.arange(1, 7)
for nm, c in zip(names, cs):
    import re
    ff, rr = re.findall(r"[0-9.]+", nm)[:2]
    ax.plot(xs, M["designs"][nm]["rib"], "-o", color=c, ms=3, lw=1.0, label=rf"{nm[0]}: $f$={ff} mm/rev, $r_R$={rr} mm")
ax.set_xlabel("rib index $j$ (clamped end $\\rightarrow$ free end)")
ax.set_ylabel(r"final rib filling $h_j/H^\star$ [-]")
ax.set_xticks(xs)
ax.legend(fontsize=6.6, loc="lower left")
panel(ax, "(c)")

ax = axs[1, 1]
w = 0.26
for i, (nm, c) in enumerate(zip(names, cs)):
    F = M["designs"][nm]["F"]; E = M["designs"][nm]["E"]
    ax.bar(np.arange(3) + (i - 1) * w, F, width=w, color=c, alpha=0.85, label=nm.split(" ")[0])
ax.set_xticks(range(3)); ax.set_xticklabels(["pass 1", "pass 2", "pass 3"])
ax.set_ylabel("peak radial force $F_k$ [kN]")
ax3 = ax.twinx(); ax3.spines["right"].set_visible(True)
for i, (nm, c) in enumerate(zip(names, cs)):
    ax3.plot(np.arange(3) + (i - 1) * w, M["designs"][nm]["E"], "k^", ms=3.5, mfc=c, mec="k", mew=0.4)
ax3.set_ylabel(r"cumulative escape $E_k$ [mm$^2$] ($\blacktriangle$)")
ax.legend(fontsize=6.6, loc="upper left", title="design", title_fontsize=6.6)
panel(ax, "(d)")
fig.savefig("../figs/fig3_rm.pdf"); fig.savefig("../figs/fig3_rm.png", dpi=200)
print("ok")
