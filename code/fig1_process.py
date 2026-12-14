"""Fig. 1: process schematic (axial section), roller geometry, and pass schedule."""
import numpy as np
from fig_style import plt, mpl, panel, COL
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Arc
import rm

th = np.array([0.12, 800, 0.5, 0.42, 0.30, 2.9, 0.12, 620, 0.19])
rho = rm.roller_height(th[2])
Sf, Sc, Hs, dfin = rm.envelope(th[2])
t0 = th[5]

fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.35, 1.0], hspace=0.22, wspace=0.28)

# ---------------- (a) axial section at an intermediate infeed
ax = fig.add_subplot(gs[0, :])
delta = 0.75 * dfin
r = rm.simulate(th, return_history=True)
hist = r["history"]
# choose state closest to delta
k = np.argmin([abs(h[1] - delta) for h in hist]); dlt, tcur = hist[k][1], hist[k][2]
s = rm.S
ax.add_patch(Rectangle((0, -1.6), rm.L_WALL, 1.6, facecolor="#dfe3e8", edgecolor="#6b7685", hatch="////", lw=0.6))
ax.text(rm.L_WALL * 0.5, -0.8, "rigid mandrel", ha="center", va="center", fontsize=8, color="#3f4a5a",
        bbox=dict(facecolor="#dfe3e8", edgecolor="none", pad=1.0))
ax.fill_between(s, 0, tcur, color="#f4c9a6", lw=0)
ax.plot(s, tcur, color=COL["MLP"], lw=1.1)
ax.plot([0, 0], [0, tcur[0]], color=COL["MLP"], lw=1.1)
# roller at current infeed (surface = t0 - dlt + rho)
roll = t0 - dlt + rho
top = t0 + 2.6
ax.fill_between(s, roll, top, color="#d7e5f4", lw=0)
ax.plot(s, roll, color=COL["PCS"], lw=1.1)
ax.text(rm.L_WALL * 0.62, top - 0.35, "profiled roller ($N_T=7$ teeth)", color=COL["PCS"], fontsize=8, ha="center", va="top")
# clamped left end and free right end
ax.add_patch(Rectangle((-1.4, 0), 1.4, top, facecolor="#e2e7ee", edgecolor="#6b7685", lw=0.6))
ax.text(-0.7, top * 0.5, "clamp", rotation=90, ha="center", va="center", fontsize=7.5)
ax.annotate("", xy=(rm.L_WALL + 1.6, t0 * 0.5), xytext=(rm.L_WALL + 0.1, t0 * 0.5),
            arrowprops=dict(arrowstyle="-|>", color=COL["MLP"], lw=1.0))
ax.text(rm.L_WALL + 1.35, t0 * 0.5 + 0.25, "free end\n(escape $E$)", ha="center", va="bottom", fontsize=7.5, color=COL["MLP"])
# infeed arrow
ax.annotate("", xy=(rm.TEETH[3], top + 0.05), xytext=(rm.TEETH[3], top + 0.95),
            arrowprops=dict(arrowstyle="-|>", color=COL["PCS"], lw=1.2))
ax.text(rm.TEETH[3] + 0.3, top + 0.55, r"radial infeed $f$ per rev., depth $\delta$", fontsize=8, color=COL["PCS"], va="center")
# rotation axis (below)
ax.plot([-1.4, rm.L_WALL + 1.8], [-1.85, -1.85], color="#3f4a5a", lw=0.8, ls=(0, (8, 2, 2, 2)))
ax.text(rm.L_WALL + 1.85, -1.85, r"axis, $n$ [rpm]", fontsize=7.5, va="center", ha="left")
# labels
ax.text(rm.TEETH[1] + 0.15, 0.55, "wall $t(s)$", fontsize=8, color="#7a3b10")
ax.annotate(r"rib cavity $j$", xy=(0.5 * (rm.TEETH[4] + rm.TEETH[5]), t0 + 0.55), xytext=(0.5 * (rm.TEETH[4] + rm.TEETH[5]) + 2.6, top - 0.95),
            fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.6, color="#3f4a5a"))
# dimensions: pitch p
y0 = top + 0.15
ax.annotate("", xy=(rm.TEETH[0], y0), xytext=(rm.TEETH[1], y0), arrowprops=dict(arrowstyle="<->", lw=0.7))
ax.text(0.5 * (rm.TEETH[0] + rm.TEETH[1]), y0 + 0.12, "$p$", ha="center", fontsize=8)
ax.set_xlim(-1.6, rm.L_WALL + 4.6); ax.set_ylim(-2.1, top + 1.2)
ax.set_aspect("equal"); ax.axis("off")
panel(ax, "(a)", x=-0.01, y=0.98)

# ---------------- (b) roller tooth geometry
ax = fig.add_subplot(gs[1, 0])
sl = (s > rm.TEETH[2] - 2.2) & (s < rm.TEETH[3] + 2.2)
ss = s[sl] - rm.TEETH[2]
ax.fill_between(ss, -dfin + rho[sl], 2.3, color="#d7e5f4", lw=0)
ax.plot(ss, -dfin + rho[sl], color=COL["PCS"], lw=1.2, label=r"final roller envelope $\bar{S}(s)=\rho(s)-\delta_f$")
ax.axhline(0, color="#6b7685", lw=0.8, ls="--")
ax.text(ss.max() - 0.05, 0.07, "original surface", ha="right", fontsize=7.2, color="#6b7685")
tfin = r["t_fine"][sl] - t0
ax.fill_between(ss, -1.2, tfin, color="#f4c9a6", alpha=0.85, lw=0)
ax.plot(ss, tfin, color=COL["MLP"], lw=1.0, label="formed surface (RM)")
# annotate depth, H*, beta, rR
ax.annotate("", xy=(0, 0), xytext=(0, -dfin), arrowprops=dict(arrowstyle="<->", lw=0.7))
ax.text(0.08, -dfin * 0.55, r"$\delta_f$", fontsize=8)
xc = 0.5 * rm.P_PITCH
ax.annotate("", xy=(xc, 0), xytext=(xc, Hs), arrowprops=dict(arrowstyle="<->", lw=0.7))
ax.text(xc + 0.08, Hs * 0.45, r"$H^\star$", fontsize=8)
ax.set_xlim(-2.1, rm.P_PITCH + 2.1); ax.set_ylim(-1.2, 2.3)
ax.set_xlabel("$s - s_j$ [mm]"); ax.set_ylabel("surface height $z$ [mm]")
ax.legend(loc="upper right", fontsize=6.8, handlelength=1.6, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
panel(ax, "(b)", x=-0.2)

# ---------------- (c) pass schedule (infeed depth vs. spindle revolutions)
ax = fig.add_subplot(gs[1, 1])
alphas = [th[3], th[4], 1 - th[3] - th[4]]
cum = np.concatenate([[0], np.cumsum(alphas) * dfin])
f = th[0]
revs = cum / f
cols = ["#7BAEDC", "#1E6BB8", "#0B3C73"]
for kk in range(3):
    ax.plot(revs[kk:kk + 2], cum[kk:kk + 2], color=cols[kk], lw=2.0)
    ax.plot(revs[kk + 1], cum[kk + 1], "o", ms=3.5, color=cols[kk])
    ax.axhline(cum[kk + 1], color="#9aa5b4", lw=0.6, ls=":")
    ax.text(revs[kk + 1] - 0.3, cum[kk + 1] + 0.02, [r"$\delta_1=\varphi_1\delta_f$", r"$\delta_2=(\varphi_1+\varphi_2)\delta_f$", r"$\delta_3=\delta_f$"][kk], fontsize=7, va="bottom", ha="right")
    ax.text(0.5 * (revs[kk] + revs[kk + 1]) + 0.35, 0.5 * (cum[kk] + cum[kk + 1]) - 0.06, f"pass {kk+1}",
            fontsize=7, ha="left", va="top", color=cols[kk])
ax.set_xlabel("cumulative spindle revolutions [-]")
ax.set_ylabel(r"infeed depth $\delta$ [mm]")
ax.set_ylim(0, dfin * 1.12); ax.set_xlim(0, revs[-1] * 1.32)
ax.text(0.97, 0.04, rf"$f$ = {f:.2f} mm/rev" "\n" rf"$\varphi$ = ({alphas[0]:.2f}, {alphas[1]:.2f}, {alphas[2]:.2f})",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color="#3f4a5a")
panel(ax, "(c)", x=-0.2)
fig.savefig("../figs/fig1_process.pdf"); fig.savefig("../figs/fig1_process.png", dpi=200)
print("ok", dfin, Hs)
