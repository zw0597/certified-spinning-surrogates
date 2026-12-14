"""Fig. 9: Sobol indices (RM vs surrogate)."""
import numpy as np, json
from fig_style import plt, panel, COL
import rm

R = json.load(open("../results/sobol.json"))
Q = [("eta3", r"filling $\eta_3$"), ("D3", r"damage $D_3$"), ("Fmax", r"force $F_{\max}$"), ("t_form", r"forming time $t_{\mathrm{form}}$")]
lab = [r"$f$", r"$n$", r"$r_R$", r"$\varphi_1$", r"$\varphi_2$", r"$t_0$", r"$\mu$", r"$K$", r"$m$"]
fig, axs = plt.subplots(1, 4, figsize=(7.3, 2.3), sharey=True)
plt.subplots_adjust(wspace=0.16)
y = np.arange(9)
for ax, (q, ql), pl in zip(axs, Q, "abcd"):
    st_rm = np.array(R["rm"][q]["ST"]); ci = np.array(R["rm"][q]["ST_ci"])
    st_su = np.array(R["surrogate"][q]["ST"])
    s1_rm = np.array(R["rm"][q]["S1"])
    ax.barh(y + 0.18, st_rm, height=0.34, color="#1A2433", xerr=ci, error_kw=dict(lw=0.6, capsize=1.5), label=r"$S_T$ (RM)")
    ax.barh(y - 0.18, st_su, height=0.34, color=COL["PCGPR"], alpha=0.65, label=r"$S_T$ (PC-GPR)")
    ax.set_title(f"({pl}) " + ql, fontsize=8.5, loc="left")
    ax.set_xlim(0, 0.85); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Sobol index")
axs[0].set_yticks(y); axs[0].set_yticklabels(lab); axs[0].invert_yaxis()
axs[0].legend(fontsize=6.3, loc="lower right")
fig.savefig("../figs/fig9_sobol.pdf"); fig.savefig("../figs/fig9_sobol.png", dpi=200)
print("ok")
