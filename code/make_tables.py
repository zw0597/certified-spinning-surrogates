"""Generate LaTeX tables and number macros (tex/nums.tex) from the result files.
Every number quoted in the manuscript is produced here, so text, tables and figures stay consistent."""
import json, os, numpy as np
import res_io

RES = "../results"
TEX = "../tex"
N = {}          # macro name -> string


def mac(name, val):
    assert name.isalpha(), name
    N[name] = val


def ms(v, d=2):
    return f"{np.mean(v):.{d}f}" + r"\,$\pm$\," + f"{np.std(v):.{d}f}"


# ---------------------------------------------------------------- accuracy (n = 128)
A = res_io.load_acc()
ROWS = [("MLP", "MLP"), ("MLP+Proj", r"MLP + $\Pi_{\bm\theta}$"), ("MLP-soft", "MLP + soft penalties"),
        ("PCS", r"PCS-Net (ours)"), ("DeepEns", "Deep ensemble (5)"), ("DeepEns+Proj", r"Deep ensemble + $\Pi_{\bm\theta}$"),
        ("POD-GBDT", "POD--GBDT"), ("POD-GBDT+Proj", r"POD--GBDT + $\Pi_{\bm\theta}$"), ("POD-GPR", "POD--GPR"),
        ("POD-GPR+Proj", r"PC-GPR (ours)")]


def sel(model, n):
    return [r for r in A if r["model"] == model and r["n"] == n]


def g(rr, split, key, sc=1.0):
    return [sc * r[split][key] for r in rr]


lines = []
for key, name in ROWS:
    rr = sel(key, 128)
    lines.append(" & ".join([name, ms(g(rr, "id", "t_rmse_um")), ms(g(rr, "ood", "t_rmse_um")), ms(g(rr, "id", "t_sup_um"), 1),
                             ms(g(rr, "id", "eta3_mae", 1e3)), ms(g(rr, "id", "D3_mae", 1e2)), ms(g(rr, "id", "Fmax_mae")),
                             ms(g(rr, "id", "E3_mae", 1e3), 1), f"{np.mean([r['t_train'] for r in rr]):.1f}"]) + r" \\")
    if key in ("MLP-soft", "DeepEns+Proj", "POD-GBDT+Proj"):
        lines.append(r"\addlinespace[2pt]")
tab = r"""\begin{table}[t]
\centering
\caption{Prediction accuracy with $N=128$ training simulations (mean\,$\pm$\,standard deviation over five random training subsets). Field RMSE and mean sup-norm error of the thickness field in \si{\micro\metre}; mean absolute errors (MAE) of the scalar quantities on the ID test set; training wall-clock time on two CPU cores.}
\label{tab:acc}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Thickness field [\si{\micro\metre}]} & \multicolumn{4}{c}{MAE, ID test} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
Model & RMSE (ID) & RMSE (OOD) & sup (ID) & $\eta_3$ [$10^{-3}$] & $D_3$ [$10^{-2}$] & $F_{\max}$ [kN] & $E_3$ [$10^{-3}$mm$^2$] & $t_{\mathrm{train}}$ [s]\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
open(f"{TEX}/tab_acc.tex", "w").write(tab)

# numbers for text
def mean(model, n, split, key, sc=1.0):
    return float(np.mean(g(sel(model, n), split, key, sc)))


for tag, model in [("mlp", "MLP"), ("mlpproj", "MLP+Proj"), ("soft", "MLP-soft"), ("pcs", "PCS"), ("ens", "DeepEns"),
                   ("ensproj", "DeepEns+Proj"), ("gbdt", "POD-GBDT"), ("gbdtproj", "POD-GBDT+Proj"), ("gpr", "POD-GPR"),
                   ("pcgpr", "POD-GPR+Proj")]:
    T = tag
    mac(f"N{T}T", f"{mean(model, 128, 'id', 't_rmse_um'):.2f}")
    mac(f"N{T}To", f"{mean(model, 128, 'ood', 't_rmse_um'):.2f}")
    mac(f"N{T}Ts", f"{mean(model, 128, 'id', 't_sup_um'):.1f}")
    for nn, nm in [(32, "a"), (512, "b")]:
        mac(f"N{T}T{nm}", f"{mean(model, nn, 'id', 't_rmse_um'):.2f}")
        mac(f"N{T}To{nm}", f"{mean(model, nn, 'ood', 't_rmse_um'):.2f}")
    mac(f"N{T}eta", f"{mean(model, 128, 'id', 'eta3_mae', 1e3):.2f}")
    mac(f"N{T}D", f"{mean(model, 128, 'id', 'D3_mae', 1e2):.2f}")
    mac(f"N{T}F", f"{mean(model, 128, 'id', 'Fmax_mae'):.2f}")
    mac(f"N{T}Fo", f"{mean(model, 128, 'ood', 'Fmax_mae'):.2f}")
    mac(f"N{T}E", f"{mean(model, 128, 'id', 'E3_mae', 1e3):.1f}")
    mac(f"N{T}etab", f"{mean(model, 512, 'id', 'eta3_mae', 1e3):.2f}")
    mac(f"N{T}time", f"{np.mean([r['t_train'] for r in sel(model, 128)]):.1f}")
    mac(f"N{T}timeb", f"{np.mean([r['t_train'] for r in sel(model, 512)]):.1f}")
# relative reductions by projection
for a, b, nm in [("MLP", "MLP+Proj", "mlp"), ("DeepEns", "DeepEns+Proj", "ens"), ("POD-GBDT", "POD-GBDT+Proj", "gbdt"),
                 ("POD-GPR", "POD-GPR+Proj", "gpr")]:
    for split, s2 in [("id", ""), ("ood", "o")]:
        red = [100 * (1 - mean(b, n, split, "t_rmse_um") / mean(a, n, split, "t_rmse_um")) for n in [32, 64, 128, 256, 512]]
        mac(f"Nred{nm}{s2}lo", f"{min(red):.0f}"); mac(f"Nred{nm}{s2}hi", f"{max(red):.0f}")
        mac(f"Nred{nm}{s2}", f"{100 * (1 - mean(b, 128, split, 't_rmse_um') / mean(a, 128, split, 't_rmse_um')):.0f}")

# ---------------------------------------------------------------- physics violations (n = 128)
PROWS = [("MLP", "MLP"), ("MLP-soft", "MLP + soft penalties"), ("DeepEns", "Deep ensemble"), ("POD-GBDT", "POD--GBDT"),
         ("POD-GPR", "POD--GPR"), ("PCS", "PCS-Net (ours)"), ("POD-GPR+Proj", r"PC-GPR / any model $+\,\Pi_{\bm\theta}$ (ours)")]


def sci(v):
    if v < 1e-12:
        return r"$<10^{-12}$"
    if v < 1e-6:
        return r"$<10^{-6}$"
    e = int(np.floor(np.log10(v))); m = v / 10 ** e
    return rf"${m:.1f}\times10^{{{e}}}$"


pl = []
for key, name in PROWS:
    rr = sel(key, 128)
    def p(split, k):
        return float(np.mean([r[split][k] for r in rr]))
    pl.append(" & ".join([name, sci(p("phys_id", "vol_res_mean")), sci(p("phys_id", "vol_res_max")),
                          f"{100 * p('phys_id', 'contact_viol_frac'):.1f}", f"{100 * p('phys_id', 'mono_viol_frac'):.1f}",
                          f"{100 * p('phys_id', 'eta_gt1_frac'):.1f}",
                          sci(p("phys_ood", "vol_res_mean")), f"{100 * p('phys_ood', 'contact_viol_frac'):.1f}",
                          f"{100 * p('phys_ood', 'mono_viol_frac'):.1f}"]) + r" \\")
    if key == "POD-GPR":
        pl.append(r"\midrule")
tab = r"""\begin{table}[t]
\centering
\caption{Violation of the admissible set $\Kset$ with $N=128$ (averages over five training subsets). Volume residual $|\sum_i(\hat t_i-t_0)\Delta s+\hat E_3|/(t_0L)$ (mean and maximum over the test set); percentage of test cases with roller penetration larger than \SI{1}{\micro\metre}, with a non-monotone path quantity, and with $\hat\eta_k>1$. Residuals of PCS-Net are at the float32 round-off level and those of projected models at the float64 level.}
\label{tab:phys}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{5}{c}{ID test (1000 cases)} & \multicolumn{3}{c}{OOD test (500 cases)}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}
Model & vol.\ res.\ (mean) & vol.\ res.\ (max) & contact [\%] & monot.\ [\%] & $\hat\eta>1$ [\%] & vol.\ res.\ (mean) & contact [\%] & monot.\ [\%]\\
\midrule
""" + "\n".join(pl) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
open(f"{TEX}/tab_phys.tex", "w").write(tab)
for key, tag in [("MLP", "mlp"), ("MLP-soft", "soft"), ("POD-GPR", "gpr"), ("DeepEns", "ens"), ("POD-GBDT", "gbdt")]:
    rr = sel(key, 128)
    mac(f"Ncon{tag}", f"{100 * np.mean([r['phys_id']['contact_viol_frac'] for r in rr]):.1f}")
    mac(f"Nconood{tag}", f"{100 * np.mean([r['phys_ood']['contact_viol_frac'] for r in rr]):.1f}")
    mac(f"Nvol{tag}", sci(float(np.mean([r['phys_id']['vol_res_mean'] for r in rr]))))
    mac(f"Nvolood{tag}", sci(float(np.mean([r['phys_ood']['vol_res_mean'] for r in rr]))))
    mac(f"Nmono{tag}", f"{100 * np.mean([r['phys_id']['mono_viol_frac'] for r in rr]):.1f}")

# ---------------------------------------------------------------- ablation
AB = json.load(open(f"{RES}/ablation.json"))
ANAMES = [("PCS (full)", r"PCS-Net, full ($\lambda_J=10^{-3}$)"), ("w/o Jacobian reg.", r"\quad $\lambda_J=0$"),
          ("w/o Jac., w/o monotone heads", r"\quad $\lambda_J=0$, no monotone heads"),
          ("w/o Jac., w/o envelope head", r"\quad $\lambda_J=0$, no envelope head"),
          ("w/o Jac., w/o both heads", r"\quad $\lambda_J=0$, no hard heads")]
al = []
for n in [64, 128]:
    al.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{$N={n}$}}}}\\")
    for key, name in ANAMES:
        rr = [a for a in AB if a["name"] == key and a["n"] == n]
        al.append(" & ".join([name, ms([r["id"]["t_rmse_um"] for r in rr]), ms([r["ood"]["t_rmse_um"] for r in rr]),
                              ms([1e3 * r["id"]["eta3_mae"] for r in rr]), ms([1e2 * r["id"]["D3_mae"] for r in rr]),
                              ms([r["id"]["Fmax_mae"] for r in rr]),
                              f"{100 * np.mean([r['phys_id']['contact_viol_frac'] for r in rr]):.1f}",
                              f"{100 * np.mean([r['phys_id']['mono_viol_frac'] for r in rr]):.1f}"]) + r" \\")
        tag = {"PCS (full)": "full", "w/o Jacobian reg.": "nojac", "w/o Jac., w/o monotone heads": "nomono",
               "w/o Jac., w/o envelope head": "noenv", "w/o Jac., w/o both heads": "noboth"}[key]
        nn = "a" if n == 64 else "b"
        mac(f"Nab{tag}T{nn}", f"{np.mean([r['id']['t_rmse_um'] for r in rr]):.2f}")
        mac(f"Nab{tag}o{nn}", f"{np.mean([r['ood']['t_rmse_um'] for r in rr]):.2f}")
        mac(f"Nab{tag}eta{nn}", f"{np.mean([1e3 * r['id']['eta3_mae'] for r in rr]):.2f}")
        mac(f"Nab{tag}F{nn}", f"{np.mean([r['id']['Fmax_mae'] for r in rr]):.2f}")
        mac(f"Nab{tag}E{nn}", f"{np.mean([1e3 * r['id']['E3_mae'] for r in rr]):.1f}")
        mac(f"Nab{tag}con{nn}", f"{100 * np.mean([r['phys_id']['contact_viol_frac'] for r in rr]):.1f}")
    if n == 64:
        al.append(r"\addlinespace[3pt]")
tab = r"""\begin{table}[t]
\centering
\caption{Ablation of PCS-Net (mean\,$\pm$\,standard deviation over five training subsets). The rows below the full model remove, cumulatively, the Jacobian penalty and then the hard output heads; the last row is a plain network with the same trunk and loss.}
\label{tab:abl}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lccccccc@{}}
\toprule
Variant & RMSE ID [\si{\micro\metre}] & RMSE OOD [\si{\micro\metre}] & $\eta_3$ MAE [$10^{-3}$] & $D_3$ MAE [$10^{-2}$] & $F_{\max}$ MAE [kN] & contact [\%] & monot.\ [\%]\\
\midrule
""" + "\n".join(al) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
open(f"{TEX}/tab_abl.tex", "w").write(tab)

# ---------------------------------------------------------------- certification
CR = json.load(open(f"{RES}/cert_pcgpr_128.json"))
CR2 = json.load(open(f"{RES}/cert_pcgpr_64_256.json"))
Q = [("eta3", r"$\eta_3$"), ("D3", r"$D_3$"), ("Fmax", r"$F_{\max}$"), ("E3", r"$E_3$"), ("tsup", r"$\|\hat{\bm t}-\bm t\|_\infty$")]
CM = [("GP", r"GP, $\pm z_{1-\alpha/2}\sigma$"), ("DeepEns", r"Deep ens., $\pm z_{1-\alpha/2}\sigma$"), ("SC", "Split conformal (SC)"),
      ("NC-kNN", "NC, $k$NN distance"), ("NC-Ens", "NC, ensemble $\\sigma$"), ("NC-GP", "NC, GP $\\sigma$"),
      ("LCC-I", "LCC-I (isotropic, linear)"), ("LCC-W", r"LCC-W (weighted, linear)"), ("LCC-WQ", r"LCC (weighted, $\omega_\ell$; ours)")]


def cagg(Rs, q, m, k, a="0.1", n=None):
    v = [r["res"][q][a][m][k] for r in Rs if m in r["res"][q][a] and k in r["res"][q][a][m] and (n is None or r["n"] == n)]
    return float(np.mean(v)) if v else None


cl = []
for m, name in CM:
    cells = [name]
    for q, _ in Q:
        ci, co = cagg(CR, q, m, "cov_id"), cagg(CR, q, m, "cov_ood")
        if ci is None:
            cells += ["--", "--"]
            continue
        w = cagg(CR, q, m, "w_id_n") if q != "tsup" else 1000 * cagg(CR, q, m, "w_id")
        cells += [f"{ci:.2f}/{co:.2f}", f"{w:.3f}" if q != "tsup" else f"{w:.1f}"]
    cl.append(" & ".join(cells) + r" \\")
    if m == "NC-GP" and os.path.exists(f"{RES}/cert_lw_128.json"):
        # v7: locally weighted conformal prediction (exp_lw.py; same seeds, calibration and test sets)
        LW = json.load(open(f"{RES}/cert_lw_128.json"))
        for lm, lname in [("LW-CP", "LW-CP, residual model"), ("LW-CP-W", "LW-CP, weighted metric")]:
            cells = [lname]
            for q, _ in Q:
                ci = np.mean([r["res"][q][lm]["cov_id"] for r in LW]); co = np.mean([r["res"][q][lm]["cov_ood"] for r in LW])
                w = np.mean([r["res"][q][lm]["w_id_n"] for r in LW]) if q != "tsup" else 1000 * np.mean([r["res"][q][lm]["w_id"] for r in LW])
                cells += [f"{ci:.2f}/{co:.2f}", f"{w:.3f}" if q != "tsup" else f"{w:.1f}"]
            cl.append(" & ".join(cells) + r" \\")
    if m in ("DeepEns", "NC-GP"):
        cl.append(r"\addlinespace[2pt]")
tab = r"""\begin{table}[t]
\centering
\caption{Coverage and sharpness of error bounds at $\alpha=0.1$ for the PC-GPR surrogate with $N=128$ (mean over five training subsets; $N_c=256$ calibration points, 1000 ID and 500 OOD test points). ``Cov.'' is the empirical coverage on the ID/OOD test sets; ``width'' is the mean ID half-width divided by the ID standard deviation of the quantity, except for the field sup-norm error, for which the mean ID bound is given in \si{\micro\metre}. NC: normalised conformal; LW-CP: locally weighted conformal prediction with a $k$NN model of cross-fitted residuals \\cite{lei2018}.}
\label{tab:cert}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lcccccccccc@{}}
\toprule
 & \multicolumn{2}{c}{""" + Q[0][1] + r"""} & \multicolumn{2}{c}{""" + Q[1][1] + r"""} & \multicolumn{2}{c}{""" + Q[2][1] + r"""} & \multicolumn{2}{c}{""" + Q[3][1] + r"""} & \multicolumn{2}{c}{""" + Q[4][1] + r"""}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Method & cov.\ ID/OOD & width & cov.\ ID/OOD & width & cov.\ ID/OOD & width & cov.\ ID/OOD & width & cov.\ ID/OOD & width [\si{\micro\metre}]\\
\midrule
""" + "\n".join(cl) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
open(f"{TEX}/tab_cert.tex", "w").write(tab)
for m, tag in [("SC", "sc"), ("NC-kNN", "knn"), ("NC-GP", "ncgp"), ("NC-Ens", "ncens"), ("DeepEns", "ens"), ("GP", "gp"),
               ("LCC-I", "lcci"), ("LCC-W", "lccw"), ("LCC-WQ", "lcc")]:
    for q, qt in [("eta3", "eta"), ("D3", "D"), ("Fmax", "F"), ("E3", "E"), ("tsup", "ts")]:
        for k, kt in [("cov_id", "ci"), ("cov_ood", "co")]:
            v = cagg(CR, q, m, k)
            if v is not None:
                mac(f"Nc{tag}{qt}{kt}", f"{v:.2f}")
                v5 = cagg(CR, q, m, k, a="0.05")
                mac(f"Nc{tag}{qt}{kt}five", f"{v5:.2f}")
        v = cagg(CR, q, m, "w_id_n" if q != "tsup" else "w_id")
        if v is not None:
            mac(f"Nc{tag}{qt}w", f"{v:.3f}" if q != "tsup" else f"{1000 * v:.1f}")
            vo = cagg(CR, q, m, "w_ood_n" if q != "tsup" else "w_ood")
            mac(f"Nc{tag}{qt}wo", f"{vo:.3f}" if q != "tsup" else f"{1000 * vo:.1f}")
    # ranges over scalar qois
    for k, kt in [("cov_ood", "co"), ("cov_id", "ci")]:
        vals = [cagg(CR, q, m, k) for q, _ in Q[:4]]
        vals = [v for v in vals if v is not None]
        if vals:
            mac(f"Nc{tag}{kt}lo", f"{min(vals):.2f}"); mac(f"Nc{tag}{kt}hi", f"{max(vals):.2f}")
# coverage over all ID across sizes for LCC
for n, nn in [(64, "a"), (256, "b")]:
    vals = [cagg(CR2, q, "LCC-WQ", "cov_id", n=n) for q, _ in Q]
    mac(f"Nclccci{nn}lo", f"{min(vals):.2f}"); mac(f"Nclccci{nn}hi", f"{max(vals):.2f}")
    vals = [cagg(CR2, q, "LCC-WQ", "cov_ood", n=n) for q, _ in Q]
    mac(f"Nclccco{nn}lo", f"{min(vals):.2f}"); mac(f"Nclccco{nn}hi", f"{max(vals):.2f}")
for a5, tg in [("0.05", "five"), ("0.1", "ten")]:
    vi = [cagg(CR, q, "LCC-WQ", "cov_id", a=a5) for q, _ in Q]
    vo = [cagg(CR, q, "LCC-WQ", "cov_ood", a=a5) for q, _ in Q]
    mac(f"Nclcc{tg}cilo", f"{min(vi):.2f}"); mac(f"Nclcc{tg}cihi", f"{max(vi):.2f}")
    mac(f"Nclcc{tg}colo", f"{min(vo):.2f}"); mac(f"Nclcc{tg}cohi", f"{max(vo):.2f}")
inc = [100 * (cagg(CR, q, "LCC-WQ", "w_id_n") / cagg(CR, q, "SC", "w_id_n") - 1) for q, _ in Q[:4]]
mac("Nwinclo", f"{min(inc):.0f}"); mac("Nwinchi", f"{max(inc):.0f}")
ratio = [cagg(CR, q, "NC-Ens", "w_id_n") / cagg(CR, q, "LCC-WQ", "w_id_n") for q, _ in Q[:4]]
mac("Nensratiolo", f"{min(ratio):.1f}"); mac("Nensratiohi", f"{max(ratio):.1f}")
allci = [cagg(CR, q, "LCC-WQ", "cov_id") for q, _ in Q] + [cagg(CR2, q, "LCC-WQ", "cov_id", n=n) for q, _ in Q for n in (64, 256)]
mac("Nclccallcilo", f"{min(allci):.2f}"); mac("Nclccallcihi", f"{max(allci):.2f}")
ells = [r["res"]["eta3"]["0.1"]["LCC-WQ"]["ell"] for r in CR]
mac("Nell", f"{np.mean(ells):.2f}")
W = np.mean([r["res"]["eta3"]["0.1"]["LCC-WQ"]["w"] for r in CR], axis=0)
for i, nm in enumerate(["f", "n", "rR", "aone", "atwo", "tzero", "mu", "K", "m"]):
    mac(f"Nw{nm}", f"{W[i]:.2f}")

# trust-region table
TM = [("SC", "SC"), ("NC-kNN", "NC, $k$NN"), ("NC-Ens", "NC, ens."), ("NC-GP", "NC, GP"), ("LCC-W", "LCC-W"), ("LCC-WQ", "LCC (ours)")]
EPS = dict(eta3=0.002, D3=0.010, Fmax=8.0, E3=0.006, tsup=0.006)
tl = []
for m, name in TM:
    cells = [name]
    for q, _ in Q:
        cf = cagg(CR, q, m, "cert_frac_id")
        if cf is None:
            cells += ["--", "--"]; continue
        cells += [f"{cagg(CR, q, m, 'cert_frac_id'):.2f}/{cagg(CR, q, m, 'cert_frac_ood'):.2f}",
                  f"{cagg(CR, q, m, 'false_cert_id'):.3f}/{cagg(CR, q, m, 'false_cert_ood'):.3f}"]
    tl.append(" & ".join(cells) + r" \\")
tab = r"""\begin{table}[t]
\centering
\caption{Certified trust regions at $\alpha=0.1$ (PC-GPR, $N=128$, mean over five training subsets). ``Cert.'' is the fraction of ID/OOD test points with $B(\bth)\le\varepsilon_q$; ``false'' is the fraction of certified points whose actual error exceeds $\varepsilon_q$. Tolerances: $\varepsilon_\eta=0.002$, $\varepsilon_D=0.010$, $\varepsilon_F=8$~kN, $\varepsilon_E=0.006$~mm$^2$ and \SI{6}{\micro\metre} for the field sup-norm error. For SC the bound is constant, so it certifies either all or no points.}
\label{tab:trust}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lcccccccccc@{}}
\toprule
 & \multicolumn{2}{c}{""" + Q[0][1] + r"""} & \multicolumn{2}{c}{""" + Q[1][1] + r"""} & \multicolumn{2}{c}{""" + Q[2][1] + r"""} & \multicolumn{2}{c}{""" + Q[3][1] + r"""} & \multicolumn{2}{c}{""" + Q[4][1] + r"""}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Method & cert. & false & cert. & false & cert. & false & cert. & false & cert. & false\\
\midrule
""" + "\n".join(tl) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
open(f"{TEX}/tab_trust.tex", "w").write(tab)
for m, tag in [("SC", "sc"), ("NC-kNN", "knn"), ("NC-GP", "ncgp"), ("LCC-W", "lccw"), ("LCC-WQ", "lcc"), ("NC-Ens", "ncens")]:
    fo = [cagg(CR, q, m, "false_cert_ood") for q, _ in Q]
    fo = [v for v in fo if v is not None]
    fi = [cagg(CR, q, m, "false_cert_id") for q, _ in Q]
    fi = [v for v in fi if v is not None]
    mac(f"Nfc{tag}olo", f"{min(fo):.3f}"); mac(f"Nfc{tag}ohi", f"{max(fo):.3f}")
    mac(f"Nfc{tag}ilo", f"{min(fi):.3f}"); mac(f"Nfc{tag}ihi", f"{max(fi):.3f}")
    cfi = [cagg(CR, q, m, "cert_frac_id") for q, _ in Q]
    cfi = [v for v in cfi if v is not None]
    mac(f"Ncf{tag}ilo", f"{min(cfi):.2f}"); mac(f"Ncf{tag}ihi", f"{max(cfi):.2f}")

# certificate with PCS-Net as base model
if os.path.exists(f"{RES}/cert_pcs_128.json"):
    CP = json.load(open(f"{RES}/cert_pcs_128.json"))
    for m, tag in [("LCC-WQ", "lcc"), ("SC", "sc"), ("NC-Ens", "ncens")]:
        for k, kt in [("cov_id", "ci"), ("cov_ood", "co")]:
            vals = [cagg(CP, q, m, k) for q, _ in Q]
            vals = [v for v in vals if v is not None]
            mac(f"Npcsb{tag}{kt}lo", f"{min(vals):.2f}"); mac(f"Npcsb{tag}{kt}hi", f"{max(vals):.2f}")

# ---------------------------------------------------------------- slice map
S7 = json.load(open(f"{RES}/fig7_stats.json"))
mac("Nmapcert", f"{100 * S7['cert_frac']:.1f}")
for k, t in [("eta3", "eta"), ("D3", "D"), ("Fmax", "F")]:
    mac(f"Nmapcert{t}", f"{100 * S7['cert_frac_each'][k]:.1f}")
    mac(f"Nmapfc{t}", f"{100 * S7['false_cert_each'][k]:.1f}")
mac("Nmapfeas", f"{100 * S7['frac_feasible']:.1f}")
mac("Nmapncert", f"{S7['n_cert']}")
mac("Nmapwrong", f"{S7['n_wrong_verdict']}")
mac("Nmapacc", f"{100 * S7['verdict_acc_cert']:.1f}")
mac("Nmapaccall", f"{100 * S7['verdict_acc_all']:.1f}")

# ---------------------------------------------------------------- fig5 stats
F5 = json.load(open(f"{RES}/fig5_stats.json"))
st = F5["stats"]
mac("NfiveMLPpen", f"{st['OOD_MLP']['max_pen_um']:.1f}")
mac("NfiveMLPo", f"{st['OOD_MLP']['rmse_um']:.1f}")
mac("NfivePCSo", f"{st['OOD_PCS']['rmse_um']:.1f}")
mac("NfiveGPRo", f"{st['OOD_POD-GPR']['rmse_um']:.2f}")
mac("NfiveGPRpen", f"{st['OOD_POD-GPR']['max_pen_um']:.2f}")
mac("NfivePCGPRo", f"{st['OOD_PC-GPR']['rmse_um']:.2f}")
mac("NfiveMLPi", f"{st['ID _MLP']['rmse_um']:.2f}")
mac("NfivePCSi", f"{st['ID _PCS']['rmse_um']:.2f}")
mac("NfivePCGPRi", f"{st['ID _PC-GPR']['rmse_um']:.2f}")
mac("NfiveGPRi", f"{st['ID _POD-GPR']['rmse_um']:.2f}")
mac("NfiveMLPpeni", f"{st['ID _MLP']['max_pen_um']:.1f}")

# ---------------------------------------------------------------- optimisation
if os.path.exists(f"{RES}/opt.json"):
    O = json.load(open(f"{RES}/opt.json"))
    OM = [("HF-NSGA-II", "NSGA-II on the HF model"), ("SUR-NSGA-II", "NSGA-II on PC-GPR (surrogate only)"),
          ("CoS-SC", "CoS with split conformal"), ("CoS-LCC-WQ", "CoS with LCC (ours)")]
    ol = []
    for m, name in OM:
        rr = [o for o in O if o["method"] == m]
        if not rr:
            continue
        cert = [o.get("cert_rate", np.nan) for o in rr]
        etaerr = [1e3 * o["eta_err"] for o in rr if "eta_err" in o]
        nfeas = [int(round(o["feas_rate"] * o["n_rep"])) for o in rr]
        ol.append(" & ".join([name, f"{np.mean([o['hf_calls'] for o in rr]):.0f}", ms([o["hv"] for o in rr], 3),
                              ms([o["feas_rate"] for o in rr], 2), f"{np.mean([o['n_rep'] for o in rr]):.1f}",
                              f"{np.mean(nfeas):.1f}",
                              "--" if np.all(np.isnan(cert)) else f"{np.nanmean(cert):.2f}",
                              "--" if not etaerr else f"{np.mean(etaerr):.2f}"]) + r" \\")
        tag = {"HF-NSGA-II": "hf", "SUR-NSGA-II": "sur", "CoS-SC": "cossc", "CoS-LCC-WQ": "coslcc"}[m]
        mac(f"Nopt{tag}calls", f"{np.mean([o['hf_calls'] for o in rr]):.0f}")
        mac(f"Nopt{tag}hv", f"{np.mean([o['hv'] for o in rr]):.3f}")
        mac(f"Nopt{tag}hvsd", f"{np.std([o['hv'] for o in rr]):.3f}")
        mac(f"Nopt{tag}feas", f"{np.mean([o['feas_rate'] for o in rr]):.2f}")
        mac(f"Nopt{tag}feaspct", f"{100 * np.mean([o['feas_rate'] for o in rr]):.0f}")
        mac(f"Nopt{tag}nrep", f"{np.mean([o['n_rep'] for o in rr]):.1f}")
        if not np.all(np.isnan(cert)):
            mac(f"Nopt{tag}cert", f"{np.nanmean(cert):.2f}")
            mac(f"Nopt{tag}certpct", f"{100 * np.nanmean(cert):.0f}")
        if etaerr:
            mac(f"Nopt{tag}etaerr", f"{np.mean(etaerr):.2f}")
    hf = [o for o in O if o["method"] == "HF-NSGA-II"]
    cl = [o for o in O if o["method"] == "CoS-LCC-WQ"]
    if hf and cl:
        mac("Noptcoslccpct", f"{100 * np.mean([o['hf_calls'] for o in cl]) / np.mean([o['hf_calls'] for o in hf]):.0f}")
        mac("Noptcoslcchvpct", f"{100 * np.mean([o['hv'] for o in cl]) / np.mean([o['hv'] for o in hf]):.0f}")
    tab = r"""\begin{table}[t]
\centering
\caption{Process design results (three NSGA-II seeds; population 40). HF calls: number of RM evaluations used by the method, including the initial training set of 128 simulations for the surrogate-based methods and the verification of non-certified final designs. HV: hypervolume of the truly feasible, truly non-dominated reported designs, normalised by the reference box $t_{\mathrm{form}}\le2$~s, $1-\eta_3\le0.06$. Feasible: fraction of reported designs that satisfy both constraints when re-evaluated with the RM. Max.\ $|\Delta\eta_3|$: largest error of the predicted $\eta_3$ over the reported designs.}
\label{tab:opt}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lccccccc@{}}
\toprule
Method & HF calls & HV & feasible & designs & feasible designs & certified & max.\ $|\Delta\eta_3|$ [$10^{-3}$]\\
\midrule
""" + "\n".join(ol) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
    open(f"{TEX}/tab_opt.tex", "w").write(tab)

# ---------------------------------------------------------------- sobol
if os.path.exists(f"{RES}/sobol.json"):
    SO = json.load(open(f"{RES}/sobol.json"))
    names = ["f", "n", "rR", "aone", "atwo", "tzero", "mu", "K", "m"]
    for q, qt in [("eta3", "eta"), ("D3", "D"), ("Fmax", "F"), ("t_form", "tf"), ("E3", "E")]:
        for src, st_ in [("rm", "rm"), ("surrogate", "sur")]:
            if q in SO[src]:
                for i, nm in enumerate(names):
                    mac(f"Ns{st_}{qt}{nm}", f"{SO[src][q]['ST'][i]:.2f}")
                    mac(f"Nsf{st_}{qt}{nm}", f"{SO[src][q]['S1'][i]:.2f}")
    mac("Nsobrmtime", f"{SO['rm_time'] / 60:.0f}")
    pm = max(max(SO["rm"][q]["ST"][3], SO["rm"][q]["ST"][4]) for q in ["eta3", "D3", "Fmax", "t_form"])
    mac("Nsobpassmax", f"{pm:.2f}")
    if "sur_time" in SO:
        mac("Nsobsurtime", f"{SO['sur_time']:.0f}")
    # max abs difference in ST between RM and surrogate
    for q, qt in [("eta3", "eta"), ("D3", "D"), ("Fmax", "F")]:
        d = np.max(np.abs(np.array(SO["rm"][q]["ST"]) - np.array(SO["surrogate"][q]["ST"])))
        mac(f"Nsobdiff{qt}", f"{d:.2f}")


# ---------------------------------------------------------------- reliability study (AK-MCS comparison)
if os.path.exists(f"{RES}/akmcs_R1.json") and os.path.exists(f"{RES}/akmcs_R2.json"):
    AKM = [("AK-MCS", "AK-MCS (local Kriging)"), ("AK-MCS-G", "AK-MCS-G (global GP)"), ("CoS-LCC", "CoS-MCS, global model (ours)"),
           ("CoS-LCC-L", "CoS-MCS, local model (ours)")]
    rows = []
    AKR = {}
    for d in ["R1", "R2"] + (["R3"] if os.path.exists(f"{RES}/akmcs_R3.json") else []):
        K = json.load(open(f"{RES}/akmcs_{d}.json"))
        import glob
        for extra in sorted(glob.glob(f"{RES}/akmcs_{d}_s*.json")) + sorted(glob.glob(f"{RES}/akmcs_{d}_[bc].json")):
            K["runs"] += [r for r in json.load(open(extra))["runs"] if r["seed"] not in [x["seed"] for x in K["runs"] if x["method"] == r["method"]]]
        if os.path.exists(f"{RES}/akmcs_local_{d}.json"):
            K["runs"] += json.load(open(f"{RES}/akmcs_local_{d}.json"))["runs"]
        ref = K["pf_ref"]
        dd = {"R1": "one", "R2": "two", "R3": "three"}[d]
        nmc = {"R1": "4000", "R2": "4000", "R3": "10^5"}[d]
        pff = ".5f" if d == "R3" else ".4f"
        mac(f"Nak{dd}pf", f"{ref:.4f}")
        mac(f"Nak{dd}pfD", f"{K['pf_ref_D']:.4f}"); mac(f"Nak{dd}pfF", f"{K['pf_ref_F']:.4f}")
        rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{Design {d}: reference $P_f={ref:{pff}}$ ($N_{{\mathrm{{MC}}}}={nmc}$)}}}}\\")
        for m, name in AKM:
            rr = [r for r in K["runs"] if r["method"] == m]
            if not rr:
                continue
            calls = [r["calls"] for r in rr]; pf = [r["pf"] for r in rr]; mis = [r["mis"] for r in rr]
            err = [100 * abs(p - ref) / ref for p in pf]
            stop = sum(r["stopped"] for r in rr)
            rows.append(" & ".join([r"\quad " + name, f"{np.mean(calls):.1f}", f"{min(calls)}--{max(calls)}",
                                    f"{np.mean(pf):{pff}}", f"{np.mean(err):.1f}", f"{np.mean(mis):.1f}", f"{stop}/{len(rr)}"]) + r" \\")
            tg = {"AK-MCS": "ak", "AK-MCS-G": "akg", "CoS-LCC": "cos", "CoS-LCC-L": "cosl"}[m] + dd
            mac(f"Nk{tg}calls", f"{np.mean(calls):.1f}"); mac(f"Nk{tg}callslo", f"{min(calls)}"); mac(f"Nk{tg}callshi", f"{max(calls)}")
            mac(f"Nk{tg}pf", f"{np.mean(pf):.4f}"); mac(f"Nk{tg}err", f"{np.mean(err):.1f}"); mac(f"Nk{tg}mis", f"{np.mean(mis):.1f}")
            mac(f"Nk{tg}mismax", f"{max(mis)}"); mac(f"Nk{tg}stop", f"{stop}")
        rows.append(r"\addlinespace[3pt]")
        AKR[d] = K["runs"]
    rows = rows[:-1]
    tab = r"""\begin{table}[t]
\centering
\caption{Reliability analysis of three nominal designs under process and material scatter (three seeds per method). Task-specific simulations exclude the 128 global training and 256 calibration simulations that the global models share with the other studies. The error of $\hat P_f$ is relative to the RM classification of the same Monte Carlo population; misclassified samples are population samples whose predicted safe/fail status differs from that of the RM when the method stops. Stopped: runs that met their stopping rule within 200 added simulations.}
\label{tab:akmcs}
\footnotesize
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & simulations (mean) & range & $\hat P_f$ (mean) & error of $\hat P_f$ [\%] & misclassified samples & stopped\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
    open(f"{TEX}/tab_akmcs.tex", "w").write(tab)
    sel_ = lambda d, m: [r for r in AKR[d] if r["method"] == m]
    mac("Nakgtwofail", str(sum(not r["stopped"] for r in sel_("R2", "AK-MCS-G"))))
    mac("Ncostwofail", str(sum(not r["stopped"] for r in sel_("R2", "CoS-LCC"))))
    mac("Ncosoverak", f"{np.mean([r['calls'] for r in sel_('R1', 'CoS-LCC')]) / np.mean([r['calls'] for r in sel_('R1', 'AK-MCS')]):.1f}")
    ml = [r["mis"] for d in ["R1", "R2"] for r in sel_(d, "CoS-LCC-L")]
    mac("Ncoslmislo", str(min(ml))); mac("Ncoslmishi", str(max(ml)))

if os.path.exists(f"{RES}/gp_noise.json"):
    GN = json.load(open(f"{RES}/gp_noise.json"))
    mac("NgpnoiseF", f"{np.mean(GN['F3']):.1f}"); mac("NgpnoiseD", f"{np.mean(GN['D3']):.4f}")
    mac("NgpnoiseFpct", f"{200 * np.mean(GN['F3']) / 130.0:.0f}")

# ---------------------------------------------------------------- data set facts
import common
S = common.load()
mac("Nsdeta", f"{np.std(common.qoi(S['test'])['eta3']):.4f}")
mac("NsdD", f"{np.std(common.qoi(S['test'])['D3']):.3f}")
mac("NsdF", f"{np.std(common.qoi(S['test'])['Fmax']):.1f}")
mac("NsdE", f"{np.std(common.qoi(S['test'])['E3']):.3f}")
d = common.ood_distance(S["ood"]["theta"])
mac("Nooddmed", f"{np.median(d):.2f}"); mac("Nooddmax", f"{np.max(d):.2f}"); mac("Nooddmin", f"{np.min(d):.3f}")

with open(f"{TEX}/nums.tex", "w") as fh:
    fh.write("% generated by code/make_tables.py -- do not edit\n")
    for k, v in N.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(N), "macros")
