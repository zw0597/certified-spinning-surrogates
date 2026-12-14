"""Table and macros for the FE transfer study (Experiment J): tab_fe.tex, nums_fe.tex."""
import json, numpy as np

R = json.load(open("../results/fe_transfer.json"))
V = json.load(open("../results/fe_verify.json"))
T = "../tex/"
mac = {}

acc = R["accuracy"]


def rm_(N, model, setn, proj):
    return float(np.mean([a["rmse_um"] for a in acc if a["N"] == N and a["model"] == model and a["set"] == setn and a["proj"] == proj]))


def pen(N, model, setn, proj):
    return float(np.mean([a["pen_frac"] for a in acc if a["N"] == N and a["model"] == model and a["set"] == setn and a["proj"] == proj]))


cert = R["cert"]
QS = ["eta3", "D3", "Fmax", "E3", "tsup"]
QL = {"eta3": r"$\eta_3$", "D3": r"$D_3$", "Fmax": r"$F_{\max}$", "E3": r"$E_3$", "tsup": r"$\|\hat{\bm t}-\bm t\|_\infty$"}
METH = [("GP", r"GP, $\pm z_{1-\alpha/2}\sigma$"), ("SC", "Split conformal (SC)"), ("NC-kNN", r"NC, $k$NN distance"),
        ("NC-GP", r"NC, GP $\sigma$"), ("LCC", "LCC (ours)")]


def cm(q, m, k):
    v = [c[q][m][k] for c in cert if m in c[q]]
    return float(np.mean(v)) if v else None


c = R["cross_model"]
nok, nfail = R["n_ok"], R["n_fail"]
NALL = nok["pool"]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Transfer to the independent FE model. Top: field RMSE of the thickness [\si{\micro\metre}] without and with $\Proj$ "
     r"(mean over five training subsets for $N<%d$; one model trained on all %d converged pool designs in the last column) and "
     r"fraction of test cases whose predicted surface exceeds the (data-relaxed) roller envelope. "
     r"Bottom: empirical ID/OOD coverage of error bounds for PC-GPR with $N=96$ at $\alpha=0.1$ (mean over five training subsets; "
     r"%d calibration, %d ID and %d OOD test designs, i.e.\ the converged runs of %d, %d and %d simulated designs).}" % (
         NALL, NALL, nok["cal"], nok["test"], nok["ood"], nok["cal"] + nfail["cal"], nok["test"] + nfail["test"], nok["ood"] + nfail["ood"]),
     r"\label{tab:fe}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
     r"Model & Test set & \multicolumn{2}{c}{$N=32$} & \multicolumn{2}{c}{$N=64$} & \multicolumn{2}{c}{$N=%d$ (all)}\\" % NALL,
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r" & & RMSE & penetr. & RMSE & penetr. & RMSE & penetr.\\", r"\midrule"]
for model, ml in [("gpr", "POD--GPR"), ("gbdt", "POD--GBDT")]:
    for setn, sl in [("test", "ID"), ("ood", "OOD")]:
        for proj, pl in [("raw", ""), ("proj", r" $+\,\Proj$")]:
            cells = []
            for N in [32, 64, 999]:
                cells += ["%.1f" % rm_(N, model, setn, proj), "%.2f" % pen(N, model, setn, proj)]
            L.append(ml + pl + " & " + sl + " & " + " & ".join(cells) + r"\\")
    L.append(r"\addlinespace[2pt]")
L = L[:-1] + [r"\midrule", r"Interval method & & " + " & ".join(QL[q] for q in QS) + r" & \\", r"\midrule"]
for m, ml in METH:
    cells = []
    for q in QS:
        a, b = cm(q, m, "cov_id"), cm(q, m, "cov_ood")
        cells.append("--" if a is None else "%.2f/%.2f" % (a, b))
    L.append(ml + " & & " + " & ".join(cells) + r" & \\")
L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
open(T + "tab_fe.tex", "w").write("\n".join(L) + "\n")

for q, tag in [("eta3", "eta"), ("D3", "D"), ("Fmax", "F"), ("E3", "E")]:
    mac["Nfesp" + tag] = "%.2f" % c[q]["spearman"]
mac["Nfeprof"] = "%.2f" % c["profile_spearman_median"]
mac["Nfenok"] = str(sum(R["n_ok"].values()))
mac["Nfentot"] = str(sum(R["n_ok"].values()) + sum(R["n_fail"].values()))
mac["Nfevres"] = "%.2f" % (100 * R["fe_vres_absmean"])
mac["Nfevresmax"] = "%.2f" % (100 * R["fe_vres_absmax"])
mac["Nfetime"] = "%.0f" % R["fe_time_mean"]
mac["Nfetol"] = "%.0f" % np.mean([a["tol_um"] for a in acc if a["N"] == 999])
mac["Nfenall"] = str(NALL)
for k in ["pool", "cal", "test", "ood"]:
    mac["Nfeok" + k] = str(nok[k]); mac["Nfefail" + k] = str(nfail[k]); mac["Nfesim" + k] = str(nok[k] + nfail[k])
mac["Nfeoodfailpct"] = "%.0f" % (100 * nfail["ood"] / (nok["ood"] + nfail["ood"]))
mac["Nfeidfailpct"] = "%.0f" % (100 * (nfail["pool"] + nfail["cal"] + nfail["test"]) / (nok["pool"] + nok["cal"] + nok["test"] + nfail["pool"] + nfail["cal"] + nfail["test"]))
# absolute levels of the two simulators on the same designs (mean over converged ID designs)
for q, tag, fmt in [("eta3", "eta", "%.2f"), ("D3", "D", "%.2f"), ("Fmax", "F", "%.0f"), ("E3", "E", "%.2f")]:
    mac["Nfemean" + tag] = fmt % c[q]["mean_fe"]; mac["Nrmmean" + tag] = fmt % c[q]["mean_rm"]
mac["Nfefracdlim"] = "%.0f" % (100 * c["D3"]["frac_fe_above_lim"]); mac["Nrmfracdlim"] = "%.0f" % (100 * c["D3"]["frac_rm_above_lim"])
mac["Nfefracflim"] = "%.0f" % (100 * c["Fmax"]["frac_fe_above_lim"]); mac["Nrmfracflim"] = "%.0f" % (100 * c["Fmax"]["frac_rm_above_lim"])
for model, t in [("gpr", "gpr"), ("gbdt", "gbdt")]:
    for setn, s in [("test", "id"), ("ood", "ood")]:
        for N, n in [(32, "a"), (64, "b"), (999, "c")]:
            mac[f"Nfe{t}{s}{n}raw"] = "%.1f" % rm_(N, model, setn, "raw")
            mac[f"Nfe{t}{s}{n}proj"] = "%.1f" % rm_(N, model, setn, "proj")
lc_ood = [cm(q, "LCC", "cov_ood") for q in QS]
sc_ood = [cm(q, "SC", "cov_ood") for q in QS]
lc_id = [cm(q, "LCC", "cov_id") for q in QS]
mac["Nfelccoodlo"] = "%.2f" % min(lc_ood); mac["Nfelccoodhi"] = "%.2f" % max(lc_ood)
mac["Nfescoodlo"] = "%.2f" % min(sc_ood); mac["Nfescoodhi"] = "%.2f" % max(sc_ood)
mac["Nfelccidlo"] = "%.2f" % min(lc_id); mac["Nfelccidhi"] = "%.2f" % max(lc_id)
mac["Nfelccwins"] = str(sum(a >= b for a, b in zip(lc_ood, sc_ood)))
g_ood = [cm(q, "GP", "cov_ood") for q in ["eta3", "D3", "Fmax", "E3"]]
g_id = [cm(q, "GP", "cov_id") for q in ["eta3", "D3", "Fmax", "E3"]]
mac["Nfegpidlo"] = "%.2f" % min(g_id); mac["Nfegpoodlo"] = "%.2f" % min(g_ood)
# verification (v7): relative change of each quantity under halving the increment ("dd") and under mesh refinement ("mesh"),
# maximum over the designs for which all three runs converged; regularised peak quantities and raw element/nodal maxima
ver = {}
nver = 0
for d in sorted({v["design"] for v in V}):
    runs = [v for v in V if v["design"] == d]
    if any("err" in v for v in runs):
        continue
    nver += 1
    base = [v for v in runs if v["nz"] == 128 and v["dd"] == 0.02][0]
    for v in runs:
        if v is base:
            continue
        tag = "dd" if v["dd"] != base["dd"] else "mesh"
        for q in ["eta3", "E3", "D3", "Fmax", "D3_raw", "Fmax_raw"]:
            ver[(tag, q)] = max(ver.get((tag, q), 0.0), 100 * abs(v[q] - base[q]) / abs(base[q]))
        ver[(tag, "t")] = max(ver.get((tag, "t"), 0.0), 1000 * float(np.sqrt(np.mean((np.array(v["t"]) - np.array(base["t"])) ** 2))))
names = {"eta3": "eta", "E3": "E", "D3": "D", "Fmax": "F", "t": "t", "D3_raw": "Draw", "Fmax_raw": "Fraw"}
for (tag, q), val in ver.items():
    mac["Nfever" + tag + names[q]] = "%.0f" % val if q.endswith("raw") else "%.1f" % val
for q in ["D3", "Fmax"]:
    mac["Nfever" + names[q] + "max"] = "%.0f" % max(ver[("dd", q)], ver[("mesh", q)])
    mac["Nfever" + names[q] + "rawmax"] = "%.0f" % max(ver[("dd", q + "_raw")], ver[("mesh", q + "_raw")])
mac["Nfevern"] = str(nver)
mac["Nfevernall"] = str(len({v["design"] for v in V}))
open(T + "nums_fe.tex", "w").write("".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in mac.items()))
print(mac)
