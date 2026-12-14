"""Tables and number macros for the experiments added in revision 4 (model-agnostic certification on the
spinning data and certificates on standard reliability benchmarks).  Writes tab_agnostic.tex, tab_bench.tex
and nums_new.tex into ../tex."""
import json, numpy as np

T = "../tex/"
macros = {}


def mac(name, val):
    macros[name] = val


# ----------------------------------------------------------------------------- model-agnostic certification
A = json.load(open("../results/cert_agnostic_128.json"))
QS = ["eta3", "D3", "Fmax", "E3", "tsup"]
QL = {"eta3": r"$\eta_3$", "D3": r"$D_3$", "Fmax": r"$F_{\max}$", "E3": r"$E_3$", "tsup": r"$\|\hat{\bm t}-\bm t\|_\infty$"}
METH = [("SC", "Split conformal (SC)"), ("NC-kNN", r"NC, $k$NN distance"), ("LCC-I", "LCC-I (isotropic, linear)"),
        ("LCC-W", "LCC-W (weighted, linear)"), ("LCC", r"LCC (weighted, $\omega_\ell$; ours)")]


def amean(base, q, m, k):
    return float(np.mean([r["res"][q][m][k] for r in A if r["base"] == base]))


lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Certification of regressors without a predictive variance ($N=128$, $\alpha=0.1$, mean over five training subsets). "
         r"PC-GBDT: POD--GBDT followed by $\Proj$; PC-MLP: multilayer perceptron followed by $\Proj$. Cov.: empirical coverage on the ID/OOD "
         r"test sets; width: mean ID half-width divided by the ID standard deviation of the quantity (for the field sup-norm error: mean ID bound in \si{\micro\metre}).}",
         r"\label{tab:agnostic}", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}l" + "cc" * 5 + "@{}}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{%s}" % QL[q] for q in QS) + r"\\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(5)),
         "Method & " + " & ".join(["cov.\\ ID/OOD & width"] * 4 + [r"cov.\ ID/OOD & width [\si{\micro\metre}]"]) + r"\\", r"\midrule"]
for base, bl in [("PC-GBDT", "PC-GBDT"), ("PC-MLP", "PC-MLP")]:
    lines.append(r"\multicolumn{11}{@{}l}{\emph{%s}}\\" % bl)
    for m, ml in METH:
        cells = []
        for q in QS:
            cells.append("%.2f/%.2f" % (amean(base, q, m, "cov_id"), amean(base, q, m, "cov_ood")))
            cells.append("%.1f" % (1000 * amean(base, q, m, "w_id")) if q == "tsup" else "%.3f" % amean(base, q, m, "w_id_n"))
        lines.append(r"\quad " + ml + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\addlinespace[2pt]")
lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
open(T + "tab_agnostic.tex", "w").write("\n".join(lines) + "\n")

for base, tag in [("PC-GBDT", "gbdt"), ("PC-MLP", "mlp")]:
    sc = [amean(base, q, "SC", "cov_ood") for q in QS]
    kn = [amean(base, q, "NC-kNN", "cov_ood") for q in QS]
    lc = [amean(base, q, "LCC", "cov_ood") for q in QS]
    li = [amean(base, q, "LCC", "cov_id") for q in QS]
    fs = [amean(base, q, "SC", "false_ood") for q in QS]
    fk = [amean(base, q, "NC-kNN", "false_ood") for q in QS]
    fl = [amean(base, q, "LCC", "false_ood") for q in QS]
    mac(f"Nag{tag}sclo", "%.2f" % min(sc)); mac(f"Nag{tag}schi", "%.2f" % max(sc))
    mac(f"Nag{tag}knlo", "%.2f" % min(kn)); mac(f"Nag{tag}knhi", "%.2f" % max(kn))
    mac(f"Nag{tag}lclo", "%.2f" % min(lc)); mac(f"Nag{tag}lchi", "%.2f" % max(lc))
    mac(f"Nag{tag}lcilo", "%.2f" % min(li)); mac(f"Nag{tag}lcihi", "%.2f" % max(li))
    mac(f"Nag{tag}fsclo", "%.3f" % min(fs)); mac(f"Nag{tag}fschi", "%.3f" % max(fs))
    mac(f"Nag{tag}fknlo", "%.3f" % min(fk)); mac(f"Nag{tag}fknhi", "%.3f" % max(fk))
    mac(f"Nag{tag}flclo", "%.3f" % min(fl)); mac(f"Nag{tag}flchi", "%.3f" % max(fl))
    mac(f"Nag{tag}wins", "%d" % sum(l > k for l, k in zip(lc, kn)))

# ----------------------------------------------------------------------------- reliability benchmarks
Bn = json.load(open("../results/bench_cov.json"))
PROBS = [("four-branch", r"Four-branch series system ($d=2$)"), ("oscillator", r"Non-linear oscillator ($d=6$)"),
         ("borehole", r"Borehole function ($d=8$)")]
BM = [("native", r"$\pm z\sigma$"), ("SC", "SC"), ("NC-kNN", r"NC-$k$NN"), ("NC-sigma", r"NC-$\sigma$"), ("LCC", "LCC (ours)")]


def bmean(p, b, m, k):
    return float(np.mean([r["res"][m][k] for r in Bn if r["problem"] == p and r["base"] == b]))


lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Error bounds on standard reliability benchmarks ($\alpha=0.1$, $N=16d$ training points, $N_c=200$, mean over ten repetitions). "
         r"Entries: empirical coverage on the in-distribution test set / in the tail of the input distribution, and, in the last column, "
         r"the mean in-distribution half-width of LCC relative to that of SC. $\pm z\sigma$: Gaussian interval of the surrogate's own "
         r"predictive standard deviation; NC-$\sigma$: conformal prediction normalised by that standard deviation (requires a variance).}",
         r"\label{tab:bench}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"Benchmark & Surrogate (rel.\ RMSE) & " + " & ".join(l for _, l in BM) + r" & width LCC/SC\\", r"\midrule"]
tails, ids_lcc, ids_nat_ens, wins_sc = [], [], [], 0
for p, pl in PROBS:
    first = True
    for b in ["Kriging", "MLP ensemble"]:
        rm = float(np.mean([r["res"]["rel_rmse_id"] for r in Bn if r["problem"] == p and r["base"] == b]))
        cells = ["%.2f/%.2f" % (bmean(p, b, m, "cov_id"), bmean(p, b, m, "cov_tail")) for m, _ in BM]
        ratio = bmean(p, b, "LCC", "w_id") / bmean(p, b, "SC", "w_id")
        lines.append((pl if first else "") + " & %s (%.3f) & " % (b, rm) + " & ".join(cells) + " & %.2f" % ratio + r" \\")
        first = False
        tails.append(bmean(p, b, "LCC", "cov_tail")); ids_lcc.append(bmean(p, b, "LCC", "cov_id"))
        wins_sc += bmean(p, b, "LCC", "cov_tail") > bmean(p, b, "SC", "cov_tail")
        if b == "MLP ensemble":
            ids_nat_ens.append(bmean(p, b, "native", "cov_id"))
    lines.append(r"\addlinespace[2pt]")
lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
open(T + "tab_bench.tex", "w").write("\n".join(lines) + "\n")
mac("Nbenchlccidlo", "%.2f" % min(ids_lcc)); mac("Nbenchlccidhi", "%.2f" % max(ids_lcc))
mac("Nbenchenslo", "%.2f" % min(ids_nat_ens)); mac("Nbenchenshi", "%.2f" % max(ids_nat_ens))
mac("Nbenchtaillo", "%.2f" % min(tails)); mac("Nbenchtailhi", "%.2f" % max(tails))
mac("Nbenchwinssc", "%d" % wins_sc)
for p, tag in [("four-branch", "fb"), ("oscillator", "osc"), ("borehole", "bh")]:
    for b, bt in [("Kriging", "k"), ("MLP ensemble", "e")]:
        for m, mt in [("LCC", "lcc"), ("NC-sigma", "ncs"), ("SC", "sc"), ("NC-kNN", "knn"), ("native", "nat")]:
            mac(f"Nb{tag}{bt}{mt}", "%.2f" % bmean(p, b, m, "cov_tail"))
            mac(f"Nb{tag}{bt}{mt}id", "%.2f" % bmean(p, b, m, "cov_id"))

open(T + "nums_new.tex", "w").write("".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in macros.items()))
print(len(macros), "macros")
