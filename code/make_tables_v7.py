"""Tables and macros added in v7: tab_rare.tex (failure-probability estimation on reliability benchmarks, incl. rare
events), the rare-event spinning design R3 (rows appended to nums_v7.tex) and LW-CP macros.  Writes tex/nums_v7.tex."""
import json, os, numpy as np

RES, TEX = "../results", "../tex"
mac = {}


def sci(v):
    m, e = ("%.2e" % v).split("e")
    return r"%s\times10^{%d}" % (m, int(e))

# ------------------------------------------------------------------ benchmark failure-probability study
B = json.load(open(f"{RES}/bench_rel.json"))
PROB = [("four-branch", r"Four-branch ($d=2$)"), ("oscillator-1e-4", r"Oscillator, rare ($d=6$)"),
        ("oscillator-1e-5", r"Oscillator, very rare ($d=6$)")]
METH = [("AK-MCS", "AK-MCS (Kriging $\\sigma$)"), ("CoS-MCS(K)", "CoS-MCS, Kriging (ours)"),
        ("Ens-MCS", "Ensemble $\\sigma$"), ("CoS-MCS(E)", "CoS-MCS, ensemble (ours)")]
NMC = {"four-branch": "10^6", "oscillator-1e-4": "2\\times10^6", "oscillator-1e-5": "10^7"}
rows = []
for p, pl in PROB:
    rr = [r for r in B if r["problem"] == p]
    if not rr:
        continue
    pf_ref = rr[0]["pf_ref"]
    rows.append(r"\multicolumn{7}{@{}l}{\emph{%s: reference $P_f=%s$ ($N_{\mathrm{MC}}=%s$)}}\\" % (
        pl, sci(pf_ref), NMC[p]))
    for m, ml in METH:
        q = [r for r in rr if r["method"] == m]
        if not q:
            continue
        calls = np.array([r["calls"] for r in q]); pf = np.array([r["pf"] for r in q])
        relerr = 100 * np.abs(pf - pf_ref) / pf_ref
        mis = np.array([r["mis"] for r in q]); st = sum(r["stopped"] for r in q)
        rows.append(r"\quad %s & %.1f & %d--%d & $%s$ & %.1f & %.1f & %d/%d \\" % (
            ml, calls.mean(), calls.min(), calls.max(), sci(pf.mean()), relerr.mean(), mis.mean(), st, len(q)))
        tag = p.replace("-", "").replace("oscillator", "osc").replace("1e4", "four").replace("1e5", "five").replace("fourbranch", "fb") + \
            m.replace("-", "").replace("(", "").replace(")", "").replace("MCS", "")
        mac["Nrare" + tag + "calls"] = "%.0f" % calls.mean()
        mac["Nrare" + tag + "err"] = "%.1f" % relerr.mean()
        mac["Nrare" + tag + "errmax"] = "%.1f" % relerr.max()
        mac["Nrare" + tag + "mis"] = "%.1f" % mis.mean()
        mac["Nrare" + tag + "stop"] = "%d/%d" % (st, len(q))
    rows.append(r"\addlinespace[3pt]")
rows = rows[:-1]
tab = r"""\begin{table}[t]
\centering
\caption{Failure-probability estimation by active learning on standard reliability benchmarks (ten runs per method, common population and 12-point initial design; the 40 calibration samples of CoS-MCS are counted). Errors and misclassified samples with respect to the population classification at the stop; stopped: runs meeting their rule within 300 added samples.}
\label{tab:rare}
\footnotesize
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & simulations (mean) & range & $\hat P_f$ (mean) & rel.\ error [\%] & misclassified & stopped\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
open(f"{TEX}/tab_rare.tex", "w").write(tab)

# ------------------------------------------------------------------ spinning rare-event design R3
if os.path.exists(f"{RES}/akmcs_R3.json"):
    A = json.load(open(f"{RES}/akmcs_R3.json"))
    runs = list(A["runs"])
    for extra in ["akmcs_R3_b.json", "akmcs_R3_c.json"]:
        if os.path.exists(f"{RES}/{extra}"):
            runs += json.load(open(f"{RES}/{extra}"))["runs"]
    if os.path.exists(f"{RES}/akmcs_local_R3.json"):
        runs += json.load(open(f"{RES}/akmcs_local_R3.json"))["runs"]
    pf_ref = A["pf_ref"]
    mac["NakthreepFtex"] = sci(pf_ref)
    mac["NakthreenF"] = "%d" % round(pf_ref * 100000)
    R3 = {}
    for m in ["AK-MCS", "AK-MCS-G", "CoS-LCC", "CoS-LCC-L"]:
        q = [r for r in runs if r["method"] == m]
        if not q:
            continue
        calls = np.array([r["calls"] for r in q]); pf = np.array([r["pf"] for r in q])
        R3[m] = dict(calls=calls.mean(), lo=calls.min(), hi=calls.max(), pf=pf.mean(), err=100 * np.mean(np.abs(pf - pf_ref)) / pf_ref,
                     mis=np.mean([r["mis"] for r in q]), st="%d/%d" % (sum(r["stopped"] for r in q), len(q)))
        t = {"AK-MCS": "ak", "AK-MCS-G": "akg", "CoS-LCC": "cos", "CoS-LCC-L": "cosl"}[m]
        mac["Nkthree" + t + "calls"] = "%.0f" % calls.mean()
        mac["Nkthree" + t + "err"] = "%.1f" % R3[m]["err"]
        mac["Nkthree" + t + "mis"] = "%.1f" % R3[m]["mis"]
        mac["Nkthree" + t + "stop"] = R3[m]["st"]
    json.dump(R3, open(f"{RES}/summary_akmcs_R3.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------ LW-CP
if os.path.exists(f"{RES}/cert_lw_128.json"):
    LW = json.load(open(f"{RES}/cert_lw_128.json"))
    QS = ["eta3", "D3", "Fmax", "E3", "tsup"]
    for m, t in [("LW-CP", "lw"), ("LW-CP-W", "lww")]:
        oo = [np.mean([r["res"][q][m]["cov_ood"] for r in LW]) for q in QS]
        ii = [np.mean([r["res"][q][m]["cov_id"] for r in LW]) for q in QS]
        mac["Nc" + t + "colo"] = "%.2f" % min(oo); mac["Nc" + t + "cohi"] = "%.2f" % max(oo)
        mac["Nc" + t + "cilo"] = "%.2f" % min(ii); mac["Nc" + t + "cihi"] = "%.2f" % max(ii)

# ------------------------------------------------------------------ design study: costs including calibration, verification baseline
O = json.load(open(f"{RES}/opt.json"))
cos = [r for r in O if r["method"] == "CoS-LCC-WQ"]; sur = [r for r in O if r["method"] == "SUR-NSGA-II"]
hf = np.mean([r["hf_calls"] for r in O if r["method"] == "HF-NSGA-II"])
mac["Noptcoslccpctcal"] = "%.0f" % (100 * (np.mean([r["hf_calls"] for r in cos]) + 256) / hf)
mac["Noptsurvercalls"] = "%.0f" % np.mean([r["hf_calls"] + r["n_rep"] for r in sur])
mac["Noptsurverfeas"] = "%.1f" % np.mean([r["feas_rate"] * r["n_rep"] for r in sur])

open(f"{TEX}/nums_v7.tex", "w").write("".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in mac.items()))
print(mac)
