"""Tables and macros added in v9 (writes tex/nums_v9.tex, tex/tab_rare.tex (extended), tex/tab_feopt.tex and appends two
rows to tex/tab_opt.tex). Run after make_tables.py and make_tables_v7.py."""
import json, os, glob, numpy as np

RES, TEX = "../results", "../tex"
mac = {}


def sci(v):
    m, e = ("%.2e" % v).split("e")
    return r"%s\times10^{%d}" % (m, int(e))


# ------------------------------------------------------------------ extended rare-event table
B1 = json.load(open(f"{RES}/bench_rel.json"))
B2 = json.load(open(f"{RES}/bench_rel2.json"))
ALL = B1 + B2
PROB = [("four-branch", r"Four-branch ($d=2$)", "10^6"), ("oscillator-1e-4", r"Oscillator, rare ($d=6$)", r"2\times10^6"),
        ("oscillator-1e-5", r"Oscillator, very rare ($d=6$)", "10^7")]
METH = [("AK-MCS", "AK-MCS, $\\min U\\ge2$"), ("AK-MCS-ESC", "AK-MCS, ESC stopping"), ("AK-MCS-C2", "AK-MCS-C2 (J+GP)"),
        ("CoS-MCS(K)", "CoS-MCS (ours)"), ("CoS-MCS-F", "CoS-MCS, fresh final check (ours)"),
        ("Ens-MCS", "Ensemble $\\sigma$"), ("CoS-MCS(E)", "CoS-MCS, ensemble (ours)"),
        ("AK-IS", "AK-IS"), ("CoS-IS", "CoS-IS (ours)")]
TAG = {"four-branch": "fb", "oscillator-1e-4": "oscfour", "oscillator-1e-5": "oscfive"}
rows = []
for p, pl, nmc in PROB:
    rr = [r for r in ALL if r["problem"] == p]
    pf_ref = rr[0]["pf_ref"]
    rows.append(r"\multicolumn{7}{@{}l}{\emph{%s: reference $P_f=%s$ ($N_{\mathrm{MC}}=%s$)}}\\" % (pl, sci(pf_ref), nmc))
    for m, ml in METH:
        q = [r for r in rr if r["method"] == m]
        if not q:
            continue
        calls = np.array([r["calls"] for r in q]); pf = np.array([r["pf"] for r in q])
        ref = np.array([r.get("pf_is_ref", r["pf_ref"]) for r in q])
        relerr = 100 * np.abs(pf - ref) / ref
        mis = np.array([r["mis"] for r in q]); st = sum(r["stopped"] for r in q)
        star = "$^\\dagger$" if m in ("AK-IS", "CoS-IS") else ""
        rows.append(r"\quad %s%s & %.1f & %d--%d & $%s$ & %.1f & %.1f & %d/%d \\" % (
            ml, star, calls.mean(), calls.min(), calls.max(), sci(pf.mean()), relerr.mean(), mis.mean(), st, len(q)))
        t = TAG[p] + m.replace("-", "").replace("(", "").replace(")", "").replace("2", "two")
        mac["Nr" + t + "calls"] = "%.0f" % calls.mean()
        mac["Nr" + t + "mis"] = "%.1f" % mis.mean()
        mac["Nr" + t + "misruns"] = "%d" % int(np.sum(mis > 0))
        mac["Nr" + t + "err"] = "%.1f" % relerr.mean()
        mac["Nr" + t + "errmax"] = "%.0f" % relerr.max()
        mac["Nr" + t + "stop"] = "%d/%d" % (st, len(q))
        if m == "CoS-MCS-F":
            mac["Nr" + t + "checks"] = "%.1f" % np.mean([r["n_checks"] for r in q])
    rows.append(r"\addlinespace[3pt]")
rows = rows[:-1]
tab = r"""\begin{table}[t]
\centering
\caption{Failure-probability estimation by active learning on standard reliability benchmarks (ten runs per method; all calibration, fresh-check and FORM simulations counted). Errors and misclassifications refer to the population at the stop; stopped: rule met within 300 added samples. $^\dagger$$2\times10^4$ importance samples around the FORM point; error relative to the true-model estimate on these samples.}
\label{tab:rare}
\footnotesize
\setlength{\tabcolsep}{3pt}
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
isref = [r["pf_is_ref"] for r in B2 if r["method"] == "AK-IS" and r["problem"] == "oscillator-1e-5"]
mac["Nisreffive"] = sci(np.mean(isref))
mac["Nformcalls"] = "%.0f" % np.mean([r["form_calls"] for r in B2 if r["method"] == "AK-IS"])

# ------------------------------------------------------------------ design study: fresh calibration per round
F = json.load(open(f"{RES}/opt_fresh.json"))
fr = [r for r in F if r["method"] == "CoS-LCC-F"]; rr = [r for r in F if r["method"] == "CoS-LCC-rerun"]
for tag, q in [("fresh", fr), ("rerun", rr)]:
    mac["Nopt" + tag + "calls"] = "%.0f" % np.mean([r["hf_calls"] for r in q])
    mac["Nopt" + tag + "hv"] = "%.3f" % np.mean([r["hv"] for r in q])
    mac["Nopt" + tag + "feas"] = "%.2f" % np.mean([r["feas_rate"] for r in q])
    mac["Nopt" + tag + "cert"] = "%.2f" % np.mean([r["cert_rate"] for r in q])
    mac["Nopt" + tag + "falsecert"] = "%.3f" % np.mean([r["false_cert"] for r in q])
    mac["Nopt" + tag + "certinf"] = "%d" % sum(r["cert_infeasible"] for r in q)
O = json.load(open(f"{RES}/opt.json"))
sur = [r for r in O if r["method"] == "SUR-NSGA-II"]
t = open(f"{TEX}/tab_opt.tex").read()
if "fresh calibration" not in t:
    add = (r"NSGA-II on PC-GPR + verification of all designs & %.0f & %.3f\,$\pm$\,%.3f & 1.00\,$\pm$\,0.00 & %.1f & %.1f & -- & -- \\" % (
        np.mean([r["hf_calls"] + r["n_rep"] for r in sur]), np.mean([r["hv"] for r in sur]), np.std([r["hv"] for r in sur]),
        np.mean([r["feas_rate"] * r["n_rep"] for r in sur]), np.mean([r["feas_rate"] * r["n_rep"] for r in sur])) + "\n" +
        r"CoS with LCC, fresh calibration per round (ours) & %.0f & %.3f\,$\pm$\,%.3f & %.2f\,$\pm$\,%.2f & %.1f & %.1f & %.2f & -- \\" % (
        np.mean([r["hf_calls"] for r in fr]), np.mean([r["hv"] for r in fr]), np.std([r["hv"] for r in fr]),
        np.mean([r["feas_rate"] for r in fr]), np.std([r["feas_rate"] for r in fr]), np.mean([r["n_rep"] for r in fr]),
        np.mean([r["n_rep"] * r["feas_rate"] for r in fr]), np.mean([r["cert_rate"] for r in fr])) + "\n")
    t = t.replace(r"\bottomrule", add + r"\bottomrule")
    open(f"{TEX}/tab_opt.tex", "w").write(t)

# ------------------------------------------------------------------ reliability: fresh final check (spinning designs)
for d, dd in [("R1", "one"), ("R2", "two"), ("R3", "three")]:
    q = [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/akmcs_fresh_{d}_s*.json"))]
    if not q:
        continue
    mac["Nfr" + dd + "calls"] = "%.0f" % np.mean([r["calls"] for r in q])
    mac["Nfr" + dd + "added"] = "%.0f" % np.mean([r["added"] for r in q])
    mac["Nfr" + dd + "mis"] = "%.1f" % np.mean([r["mis"] for r in q])
    mac["Nfr" + dd + "checks"] = "%.1f" % np.mean([r["checks"] for r in q])
    mac["Nfr" + dd + "stop"] = "%d/%d" % (sum(r["stopped"] for r in q), len(q))
qa = [json.load(open(f)) for f in glob.glob(f"{RES}/akmcs_fresh_R*_s*.json")]
mac["Nfrnruns"] = str(len(qa)); mac["Nfrfirstpass"] = str(sum(r["checks"] == 1 and r["stopped"] for r in qa))
mac["Nfrmistotal"] = str(sum(r["mis"] for r in qa))

# ------------------------------------------------------------------ FE design study
if os.path.exists(f"{RES}/fe_opt.json"):
    E = json.load(open(f"{RES}/fe_opt.json"))
    ML = [("SUR", "NSGA-II on FE surrogate (surrogate only)"), ("CoS-SC", "CoS with split conformal"), ("CoS-LCC", "CoS with LCC (ours)")]
    rows = []
    for m, ml in ML:
        q = [r for r in E if r["method"] == m]
        if not q:
            continue
        f = lambda k: float(np.nanmean([r[k] for r in q])) if np.isfinite([r[k] for r in q]).any() else float("nan")
        fmt = lambda v, d: "--" if not np.isfinite(v) else ("%." + str(d) + "f") % v
        rows.append(r"%s & %.0f & %.1f & %s & %.2f & %.3f & %.3f \\" % (
            ml, f("fe_calls"), f("n_rep"), fmt(f("feas_rate"), 2), f("cert_rate"), f("false_cert"), f("hv")))
        if m == "SUR":
            nfeas = np.mean([r["feas_rate"] * r["n_rep"] for r in q])
            rows.append(r"Surrogate only + FE verification of all designs & %.0f & %.1f & 1.00 & 0.00 & 0.000 & %.3f \\" % (
                f("n_rep"), nfeas, f("hv")))
            mac["Nfeoptsurvercalls"] = "%.0f" % f("n_rep"); mac["Nfeoptsurverdesigns"] = "%.1f" % nfeas
        t = m.replace("-", "")
        for k in ["fe_calls", "n_rep", "feas_rate", "cert_rate", "false_cert", "hv"]:
            v = f(k)
            mac["Nfeopt" + t + k.replace("_", "")] = "--" if not np.isfinite(v) else (("%.2f" if k in ("feas_rate", "cert_rate") else "%.3f" if k in ("hv", "false_cert") else "%.1f" if k == "n_rep" else "%.0f") % v)
    tab = r"""\begin{table}[t]
\centering
\caption{Certify-or-simulate design with the FE model as high-fidelity simulator (three seeds; limits $D_3\le0.14$, $F_{\max}\le60$~kN). FE calls include verification; designs: reported designs per run; feasible: fraction feasible in the FE model; false cert.: certified designs with an FE error above the tolerance; HV for $t_{\mathrm{form}}\le2$~s, $1-\eta_3\le0.7$.}
\label{tab:feopt}
\footnotesize
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & FE calls & designs & feasible & certified & false cert. & HV\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
"""
    open(f"{TEX}/tab_feopt.tex", "w").write(tab)

open(f"{TEX}/nums_v9.tex", "w").write("".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in mac.items()))
print(mac)
