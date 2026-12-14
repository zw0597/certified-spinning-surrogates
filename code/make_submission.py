"""Flatten tex/main.tex into submission/manuscript.tex (all \\input expanded, figures renamed Fig1..Fig10)."""
import re, shutil, os
FIG = {"fig1_process": "Fig1", "fig3_rm": "Fig2", "fig_framework": "Fig3", "fig4_learning": "Fig4", "fig5_fields": "Fig5",
       "fig6_cert": "Fig6", "fig7_map": "Fig7", "fig8_opt": "Fig8", "fig9_sobol": "Fig9", "fig10_akmcs": "Fig10"}
os.chdir("../tex")


def expand(fn):
    txt = open(fn).read()
    def rep(m):
        name = m.group(1)
        f = name if name.endswith(".tex") else name + ".tex"
        return expand(f) if os.path.exists(f) else m.group(0)
    txt = re.sub(r"\\IfFileExists\{nums_pending\.tex\}\{\\input\{nums_pending\}\}\{\}", "", txt)
    return re.sub(r"\\input\{([^}]*)\}", rep, txt)


out = expand("main.tex")
for k, v in FIG.items():
    out = out.replace("../figs/%s.pdf" % k, "%s.pdf" % v)
os.makedirs("../submission", exist_ok=True)
open("../submission/manuscript.tex", "w").write(out)
for k, v in FIG.items():
    shutil.copy("../figs/%s.pdf" % k, "../submission/%s.pdf" % v)
shutil.copy("elsarticle.cls", "../submission/elsarticle.cls")
if os.path.exists("supplementary.pdf"):
    shutil.copy("supplementary.pdf", "../submission/Supplementary_Material.pdf")
print("ok", len(out))
