from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)


def para(parts, align=None, bold=False):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    for text, kind in parts:
        r = p.add_run(text)
        r.bold = bold
        if kind == "sup":
            r.font.superscript = True
    return p


para([("Certified physics-consistent surrogates with distance-aware conformal error bounds for "
       "reliability-constrained process design: Application to multi-pass spinning", "")],
     WD_ALIGN_PARAGRAPH.CENTER, bold=True)
authors = [("Wei Zeng", "a,b,*"), ("Jiaming Li", "a"), ("Yang Chen", "a"), ("Jinkai Lan", "a"), ("Tianwen Guo", "c"),
           ("Xiaogang Li", "c"), ("Peikai Zhang", "d"), ("Shaoyi Du", "e"), ("Zhiqiang Tian", "f")]
parts = []
for k, (n, s) in enumerate(authors):
    parts += [(n, ""), (s, "sup")]
    if k < len(authors) - 1:
        parts.append((", ", ""))
para(parts, WD_ALIGN_PARAGRAPH.CENTER)
for s, a in [("a", "School of Physics and Mechanical and Electrical Engineering, Longyan University, Longyan 364012, P.R. China"),
             ("b", "Fujian Provincial Key Laboratory of Intelligent Evaluation of Welding Quality, Longyan 364012, P.R. China"),
             ("c", "Longyan Tobacco Industry Co., Ltd., Longyan 364021, P.R. China"),
             ("d", "Fujian Howard Spinning Technology Co., Ltd., Longyan 364000, P.R. China"),
             ("e", "Institute of Artificial Intelligence and Robotics, Xi’an Jiaotong University, Xi’an 710049, P.R. China"),
             ("f", "School of Software Engineering, Xi’an Jiaotong University, Xi’an 710049, P.R. China")]:
    para([(s, "sup"), (a, "")])
para([("*Corresponding author: Wei Zeng. E-mail: zengwei@lyun.edu.cn", "")])
para([("ORCID iDs", "")], bold=True)
for n, o in [("Wei Zeng", "0000-0002-8353-8265"), ("Jiaming Li", "0000-0001-7313-7831"), ("Yang Chen", "0000-0001-8934-0738"),
             ("Jinkai Lan", "0000-0003-2025-4238"), ("Tianwen Guo", "0009-0000-7189-5129"),
             ("Xiaogang Li", "0009-0009-5714-1297"), ("Peikai Zhang", "0009-0005-7810-5552"), ("Shaoyi Du", "0000-0002-7092-0596"),
             ("Zhiqiang Tian", "0000-0002-3669-3748")]:
    para([("%s: https://orcid.org/%s" % (n, o), "")])
para([("Funding. ", ""), ("This work was partly supported by the Industry-University Cooperation Project of the Fujian Provincial "
      "Department of Science and Technology (Grant No. 2026H6020), by the Guiding Project of the Fujian Provincial Department of "
      "Science and Technology (Grant No. 2026H0017), and by the Fujian Provincial Regional Development Project (Grant No. 2026H4024).", "")])
para([("Article type. ", ""), ("Research paper.", "")])
para([("Conflict of interest. ", ""), ("The authors declare no conflict of interest.", "")])
para([("Data availability. ", ""), ("The reference-model and finite element code, all generated data sets, the surrogate and certification "
      "code and the scripts that reproduce every table and figure are publicly available at "
      "https://github.com/zw0597/certified-spinning-surrogates and are also provided as supplementary material. The benchmark functions (four-branch series system, non-linear oscillator, "
      "borehole function) are standard analytical test cases and are implemented in the released scripts.", "")])
doc.save("../submission/Title_page.docx")
print("ok")
