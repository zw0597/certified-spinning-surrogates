"""Write the Highlights file required by Elsevier (separate editable file, 3-5 bullets, <= 85 characters)."""
from docx import Document
from docx.shared import Pt
hl = [l.strip().replace("--", "–") for l in open("../tex/highlights_list.txt") if l.strip()]
for h in hl:
    assert len(h) <= 85, (len(h), h)
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
doc.add_heading("Highlights", level=1)
for h in hl:
    doc.add_paragraph(h, style="List Bullet")
doc.save("../submission/Highlights.docx")
open("../submission/highlights.txt", "w").write("Highlights\n" + "\n".join("• " + h for h in hl) + "\n")
print("\n".join(f"{len(h):3d} {h}" for h in hl))
