# v5A_compose_S10.py -- copy of v4_compose.build for SuppFig10 only (registry 119): old panel B (Linear / Nearest day / Gene mean) dropped,
# old C relettered B, gap widened so the A x-label no longer touches the next legend. Same letter-free part f3 as v4 (no recompute).
import fitz
P = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/"; SRC = P + "v4_parts/"; OUT = P + "FINAL_v5/"
K = 0.24; W = 2160; FD = "/u/home/a/amwang/miniconda3/envs/fonts/fonts/"
rows = [("f3", (0, 1180, 1480, 2172), (0, 20)), ("f3", (0, 2745, 2160, 3255), (0, 1110))]
letters = [("A", 15, 10), ("B", 15, 1120)]
name = "SuppFig10_any_days_genes"
Hpx = max(dy + (y1 - y0) for _, (x0, y0, x1, y1), (dx, dy) in rows) + 30
doc = fitz.open(); pg = doc.new_page(width=W * K, height=Hpx * K)
# remove the dropped panel's content from an in-memory copy of the part, so the editable SVG holds no hidden Linear/Nearest-day/Gene-mean text
SRCDOC = fitz.open(SRC + "f3.pdf"); pg0 = SRCDOC[0]; pg0.add_redact_annot(fitz.Rect(0, 2172 * K, W * K, 2690 * K)); pg0.apply_redactions(images=0, graphics=1)
for s, (x0, y0, x1, y1), (dx, dy) in rows:
    src = SRCDOC; pg.show_pdf_page(fitz.Rect(dx * K, dy * K, (dx + x1 - x0) * K, (dy + y1 - y0) * K), src, 0, clip=fitz.Rect(x0 * K, y0 * K, x1 * K, y1 * K))
pg.insert_font(fontname="ArialBold", fontfile=FD + "arialbd.ttf")
for L, dx, dy in letters: pg.insert_text((dx * K, dy * K + 13), L, fontsize=16, fontname="ArialBold", color=(0.1, 0.1, 0.1))
doc.save(OUT + name + ".pdf"); pg.get_pixmap(dpi=300).save(OUT + name + ".png"); open(OUT + name + ".svg", "w").write(pg.get_svg_image(text_as_path=False)); print("saved", name, Hpx)
