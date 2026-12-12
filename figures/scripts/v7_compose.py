# v7_compose.py -- 12/06: v5_compose.py writing to FINAL_v7, and each source page is first CLEANED: everything outside the clip
# rectangle is removed by redaction (text, vector art fully outside, image pixels), so the PDF/SVG hold only the visible content.
# v5_compose.py -- registry 119: v4_compose.py writing to FINAL_v5 (spec FIGURES/v5_spec.json).
# v4_compose.py -- the 4 main figures of manuscript v3 (2026-12-03), composed from letter-free vector PDFs of the original figure scripts
# (FIGURES/v4_parts/*.pdf, made by v4_parts_runner.py). Panels are clipped at scale 1 (fonts unchanged) and re-lettered. Coordinates in pixels at 300 dpi
# of the source PNGs (1 px = 0.24 pt). Output: FIGURES/FINAL_v4/Fig{1..4}_*.{pdf,png,svg}.
import fitz, os, json, sys
P = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/"; SRC = P + "v4_parts/"; OUT = P + "FINAL_v7/"; os.makedirs(OUT + "svg", exist_ok=True)
K = 0.24; W = 2160
def build(name, rows, letters, texts=(), rects=()):
    """rows: list of placements (src, (x0, y0, x1, y1) clip px, (dx, dy) destination px); letters: (letter, dx, dy) px."""
    Hpx = max(dy + (y1 - y0) for _, (x0, y0, x1, y1), (dx, dy) in rows) + 30
    doc = fitz.open(); pg = doc.new_page(width=W * K, height=Hpx * K)
    for s, (x0, y0, x1, y1), (dx, dy) in rows:
        src = fitz.open(SRC + s + ".pdf"); sp = src[0]; R = sp.rect; c = fitz.Rect(x0 * K, y0 * K, x1 * K, y1 * K); m = 0.6
        # text: remove only characters lying entirely outside the clip (characters cut by the clip edge stay, as before)
        n = 0
        for b in sp.get_text("rawdict", clip=fitz.Rect(-1e5, -1e5, 1e5, 1e5))["blocks"]:
            for l in b.get("lines", []):
                for sn in l["spans"]:
                    for ch in sn["chars"]:
                        r = fitz.Rect(ch["bbox"])
                        if r.is_empty or not r.intersects(c):
                            w, h = r.width * 0.3, r.height * 0.3; sp.add_redact_annot(fitz.Rect(r.x0 + w, r.y0 + h, r.x1 - w, r.y1 - h) if not r.is_empty else r, fill=False); n += 1
        sp.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE, text=fitz.PDF_REDACT_TEXT_REMOVE)
        # vector art fully outside and image pixels outside the clip
        for r in (fitz.Rect(R.x0 - 5, R.y0 - 5, R.x1 + 5, c.y0 - m), fitz.Rect(R.x0 - 5, c.y1 + m, R.x1 + 5, R.y1 + 5), fitz.Rect(R.x0 - 5, c.y0 - m, c.x0 - m, c.y1 + m), fitz.Rect(c.x1 + m, c.y0 - m, R.x1 + 5, c.y1 + m)):
            if r.is_valid and not r.is_empty: sp.add_redact_annot(r, fill=False)
        sp.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=fitz.PDF_REDACT_TEXT_NONE)
        src = fitz.open("pdf", src.tobytes(garbage=3, deflate=True)); pg.show_pdf_page(fitz.Rect(dx * K, dy * K, (dx + x1 - x0) * K, (dy + y1 - y0) * K), src, 0, clip=fitz.Rect(x0 * K, y0 * K, x1 * K, y1 * K))
    FD = "/u/home/a/amwang/miniconda3/envs/fonts/fonts/"; pg.insert_font(fontname="ArialBold", fontfile=FD + "arialbd.ttf"); pg.insert_font(fontname="Arial", fontfile=FD + "arial.ttf")
    for L, dx, dy in letters: pg.insert_text(((dx) * K, (dy) * K + 13), L, fontsize=16, fontname="ArialBold", color=(0.1, 0.1, 0.1))
    for x0, y0, x1, y1, col in rects: pg.draw_rect(fitz.Rect(x0 * K, y0 * K, x1 * K, y1 * K), color=None, fill=[c / 255 for c in col], width=0)
    for t in texts:
        if isinstance(t, dict):      # centred text: {"t", "cx", "y", "fs", "color" (0-255), "bold"}
            fn = "ArialBold" if t.get("bold") else "Arial"; L = fitz.Font(fontfile=FD + ("arialbd.ttf" if t.get("bold") else "arial.ttf")).text_length(t["t"], fontsize=t["fs"])
            pg.insert_text((t["cx"] * K - L / 2, t["y"] * K + t["fs"]), t["t"], fontsize=t["fs"], fontname=fn, color=[c / 255 for c in t.get("color", [26, 26, 26])]); continue
        t, dx, dy, fs, rot = (tuple(t) + (0,))[:5]
        pg.insert_text((dx * K, dy * K + (fs if rot == 0 else 0)), t, fontsize=fs, fontname="Arial", color=(0.1, 0.1, 0.1), rotate=rot)
    doc.save(OUT + name + ".pdf"); pg.get_pixmap(dpi=300).save(OUT + name + ".png")
    open(OUT + "svg/" + name + ".svg", "w").write(pg.get_svg_image(text_as_path=False)); print(name, "height in", round(Hpx / 300, 2))
    json.dump({"rows": rows, "letters": letters}, open(OUT + name + "_layout.json", "w"))
SPEC = json.load(open(sys.argv[1]))
for name, v in SPEC.items(): build(name, [tuple([r[0], tuple(r[1]), tuple(r[2])]) for r in v["rows"]], [tuple(l) for l in v["letters"]], [t if isinstance(t, dict) else tuple(t) for t in v.get("texts", [])], v.get("rects", []))
