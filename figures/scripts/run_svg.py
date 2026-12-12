# run_svg.py SCRIPT -- run a figure script unchanged; every .pdf it saves is also saved as an Illustrator-editable .svg (text kept as text, Arial).
import sys, runpy, matplotlib as mpl
mpl.use("Agg"); from matplotlib.figure import Figure
_orig = Figure.savefig
def savefig(self, fname, *a, **k):
    _orig(self, fname, *a, **k)
    if str(fname).endswith(".pdf"):
        k2 = {x: v for x, v in k.items() if x != "dpi"}
        with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "stackot"}): _orig(self, str(fname)[:-4] + ".svg", **k2)
Figure.savefig = savefig
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
