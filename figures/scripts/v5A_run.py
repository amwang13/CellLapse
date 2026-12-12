# v5A_run.py NAME SCRIPT -- fork A (registry 119): run a figure script; every figure it saves goes to FIGURES/FINAL_v5/NAME.{png,pdf} plus an Illustrator-editable
# NAME.svg (text kept as text, Arial); every csv under HANDOFF goes to FINAL_v5/NAME_source.csv. Nothing in FIGURES/ or FINAL_v4/ is overwritten.
import sys, os, runpy, matplotlib as mpl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import celllapse_rename  # 12/04 rename StackOT -> CellLapse (display only)
mpl.use("Agg"); from matplotlib.figure import Figure; import pandas as pd
NAME, SCRIPT = sys.argv[1], sys.argv[2]; OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/FINAL_v5"; os.makedirs(OUT, exist_ok=True)
_sv = Figure.savefig
def savefig(self, fname, *a, **k):
    ext = str(fname).rsplit(".", 1)[-1]; f = f"{OUT}/{NAME}.{ext}"; _sv(self, f, *a, **k); print("SAVED", f)
    if ext == "pdf":
        k2 = {x: v for x, v in k.items() if x != "dpi"}
        with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "stackot"}): _sv(self, f"{OUT}/{NAME}.svg", **k2)
Figure.savefig = savefig
_csv = pd.DataFrame.to_csv
def to_csv(self, path=None, *a, **k):
    if isinstance(path, str) and "HANDOFF_20261126" in os.path.abspath(path): path = f"{OUT}/{NAME}_source.csv"
    return _csv(self, path, *a, **k)
pd.DataFrame.to_csv = to_csv
os.chdir(os.path.dirname(os.path.abspath(SCRIPT))); sys.argv = [SCRIPT] + sys.argv[3:]; runpy.run_path(SCRIPT, run_name="__main__")
