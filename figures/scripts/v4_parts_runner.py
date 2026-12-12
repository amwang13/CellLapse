# v4_parts_runner.py TAG SCRIPT -- run an existing figure script UNCHANGED except: (1) panel letters (fig.text of one capital letter, bold, size >= 15) are
# not drawn; (2) every figure / csv it saves goes to FIGURES/v4_parts/TAG.* instead of its usual path (nothing in FIGURES or FINAL_v3 is overwritten).
# Used to build the 4-figure layout (v4) by clipping panels from these letter-free vector PDFs. No data is recomputed beyond what the script itself does.
import sys, os, runpy, matplotlib as mpl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import celllapse_rename  # 12/04 rename StackOT -> CellLapse (display only)
mpl.use("Agg"); from matplotlib.figure import Figure; import pandas as pd
TAG, SCRIPT = sys.argv[1], sys.argv[2]; OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/v4_parts"; os.makedirs(OUT, exist_ok=True)
_t = Figure.text
def text(self, x, y, s, *a, **k):
    if isinstance(s, str) and len(s) == 1 and s.isupper() and float(k.get("fontsize", 0) or 0) >= 15 and k.get("fontweight") == "bold": return None
    return _t(self, x, y, s, *a, **k)
Figure.text = text
_sv = Figure.savefig; n = {"i": 0}
def savefig(self, fname, *a, **k):
    ext = str(fname).rsplit(".", 1)[-1]; f = f"{OUT}/{TAG}.{ext}"; _sv(self, f, *a, **k); print("SAVED", f)
Figure.savefig = savefig
_csv = pd.DataFrame.to_csv
def to_csv(self, path=None, *a, **k):
    if isinstance(path, str) and "HANDOFF_20261126" in os.path.abspath(path): path = f"{OUT}/{TAG}_source.csv"
    return _csv(self, path, *a, **k)
pd.DataFrame.to_csv = to_csv
os.chdir(os.path.dirname(os.path.abspath(SCRIPT))); sys.argv = [SCRIPT]; runpy.run_path(SCRIPT, run_name="__main__")
