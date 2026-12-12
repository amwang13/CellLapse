# fig1_overview.py -- new main Fig. 1 (registry 112): principle + headline.
#   a, b : the authors' drawings (concept, architecture), cropped from FIGURES/user_fig1_concept_white.png; replace with the originals in Illustrator.
#   c    : blood-vessel organoid, day 5 withheld; d: all six withheld days pooled (11/29 11:50) (leave-one-day-out, seed 42). c (11/29 04:20, user: UMAP back): pooled embeddings, no batch correction,
#          row 1 expression, row 2 detected yes/no; d, share of cells in which each gene is detected, generated vs measured (half B of day 5).
#          CDH5 histogram moved to Fig. 4b (fig5_usable_cells.py).
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from userstyle import user_style, US, CT, panel, check_text, tint
from naturestyle import umap_axes
user_style()
HF = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"; src = []
W, H = 7.2, 7.30; fig = plt.figure(figsize=(W, H))
def ax_in(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
# ---------------------------------------------------------------- a, b drawings
ya = H - 0.25
for img, x, w, L in (("user_concept_A.png", 0.15, 3.55, "a"), ("user_arch_D.png", 3.85, 3.25, "b")):
    im = Image.open(HF + "FIGURES/" + img); h = w * im.size[1] / im.size[0]; a = ax_in(x, ya - h - 0.05, w, h); a.imshow(im); a.axis("off")
    panel(fig, L.upper(), (x - 0.12) / W, (ya + 0.05) / H)
# ---------------------------------------------------------------- c: one pooled embedding per row, no batch correction (fig1c_jointpca_extract.py, fig1c_jointbin_extract.py)
#   day 5 withheld, Squidiff's 500 genes, 1,500 cells per population; pooled z-score, PCA 50, UMAP; row 1 log expression, row 2 detected (>= tau) yes/no
Z = np.load(HF + "RESULTS/usable_cells/vasc_hold5.npz", allow_pickle=True)
M = ["Measured", "StackOT", "Squidiff", "OT-CFM", "scNODE"]; COL = {"Measured": US["ink"], "StackOT": US["model"], "Squidiff": US["squidiff"], "OT-CFM": US["otcfm"], "scNODE": US["scnode"]}
SQB = "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/scratch_backup_20261128/interp_gen_sq/g500/vasc_hold5/"
_aux = np.load(SQB + "aux.npz", allow_pickle=True); sq_g = _aux["hvg"]; assert (Z["genes"][sq_g] == _aux["hvg_names"]).all(); SQ = np.load(SQB + "seed42/gen2.npz")["path_flank_nonoise"]
DET = {m: (Z[f"{m}|gidx"], Z[f"{m}|det"]) for m in M if m not in ("Measured", "Squidiff")}; DET["Squidiff"] = (sq_g, (SQ >= Z["tau"][sq_g]).mean(0))
# 11/29 11:50 (user: day 5 alone is not representative): d pools all six withheld days (fig4_pooled_extract.py). Per gene, detection shares are averaged over the
#   withheld days in which the method outputs the gene, weighted by cell number, for the method and for the measured cells (half B) of the same days.
P6 = np.load(HF + "RESULTS/usable_cells/vasc_pooled6.npz", allow_pickle=True); DAYS6 = [3, 4, 5, 6, 7, 14]; DETP = {}
# each point = one gene on one withheld day (pooling shares over days first would let over- and under-estimates cancel); error = mean over the six days of the
# per-day mean absolute difference
for m in M[1:]:
    xs, ys, es = [], [], []
    for d in DAYS6:
        gi_ = P6[f"{m}|{d}|gidx"].astype(int); a_ = P6[f"Measured|{d}|det"][gi_]; b_ = P6[f"{m}|{d}|det"]; xs.append(a_); ys.append(b_); es.append(float(np.abs(b_ - a_).mean()))
    DETP[m] = (np.concatenate(xs), np.concatenate(ys), es)
ORDER = ["PSC", "Mesoderm", "Endo", "Mural", "NC", "Epi-1", "Epi-2"]
L0 = 0.62; s = 1.14; gx = 0.18; yr = 3.18; rsU = np.random.RandomState(0)
# 12/08 (user: keep the pairwise view, it separates the generators best; drop Squidiff; measured cells grey, generated in colour;
#   first panel the other half of the measured cells as the ceiling; add every withheld day so one day is not taken on trust).
#   Data: REVISION_20261208/SCRIPTS/fig1c_final_extract.py -- one draw of measured cells per day reused by every population of that
#   day (the previous extractor redrew them inside its per-method loop, so its panels did not share their measured cells); each pair
#   in its own space (500 genes, per-gene z-score on the pair clipped at 10, PCA 50, UMAP); the four embeddings of the shown day are
#   brought onto the first panel's measured cells by a similarity transform fitted on those measured cells alone, which leaves every
#   distance ratio inside a panel unchanged and only removes each run's arbitrary orientation.
#   Squidiff is not drawn here: its cells lie far enough from the measured population to set the scale of any shared fit; it is
#   compared quantitatively in d. Grey and colour are drawn in one shuffled pass, never grey first and colour on top, so a population
#   that sits among the measured cells reads as a mixture and one that merely covers them reads as a solid block.
RVD = HF + "REVISION_20261208/"
FZ = np.load(RVD + "RESULTS/fig1c_final.npz", allow_pickle=True)
FT = pd.read_csv(RVD + "RESULTS/fig1c_final.csv")
SHOWD = 5; CEILK = "Measured, other half"
CORD = [CEILK, "CellLapse", "OT-CFM", "scNODE"]
CCOL = {CEILK: US["ink"], "CellLapse": US["model"], "OT-CFM": US["otcfm"], "scNODE": US["scnode"]}
CTIT = {CEILK: "Measured cells,\nthe other half", "CellLapse": "CellLapse", "OT-CFM": "OT-CFM", "scNODE": "scNODE"}
F5 = FT[FT.day == SHOWD].set_index("panel")
_all = np.vstack([FZ[f"{k}|{t}"] for k in CORD for t in ("meas", "gen")])
_lo = _all.min(0) - np.ptp(_all, 0) * 0.03; _hi = _all.max(0) + np.ptp(_all, 0) * 0.03
for j, k in enumerate(CORD):
    x = L0 + j * (s + gx); a = ax_in(x, yr, s, s)
    a.set_xlim(_lo[0], _hi[0]); a.set_ylim(_lo[1], _hi[1])
    A_, B_ = FZ[f"{k}|meas"], FZ[f"{k}|gen"]
    U_ = np.vstack([A_, B_]); C_ = np.array([US["grey"]] * len(A_) + [CCOL[k]] * len(B_))
    o = rsU.permutation(len(U_)); a.scatter(U_[o, 0], U_[o, 1], s=1.5, c=C_[o], lw=0, rasterized=True)
    umap_axes(a, labels=(j == 0), frac=0.16)
    fig.text((x + s / 2) / W, (yr + s + 0.06) / H, CTIT[k], fontsize=10, fontweight="bold", color=CCOL[k], va="bottom", ha="center", linespacing=1.25)
    fig.text((x + s / 2) / W, (yr - 0.30) / H, f"reaches {F5.loc[k, 'reach']*100:.0f}% of\nthe real cells\nmixes {F5.loc[k, 'mixing']:.2f}",
             fontsize=9, color=CCOL[k], va="top", ha="center", linespacing=1.3)
    src.append(dict(panel="c", population=k, n_measured=len(A_), n_generated=len(B_), day=SHOWD,
                    reach=F5.loc[k, "reach"], mixing=F5.loc[k, "mixing"], alignment_disparity=F5.loc[k, "alignment_disparity"]))
# fifth slot: the same reach on every day the course allows to be withheld, so the day drawn on the left is not taken on trust
xa = L0 + 4 * (s + gx); a = ax_in(xa + 0.34, yr + 0.06, s - 0.30, s - 0.10)
[a.spines[t].set_visible(False) for t in ("top", "right")]
RC = FT.pivot_table(index="day", columns="panel", values="reach"); _d = list(RC.index); _x = np.arange(len(_d))
for k in CORD:
    a.plot(_x, RC[k].values * 100, "-o", color=CCOL[k], lw=1.2, ms=3.0, mec="none", ls="--" if k == CEILK else "-", zorder=3 if k == "CellLapse" else 2)
a.axvline(_d.index(SHOWD), color=US["grid"], lw=4.0, zorder=0)
a.set_xticks(_x); a.set_xticklabels([str(v) for v in _d], fontsize=9); a.set_ylim(-4, 104); a.set_yticks([0, 50, 100]); a.tick_params(labelsize=9, length=3)
a.set_xlabel("Day withheld", fontsize=9, labelpad=2); a.set_ylabel("% of real cells reached", fontsize=9, labelpad=2)
fig.text((xa + 0.30 + (s - 0.34) / 2) / W, (yr + s + 0.06) / H, "All withheld days", fontsize=9.5, fontweight="bold", color=US["ink"], va="bottom", ha="center")
for _dd in _d:
    _r = FT[FT.day == _dd].set_index("panel")
    src.append(dict(panel="c-right", day=_dd, **{f"reach_{kk}": _r.loc[kk, "reach"] for kk in CORD}))
yr1 = yr + s - 1.20 - 0.10
panel(fig, "C", 0.03, (yr1 + s + 0.42) / H)
# ---------------------------------------------------------------- d: detection share of every gene, three generators
yd = 0.62; sd = 1.36; dw = 1.36; dg = 0.30
for j, m in enumerate(M[1:]):
    x = L0 + j * (dw + dg); a = ax_in(x, yd, dw, sd); xv, yv, es = DETP[m]; gi = xv; o_ = np.random.RandomState(1).permutation(len(xv))[:40000]
    a.scatter(xv[o_], yv[o_], s=1.0, color=COL[m], alpha=0.2, lw=0, rasterized=True); a.plot([0, 1], [0, 1], "--", color=US["ink"], lw=0.9, zorder=3)
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"]); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
    mad = float(np.mean(es)); a.text(0.97, 0.04, f"error {mad:.2f}", transform=a.transAxes, ha="right", va="bottom", fontsize=9.5, color=COL[m])
    if j == 0: a.set_ylabel("Generated cells")
    src.append(dict(panel="d", population=m, n_gene_day_pairs=len(gi), n_points_drawn=len(o_), mean_abs_difference_detection_mean_of_days=mad, **{f"day{d}": e for d, e in zip(DAYS6, es)}))
fig.text((L0 + 2 * dw + 1.5 * dg) / W, (yd - 0.30) / H, "Share of cells with the gene detected, measured cells", ha="center", va="top", fontsize=10)
panel(fig, "D", 0.03, (yd + sd + 0.30) / H)
DISP = {"StackOT": "CellLapse"}
for j, m in enumerate(M[1:]): fig.text((L0 + j * (dw + dg)) / W, (yd + sd + 0.06) / H, DISP.get(m, m), fontsize=11, fontweight="bold", color=COL[m], va="bottom")
pd.DataFrame(src).to_csv(HF + "FIGURES/fig1_overview_source.csv", index=False); fig.canvas.draw(); print(check_text(fig))
fig.savefig(HF + "FIGURES/fig1_overview.png", dpi=300); fig.savefig(HF + "FIGURES/fig1_overview.pdf"); fig.savefig(HF + "FIGURES/fig1_overview.svg")
