# fig_courses_v5.py -- registry 120 (2026-12-04): Supplementary Fig. 1 reduced to the five time courses (measured cells, UMAP coloured by day).
# Panels A-C and E of fig1_data_panels_user.py were earlier-recipe results (OrganoDynaSim_v2/paper_release) and are dropped (user: switch to R1).
# Drawing code of panel D copied unchanged from fig1_data_panels_user.py; same cached coordinates; only the figure height changes.
import sys; sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, pandas as pd
from userstyle import user_style, check_text
from naturestyle import umap_axes
user_style()
F_ = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/"; UCSV = F_ + "fig1_data_panels_redraw_umap_source.csv"; OUT = F_ + "fig_courses_v5"; SRC = []
UM = [("bvo", "Blood-vessel organoid"), ("ie", "Inner-ear organoid"), ("kid", "Kidney organoid"), ("4d", "4-day differentiation"), ("cer", "Cerebral organoid")]
UD = pd.read_csv(UCSV)
_u = pd.read_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0)
_m = (UD.course == "Blood-vessel organoid") & UD.cell.isin(_u.index); print("blood-vessel cells with stored UMAP:", int(_m.sum()), "of", int((UD.course == "Blood-vessel organoid").sum()))
UD.loc[_m, "umap1"] = _u.loc[UD.cell[_m], "UMAP_1"].values; UD.loc[_m, "umap2"] = -_u.loc[UD.cell[_m], "UMAP_2"].values; UD = UD[_m | (UD.course != "Blood-vessel organoid")]
H0, H = 6.6, 3.80; W = 7.2; fig = plt.figure(figsize=(W, H))
cmap = mpl.colormaps["viridis"]; rs_ = np.random.RandomState(0); wG = 0.205; hG = 0.195 * H0 / H; XG = [0.04, 0.375, 0.71]; YG = [0.325 * H0 / H, 0.035 * H0 / H]
TG = {"Blood-vessel organoid": "Blood vessel organoid", "Inner-ear organoid": "Inner ear organoid"}
for k, (code, lab) in enumerate(UM):
    ax = fig.add_axes([XG[k % 3], YG[k // 3], wG, hG]); d = UD[UD.course == lab]
    days = sorted(d.day.unique()); dc = {x: cmap(i / max(len(days) - 1, 1)) for i, x in enumerate(days)}; o = rs_.permutation(len(d)); U = d[["umap1", "umap2"]].values
    ax.scatter(U[o, 0], U[o, 1], c=[dc[x] for x in d.day.values[o]], s=1.5, lw=0, rasterized=True)
    c_ = (U.min(0) + U.max(0)) / 2; h_ = (U.max(0) - U.min(0)) / 2 * 1.06; ax.set_xlim(c_[0] - h_[0], c_[0] + h_[0]); ax.set_ylim(c_[1] - h_[1], c_[1] + h_[1])
    umap_axes(ax, frac=0.16, fs=9); ax.set_title(TG.get(lab, lab), loc="left", pad=6)
    hd = [mpl.lines.Line2D([], [], marker="o", ls="", color=dc[x], ms=6, label=str(x)) for x in days]
    ax.legend(handles=hd, title="Day", title_fontsize=9.5, loc="center left", bbox_to_anchor=(1.04, 0.5), handletextpad=0.0, labelspacing=0.12, borderaxespad=0.0, borderpad=0.0, alignment="left")
    for x in days: SRC.append(dict(panel="Supplementary Fig. 1", condition=lab, day=x, n_cells_shown=int((d.day == x).sum()), source="coordinates in fig1_data_panels_redraw_umap_source.csv and RESULTS/hbvo_seurat_reductions/umap.csv"))
fig.canvas.draw(); print("check_text", check_text(fig))
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf", dpi=300); pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, "rows", len(SRC))
