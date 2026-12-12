# fig_courses_v7.py -- 2026-12-06: Supplementary Fig. 1 redrawn for the six time courses of the paper (blood-vessel, inner-ear, epicardioid,
# hESC to endothelium, fetal lung, fetal adrenal). Blood-vessel and inner-ear: same cached coordinates as fig_courses_v5.py. The four other courses:
# measured cells from the assembled caches of the confirmation runs (interp_gen/confirm/sealed/interp_confirm_cache_20261124.tar, *_base),
# at most 2,000 cells per time point (RandomState 0); log1p CP10k; ribosomal, mitochondrial and hemoglobin genes dropped; 2,000 HVG; scaled (max 10);
# 50 PCs; 15 neighbours; UMAP (random_state 0). Display only, no score changes.
import sys; sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, pandas as pd, json, scipy.sparse as sp, anndata as ad, scanpy as sc
from userstyle import user_style, check_text
from naturestyle import umap_axes
user_style(); mpl.rcParams["svg.fonttype"] = "none"
F_ = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/"; OUT = F_ + "FINAL_v7/SuppFig1_five_courses"; SRC = []
C = "/u/scratch/a/amwang/suppfig1_cache/cache/"
UD = pd.read_csv(F_ + "fig1_data_panels_redraw_umap_source.csv")
_u = pd.read_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0)
_m = (UD.course == "Blood-vessel organoid") & UD.cell.isin(_u.index)
UD.loc[_m, "umap1"] = _u.loc[UD.cell[_m], "UMAP_1"].values; UD.loc[_m, "umap2"] = -_u.loc[UD.cell[_m], "UMAP_2"].values; UD = UD[_m | (UD.course != "Blood-vessel organoid")]
def course(code):
    o = pd.read_csv(C + f"{code}_base/obs.csv", index_col=0); z = np.load(C + f"{code}_base/counts_csr.npz")
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])); g = json.load(open(C + f"{code}_base/genes.json"))
    g = g["genes"] if isinstance(g, dict) else g
    rs = np.random.RandomState(0); keep = np.concatenate([rs.choice(np.where(o.day.values == d)[0], min(2000, int((o.day.values == d).sum())), replace=False) for d in sorted(o.day.unique())])
    a = ad.AnnData(X[keep].astype(np.float32), obs=o.iloc[keep].copy()); a.var_names = pd.Index([str(x) for x in g]); a.var_names_make_unique()
    a = a[:, ~a.var_names.str.match(r"^(RPL|RPS|MT-|HB[ABDEGMQZ])")].copy()
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); sc.pp.highly_variable_genes(a, n_top_genes=2000); a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10); sc.tl.pca(a, n_comps=50, random_state=0); sc.pp.neighbors(a, n_neighbors=15, random_state=0); sc.tl.umap(a, random_state=0)
    return pd.DataFrame({"umap1": a.obsm["X_umap"][:, 0], "umap2": a.obsm["X_umap"][:, 1], "day": a.obs.day.values})
UM = [("Blood-vessel organoid", None, "Day"), ("Inner-ear organoid", None, "Day"), ("Epicardioid", "epi", "Day"),
      ("hESC to endothelium", "mcc", "Day"), ("Fetal lung", "lung", "Week"), ("Fetal adrenal", "adr", "Week")]
W, H = 7.2, 4.6; fig = plt.figure(figsize=(W, H)); cmap = mpl.colormaps["viridis"]; rs_ = np.random.RandomState(0)
wG, hG = 0.205, 0.33; XG = [0.04, 0.375, 0.71]; YG = [0.56, 0.08]
TG = {"Blood-vessel organoid": "Blood vessel organoid", "Inner-ear organoid": "Inner ear organoid"}
for k, (lab, code, unit) in enumerate(UM):
    d = UD[UD.course == lab][["umap1", "umap2", "day"]] if code is None else course(code)
    ax = fig.add_axes([XG[k % 3], YG[k // 3], wG, hG])
    days = sorted(d.day.unique()); dc = {x: cmap(i / max(len(days) - 1, 1)) for i, x in enumerate(days)}; o = rs_.permutation(len(d)); U = d[["umap1", "umap2"]].values
    ax.scatter(U[o, 0], U[o, 1], c=[dc[x] for x in d.day.values[o]], s=1.2, lw=0, rasterized=True)
    c_ = (U.min(0) + U.max(0)) / 2; h_ = (U.max(0) - U.min(0)) / 2 * 1.06; ax.set_xlim(c_[0] - h_[0], c_[0] + h_[0]); ax.set_ylim(c_[1] - h_[1], c_[1] + h_[1])
    umap_axes(ax, frac=0.16, fs=9); ax.set_title(TG.get(lab, lab), loc="left", pad=6)
    hd = [mpl.lines.Line2D([], [], marker="o", ls="", color=dc[x], ms=5, label=f"{x:g}" if isinstance(x, (int, float, np.integer, np.floating)) else str(x)) for x in days]
    ax.legend(handles=hd, title=unit, title_fontsize=9, fontsize=8.5, loc="center left", bbox_to_anchor=(1.03, 0.5), handletextpad=0.0, labelspacing=0.08, borderaxespad=0.0, borderpad=0.0, alignment="left")
    for x in days: SRC.append(dict(panel="Supplementary Fig. 1", condition=lab, time_point=x, unit=unit.lower(), n_cells_shown=int((d.day == x).sum())))
fig.canvas.draw(); print("check_text", check_text(fig))
for e in ("png", "pdf", "svg"): fig.savefig(OUT.replace("FINAL_v7/", "FINAL_v7/svg/") + ".svg" if e == "svg" else OUT + "." + e, dpi=300)
pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, len(SRC))
