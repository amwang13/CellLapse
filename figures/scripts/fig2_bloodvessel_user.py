# fig2_bloodvessel_user.py -- blood-vessel organoid figure in the user's style (userstyle.py), 2026-11-27. Same data and numbers as fig2_bloodvessel_redraw.py.
# Kept: A marker UMAPs (stored Seurat UMAP), B observed / generated / error heat maps of 50 marker genes, C error per program, D genes better than linear.
# Dropped for space (fonts >= 9 pt): dot plot (shown in the usable-cells figure), bootstrap histogram (interval quoted in D), dendrogram.
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
import sys; sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
from userstyle import user_style, US, CT, panel, check_text, tint
user_style()
import os, pandas as pd

BLUE = "#1860A8"; FS = 7
ROOT = "/u/project/xyang123/amwang/project/BarbaraCell"
D = ROOT + "/OrganoDynaSim_v2/figure_package/data/"
H5 = ROOT + "/OrganoDynaSim_v2/differentiation/data/invitro_for_stack.h5ad"
OUT = ROOT + "/HANDOFF_20261126/FIGURES/fig2_bloodvessel_user"
CACHE = "/u/scratch/a/amwang/fig2_bv_cache/cells.pkl"
UGENES = ["CDH5", "PECAM1", "PDGFRB", "TAGLN", "POU5F1", "PDGFRA"]
DGENES = ["KDR", "CDH5", "PECAM1", "TIE1", "FLT1", "MEF2C", "NRP1", "SOX17", "KRT19", "KRT8", "EPCAM", "CDH1", "KRT18", "PDGFRB",
          "PAX3", "POU5F1", "SOX2", "LIN28A"]
POPS = ["PSC", "Mesoderm", "Endo", "Mural", "NC", "Epi-1", "Epi-2"]

# ---------------------------------------------------------------- measured cells (A, B, G)
if not os.path.exists(CACHE):
    import scanpy as sc
    a = sc.read_h5ad(H5)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    genes = sorted(set(UGENES + DGENES))
    expr = pd.DataFrame(a[:, genes].X.toarray() if hasattr(a.X, "toarray") else a[:, genes].X, index=a.obs_names, columns=genes)
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    h = a[:, a.var.highly_variable].copy()
    ct = a.obs["cell_type"].astype(str).values
    Xh = h.X.toarray() if hasattr(h.X, "toarray") else h.X
    pb = pd.DataFrame({p: Xh[ct == p].mean(0) for p in POPS}, index=h.var_names)      # per-population mean, 2,000 variable genes
    sc.pp.scale(h, max_value=10); sc.tl.pca(h, n_comps=30, random_state=0)
    sc.pp.neighbors(h, n_neighbors=15, random_state=0); sc.tl.umap(h, random_state=0)
    cells = expr.copy(); cells["UMAP1"] = h.obsm["X_umap"][:, 0]; cells["UMAP2"] = h.obsm["X_umap"][:, 1]
    cells["cell_type"] = ct; cells["day"] = a.obs["day"].values
    pd.to_pickle(dict(cells=cells, pb=pb), CACHE)
c = pd.read_pickle(CACHE); cells, pb = c["cells"], c["pb"]

# ---------------------------------------------------------------- marker tables (C-F)
traj = pd.read_csv(D + "marker_gene_trajectories.csv"); real = pd.read_csv(D + "marker_gene_real_by_day.csv")
anch = pd.read_csv(D + "marker_gene_anchor_days.csv")
assert set(traj.config) == {"P2d_K2_D6D14"} and set(anch.config) == {"P2d_K2_D6D14"}
SETS = [("PSC", "Pluripotent"), ("Mesoderm", "Mesoderm"), ("Endothelial", "Endothelial"), ("Mural", "Mural"), ("Epithelial", "Epithelial"),
        ("NeuralCrest", "Neural crest"), ("VascCurated", "Vascular"), ("Stress", "Stress")]
assert set(real.gene_set) == set(s for s, _ in SETS), set(real.gene_set)
gs_of = {}; order = []
for s, lab in SETS:                                   # a gene listed in two sets (SOX17) is kept in the first one only -> 51 genes
    for g in real[(real.gene_set == s) & (real.day == 0)].gene:
        if g not in gs_of and g != "PHOX2B": gs_of[g] = lab; order.append(g)   # PHOX2B removed (user, 2026-11-27): measured mean <= 0.002 on every day, z-score undefined in practice
assert len(order) == 50, len(order)
DAYS = [0, 3, 4, 5, 6, 7, 14, 21]; SEQ = [0, 6, 14, 21]; HELD = [3, 4, 5, 7]
obs = real.drop_duplicates(["day", "gene"]).pivot(index="gene", columns="day", values="real_mean").loc[order, DAYS]
pa = anch.drop_duplicates(["anchor_day", "gene"]).pivot(index="gene", columns="anchor_day", values="pred_mean")
ph = traj.drop_duplicates(["held_out_day", "gene"]).pivot(index="gene", columns="held_out_day", values="pred_mean")
pred = pd.concat([pa, ph], axis=1).loc[order, DAYS]
# relative expression = per-gene z-score with the mean and s.d. of the MEASURED day means (8 days); same scaling for prediction
mu = obs.mean(1); sd = obs.std(1, ddof=0).replace(0, 1)
zo = obs.sub(mu, axis=0).div(sd, axis=0); zp = pred.sub(mu, axis=0).div(sd, axis=0); err = (zp - zo).abs()
# baselines, built from the measured values on the sequenced days only
lin = pd.DataFrame({d: [np.interp(d, SEQ, obs.loc[g, SEQ].values) for g in order] for d in HELD}, index=order)
NEAR = {3: 0, 4: 6, 5: 6, 7: 6}                       # day 3 is equidistant from 0 and 6; the earlier day is used
near = pd.DataFrame({d: obs[NEAR[d]] for d in HELD}); 
zlin = lin.sub(mu, axis=0).div(sd, axis=0); znear = near.sub(mu, axis=0).div(sd, axis=0)
prog = pd.Series(gs_of).loc[order]
# lineage mean: one constant per program = mean relative expression of the program's genes over the four sequenced days
zlm = pd.DataFrame({d: zo[SEQ].mean(1).groupby(prog).transform("mean") for d in HELD})
e_mod = err[HELD].mean(1); e_lin = (zlin - zo[HELD]).abs().mean(1); e_near = (znear - zo[HELD]).abs().mean(1); e_lm = (zlm - zo[HELD]).abs().mean(1)
win = e_mod < e_lin                                   # per gene: mean absolute error over held-out days 3,4,5,7, model < linear
nwin = int(win.sum()); print("genes better than linear:", nwin, "of", len(win))
labs = [l for _, l in SETS]
perprog = pd.DataFrame({"model": e_mod.groupby(prog).mean(), "lineage_mean": e_lm.groupby(prog).mean(), "nearest_day": e_near.groupby(prog).mean(),
                        "linear": e_lin.groupby(prog).mean(), "pct_better": 100 * win.groupby(prog).mean(), "n_better": win.groupby(prog).sum(),
                        "n_genes": win.groupby(prog).size()}).loc[labs]
print(perprog.round(3))
rs = np.random.RandomState(0); w = win.values.astype(float)
boot = 100 * w[rs.randint(0, len(w), size=(10000, len(w)))].mean(1); lo, hi = np.percentile(boot, [2.5, 97.5])
print("bootstrap 95%% interval: %.1f-%.1f, observed %.1f" % (lo, hi, 100 * w.mean()))

# ---------------------------------------------------------------- figure (absolute grid in inches)
W, H = 7.2, 9.7; fig = plt.figure(figsize=(W, H))
def AX(x0, y0, x1, y1): return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
def it(ax, axis="y"):
    for t in (ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()): t.set_fontstyle("italic")
_u = pd.read_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0); _n = int(cells.index.isin(_u.index).sum()); print("stored UMAP matched cells:", _n, "of", len(cells)); assert _n == len(cells)
cells["UMAP1"] = _u.loc[cells.index, "UMAP_1"].values; cells["UMAP2"] = -_u.loc[cells.index, "UMAP_2"].values
x0, x1 = cells.UMAP1.min(), cells.UMAP1.max(); y0, y1 = cells.UMAP2.min(), cells.UMAP2.max(); dx, dy = x1 - x0, y1 - y0
# A: cell types + six markers on the stored UMAP
TX = [0.42 + i * 1.70 for i in range(4)]; TW = 1.30; ROWY = [(8.62, 9.47), (7.38, 8.23)]
def tile(col, row, title, italic=True):
    ax = AX(TX[col], ROWY[row][0], TX[col] + TW, ROWY[row][1]); ax.set_xlim(x0 - 0.19 * dx, x1 + 0.02 * dx); ax.set_ylim(y0 - 0.04 * dy, y1 + 0.04 * dy); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    from naturestyle import umap_axes; umap_axes(ax, frac=0.17, fy=0.23, fs=9, ox=0.10, oy=0.02)
    ax.set_title(title, fontstyle="italic" if italic else "normal", fontsize=10.5, pad=2); return ax
ax = tile(0, 0, "Cell types", italic=False); rs = np.random.RandomState(0); o = rs.permutation(len(cells))
ax.scatter(cells.UMAP1.values[o], cells.UMAP2.values[o], c=[CT[t] for t in cells.cell_type.values[o]], s=0.6, linewidths=0, rasterized=True)
hl = [mpl.lines.Line2D([], [], marker="o", ls="", ms=6, mfc=CT[p], mec="none") for p in POPS]
fig.legend(hl, POPS, loc="upper left", bbox_to_anchor=((TX[0] + 0.05) / W, 8.44 / H), handletextpad=0.2, labelspacing=0.22, borderpad=0, fontsize=9.5)
for i, g in enumerate(UGENES):
    ax = tile(1 + i % 3, i // 3, g); o = np.argsort(cells[g].values, kind="stable")
    s = ax.scatter(cells.UMAP1.values[o], cells.UMAP2.values[o], c=cells[g].values[o], s=0.6, cmap="viridis", linewidths=0, rasterized=True, vmin=0, vmax=np.percentile(cells[g], 99.5))
    cax = AX(TX[1 + i % 3] + TW + 0.04, ROWY[i // 3][0] + 0.15, TX[1 + i % 3] + TW + 0.10, ROWY[i // 3][0] + 0.80); cb = fig.colorbar(s, cax=cax); cb.outline.set_visible(False)
    vm = np.percentile(cells[g], 99.5); top = np.floor(vm) if vm >= 1 else np.floor(vm * 10) / 10; cb.set_ticks([0, top]); cb.set_ticklabels(["0", "%g" % top]); cb.ax.tick_params(labelsize=9, length=2.5, pad=2)
# B: heat maps
labs_ = labs; sizes = prog.groupby(prog, sort=False).size().loc[labs_].values; bounds = np.cumsum(sizes); HY0, HY1, HW = 0.98, 6.67, 1.08; HX = [0.88, 1.98, 3.08]; axC = []
for j, (M, ttl, cm, vmin, vmax) in enumerate([(zo, "Observed", "RdBu_r", -2, 2), (zp, "StackOT", "RdBu_r", -2, 2), (err, "Error", "RdYlGn_r", 0, 2)]):
    ax = AX(HX[j], HY0, HX[j] + HW, HY1); axC.append(ax); im = ax.imshow(M.values, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    for b in bounds[:-1]: ax.axhline(b - 0.5, color="white", lw=2.0)
    ax.set_xticks(range(8)); ax.set_xticklabels(["0", "3", "4", "5", "6", "7", "\n14", "21"], fontsize=9); ax.tick_params(length=2.5, pad=2)
    for k, t in enumerate(ax.get_xticklabels()): t.set_fontweight("bold" if DAYS[k] in HELD else "normal")
    if j == 0: ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=9); it(ax)
    else: ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(ttl, fontsize=10.5, pad=4, color=US["model"] if j == 1 else US["ink"])
    if j in (0, 2):
        cx0, cx1 = (HX[0] + 0.35, HX[1] + HW - 0.35) if j == 0 else (HX[2] + 0.12, HX[2] + HW - 0.12)
        cax = AX(cx0, 0.36, cx1, 0.44); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9, length=2.5, pad=2)
        cb.set_ticks([-2, -1, 0, 1, 2] if j == 0 else [0, 1, 2]); cb.set_label("Relative expression" if j == 0 else "Absolute error", fontsize=9.5, labelpad=2)
st = np.r_[0, bounds[:-1]]
for lab, s0, n in zip(labs_, st, sizes): axC[2].text(8.0 - 0.3, s0 + n / 2 - 0.5, lab, va="center", ha="left", fontsize=9.5, clip_on=False)
fig.text((HX[2] + HW + 0.12) / W, 0.72 / H, "Day (bold: generated)", fontsize=9.5, ha="left", va="center")
# C: mean error per program
RX0, RX1 = 5.92, 7.10; axD = AX(RX0, 4.92, RX1, 6.32); x = np.arange(len(labs_))
axD.bar(x, perprog.model, width=0.7, color=tint(US["model"]), edgecolor=US["model"], linewidth=1.0, label="StackOT", zorder=1)
for k_, l_ in enumerate(labs_):
    v_ = e_mod[(prog == labs[k_]).values].values; axD.scatter(k_ + (np.random.RandomState(k_).rand(len(v_)) - 0.5) * 0.36, v_, s=9, color=US["model"], edgecolor="white", linewidth=0.4, zorder=2, clip_on=False)
axD.plot(x, perprog.lineage_mean, "_", ms=8, mew=2.0, color=US["ink"], label="Program mean", zorder=3)
axD.plot(x, perprog.nearest_day, "o", ms=4, mfc="white", mec=US["ink"], mew=0.9, label="Nearest day", zorder=3)
axD.set_xticks(x); axD.set_xticklabels(labs_, rotation=90, fontsize=9); axD.set_ylabel("Error, generated days"); axD.set_ylim(0, max(2.0, float(np.ceil(e_mod.max() * 2) / 2))); axD.set_yticks([0, 1, 2]); axD.set_yticklabels(["0", "1", "2"])
hD, lD = axD.get_legend_handles_labels(); oo = [lD.index(k) for k in ("StackOT", "Program mean", "Nearest day")]
fig.legend([hD[k] for k in oo], [lD[k] for k in oo], loc="lower left", bbox_to_anchor=((RX0 - 0.05) / W, 6.38 / H), handletextpad=0.4, labelspacing=0.2, borderpad=0, handlelength=1.0, fontsize=9.5)
# D: share of genes better than linear interpolation
axE = AX(RX0, 1.40, RX1, 3.17); xe = np.arange(len(labs_) + 1); allpct = 100 * nwin / len(win)
axE.vlines(xe[:-1], 0, perprog.pct_better, color=US["model"], lw=1.6, zorder=1); axE.scatter(xe[:-1], perprog.pct_better, s=30, color=US["model"], edgecolor="white", linewidth=0.5, zorder=3, clip_on=False)
axE.vlines(xe[-1], 0, allpct, color=US["ink"], lw=1.6, zorder=1); axE.scatter(xe[-1], allpct, s=34, color=US["ink"], edgecolor="white", linewidth=0.5, zorder=3); axE.plot([xe[-1], xe[-1]], [lo, hi], color=US["ink"], lw=3.0, alpha=0.25, zorder=0); axE.axhline(50, color=US["dgrey"], lw=1.0, ls="--", zorder=0)
axE.set_xticks(xe); axE.set_xticklabels(labs_ + ["All genes"], rotation=90, fontsize=9); axE.set_ylim(0, 104); axE.set_xlim(-0.6, len(labs_) + 0.6); axE.set_yticks([0, 50, 100]); axE.set_ylabel("Genes better than\nlinear (%)")
fig.text((RX0 - 0.45) / W, 3.29 / H, "All genes: %d of %d\n(95%% interval %.0f–%.0f%%)" % (nwin, len(win), lo, hi), fontsize=9.5, ha="left", va="bottom")
for s_, x_, y_ in (("A", 0.05, 9.65), ("B", 0.05, 7.12), ("C", 5.22, 7.12), ("D", 5.22, 4.04)): panel(fig, s_, x_ / W, y_ / H)
fig.canvas.draw(); print(check_text(fig)); fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf", dpi=300)
# ---------------------------------------------------------------- source data
rows = []
for g in order:
    for d in DAYS:
        rows.append(dict(panel="B", program=gs_of[g], gene=g, day=d, generated_day=d in HELD, observed_mean=obs.loc[g, d], predicted_mean=pred.loc[g, d], observed_z=zo.loc[g, d], predicted_z=zp.loc[g, d], abs_error_z=err.loc[g, d],
                         linear_z=zlin.loc[g, d] if d in HELD else np.nan, nearest_day_z=znear.loc[g, d] if d in HELD else np.nan, program_mean_z=zlm.loc[g, d] if d in HELD else np.nan))
for g in order: rows.append(dict(panel="D_gene", program=gs_of[g], gene=g, err_model=e_mod[g], err_linear=e_lin[g], err_nearest_day=e_near[g], err_program_mean=e_lm[g], model_better_than_linear=bool(win[g])))
for l in labs_:
    r = perprog.loc[l]; rows.append(dict(panel="C_D_program", program=l, err_model=r.model, err_program_mean=r.lineage_mean, err_nearest_day=r.nearest_day, err_linear=r.linear, pct_better=r.pct_better, n_better=r.n_better, n_genes=r.n_genes))
rows.append(dict(panel="D_all", program="All genes; bootstrap of 50 genes, 10000 resamples, seed 0", pct_better=allpct, n_better=nwin, n_genes=len(win), boot_lo95=lo, boot_hi95=hi))
pd.DataFrame(rows).to_csv(OUT + "_source.csv", index=False); print("saved")
