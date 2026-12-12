# fig2_bloodvessel_redraw.py -- redraw of the data panels of user_fig3_bloodvessel_white.png from stored data (2026-11-27).
# A,B,G: measured cells (invitro_for_stack.h5ad, obs cell_type used as is; UMAP computed here, none was stored with cell ids).
# C-F : figure_package/data/marker_gene_*.csv (config P2d_K2_D6D14; sequenced days 0,6,14,21; held-out days 3,4,5,7).
exec(open("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS/housestyle.py").read()); house_style()
from matplotlib import font_manager as fm
for f in ["arial.ttf","arialbd.ttf","ariali.ttf","arialbi.ttf"]: fm.fontManager.addfont("/u/home/a/amwang/miniconda3/envs/fonts/fonts/"+f)
mpl.rcParams["font.sans-serif"]=["Arial"]
import os, pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram

BLUE = "#1860A8"; FS = 7
ROOT = "/u/project/xyang123/amwang/project/BarbaraCell"
D = ROOT + "/OrganoDynaSim_v2/figure_package/data/"
H5 = ROOT + "/OrganoDynaSim_v2/differentiation/data/invitro_for_stack.h5ad"
OUT = ROOT + "/HANDOFF_20261126/FIGURES/fig2_bloodvessel_redraw"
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

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(7.2, 9.7))
def it(ax, axis="y"):
    for t in (ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()): t.set_fontstyle("italic")

# A: UMAP feature plots
_u = pd.read_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0); _n = int(cells.index.isin(_u.index).sum()); print("stored UMAP matched cells:", _n, "of", len(cells)); assert _n == len(cells)
cells["UMAP1"] = _u.loc[cells.index, "UMAP_1"].values; cells["UMAP2"] = -_u.loc[cells.index, "UMAP_2"].values   # authors' stored Seurat UMAP (reduction "umap"), y axis flipped as in the earlier figure
cen = cells.groupby("cell_type")[["UMAP1", "UMAP2"]].median()
x0, x1 = cells.UMAP1.min(), cells.UMAP1.max(); y0, y1 = cells.UMAP2.min(), cells.UMAP2.max(); dx, dy = x1 - x0, y1 - y0
axA = []
OFF = {"PSC": (0, -8, "center"), "Mesoderm": (0, 7, "center"), "Endo": (0, 7, "center"), "Mural": (0, -8, "center"), "NC": (5, -6, "left"),
       "Epi-1": (-4, 2, "right"), "Epi-2": (4, 5, "left")}
for i, g in enumerate(UGENES):
    ax = fig.add_axes([0.040 + (i % 3) * 0.205, 0.845 - (i // 3) * 0.17, 0.140, 0.125]); axA.append(ax)
    o = np.argsort(cells[g].values, kind="stable")
    s = ax.scatter(cells.UMAP1.values[o], cells.UMAP2.values[o], c=cells[g].values[o], s=0.6, cmap="viridis", linewidths=0, rasterized=True,
                   vmin=0, vmax=np.percentile(cells[g], 99.5))
    for p in POPS:
        ax.plot(cen.loc[p, "UMAP1"], cen.loc[p, "UMAP2"], "o", ms=2.4, mfc="white", mec=HS["ink"], mew=0.6, zorder=5)
        ox, oy, ha = OFF[p]
        ax.annotate(p, (cen.loc[p, "UMAP1"], cen.loc[p, "UMAP2"]), xytext=(ox, oy), textcoords="offset points", fontsize=FS, ha=ha, va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(x0 - 0.10 * dx, x1 + 0.03 * dx); ax.set_ylim(y0 - 0.14 * dy, y1 + 0.08 * dy); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.text(0.0, 1.0, g, transform=ax.transAxes, fontsize=8, fontstyle="italic", va="bottom", ha="left")
    ax.annotate("", xy=(0.24, 0.0), xytext=(0.0, 0.0), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=0.8, color=HS["ink"], shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(0.0, 0.28), xytext=(0.0, 0.0), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=0.8, color=HS["ink"], shrinkA=0, shrinkB=0))
    ax.text(0.27, 0.0, "UMAP 1", transform=ax.transAxes, fontsize=FS, va="center", ha="left")
    ax.text(-0.02, 0.31, "UMAP 2", transform=ax.transAxes, fontsize=FS, va="bottom", ha="center", rotation=90)
    p = ax.get_position(); cax = fig.add_axes([p.x1 + 0.004, p.y0 + 0.03, 0.007, p.height * 0.6])
    cb = fig.colorbar(s, cax=cax); cb.ax.tick_params(labelsize=FS, length=2, pad=1.5); cb.outline.set_linewidth(0.5)
    cb.locator = mpl.ticker.MaxNLocator(3); cb.update_ticks()
    if i % 3 == 2: cb.set_label("log-norm", fontsize=FS, labelpad=2)
letter(fig, axA[0], "A", dx=-0.035, dy=0.012)

# B: dot plot
axB = fig.add_axes([0.715, 0.715, 0.160, 0.255])
frac = pd.DataFrame({p: (cells.loc[cells.cell_type == p, DGENES] > 0).mean() for p in POPS}).loc[DGENES]
mean = pd.DataFrame({p: cells.loc[cells.cell_type == p, DGENES].mean() for p in POPS}).loc[DGENES]
xx, yy = np.meshgrid(range(len(POPS)), range(len(DGENES))); SMAX = 46
sB = axB.scatter(xx.ravel(), yy.ravel(), s=frac.values.ravel() * SMAX, c=mean.values.ravel(), cmap="viridis", edgecolors=HS["ink"], linewidths=0.3, zorder=3)
axB.set_xticks(range(len(POPS))); axB.set_xticklabels(POPS, rotation=45, ha="right", rotation_mode="anchor", fontsize=FS)
axB.set_yticks(range(len(DGENES))); axB.set_yticklabels(DGENES, fontsize=FS); it(axB)
axB.set_xlim(-0.6, len(POPS) - 0.4); axB.set_ylim(len(DGENES) - 0.4, -0.6); axB.grid(True, lw=0.3, color="#DDDDDD", zorder=0); axB.set_axisbelow(True)
p = axB.get_position(); cax = fig.add_axes([p.x1 + 0.012, p.y0 + 0.10, 0.010, p.height - 0.10])
cb = fig.colorbar(sB, cax=cax); cb.ax.tick_params(labelsize=FS, length=2, pad=1.5); cb.set_label("Mean expression (log-norm)", fontsize=FS, labelpad=2); cb.outline.set_linewidth(0.5)
hd = [plt.scatter([], [], s=f * SMAX, fc="white", ec=HS["ink"], lw=0.5) for f in (0.25, 0.5, 1.0)]
fig.legend(hd, ["25%", "50%", "100%"], title="Cells expressing", title_fontsize=FS, fontsize=FS, loc="lower left", bbox_to_anchor=(p.x1 + 0.004, p.y0 - 0.012),
           handletextpad=0.3, labelspacing=0.35, borderpad=0)
letter(fig, axB, "B", dx=-0.075, dy=0.012)

# C: heatmaps
sizes = prog.groupby(prog, sort=False).size().loc[labs].values; bounds = np.cumsum(sizes)
CY0, CH, CW = 0.075, 0.575, 0.133
axC = []
for j, (M, ttl, cm, vmin, vmax) in enumerate([(zo, "Observed", "RdBu_r", -2, 2), (zp, "Predicted (StackOT)", "RdBu_r", -2, 2), (err, "Error", "RdYlGn_r", 0, 2)]):
    ax = fig.add_axes([0.085 + j * (CW + 0.014), CY0, CW, CH]); axC.append(ax)
    im = ax.imshow(M.values, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    for b in bounds[:-1]: ax.axhline(b - 0.5, color="white", lw=1.6)
    for xv in (0.5, 5.5): ax.axvline(xv, color=HS["ink"], lw=0.6, ls="--")          # separates day 0 and days 14, 21 as in the original
    ax.set_xticks(range(8)); ax.set_xticklabels(DAYS, fontsize=FS); ax.tick_params(length=2, pad=1.5)
    for k, t in enumerate(ax.get_xticklabels()): t.set_fontweight("bold" if DAYS[k] in HELD else "normal")
    if j == 0: ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=FS); it(ax)
    else: ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(ttl, fontsize=8, loc="left", pad=3)
    if j == 1: ax.set_xlabel("Day (bold = held out)", fontsize=FS + 0.5, labelpad=2)
    if j in (0, 2):
        pp = ax.get_position(); x0c, wc = (pp.x0 + 0.03, 2 * CW - 0.06) if j == 0 else (pp.x0 + 0.01, CW - 0.02)
        cax = fig.add_axes([x0c, 0.028, wc, 0.007]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=FS, length=2, pad=1.5); cb.outline.set_linewidth(0.5); cb.set_ticks([-2, -1, 0, 1, 2] if j == 0 else [0, 1, 2])
        cb.set_label("Relative expression (z-score)" if j == 0 else "Absolute error", fontsize=FS, labelpad=1.5)
st = np.r_[0, bounds[:-1]]
for lab, s0, n in zip(labs, st, sizes):
    axC[2].text(8.0 - 0.3, s0 + n / 2 - 0.5, lab, rotation=90, va="center", ha="left", fontsize=FS, transform=axC[2].transData, clip_on=False)
letter(fig, axC[0], "C", dx=-0.075, dy=0.012)

# D: mean error per program
RX0, RW, RG = 0.625, 0.135, 0.065
axD = fig.add_axes([RX0, 0.455, RW, 0.18]); x = np.arange(len(labs))
axD.bar(x, perprog.model, width=0.68, color=BLUE, edgecolor="none", label="StackOT", zorder=1)
axD.plot(x, perprog.lineage_mean, "_", ms=9, mew=1.6, color=HS["ink"], label="Lineage mean", zorder=3)
axD.plot(x, perprog.nearest_day, "D", ms=3.6, mfc=HS["grey"], mec=HS["ink"], mew=0.6, label="Nearest day", zorder=3)
axD.set_xticks(x); axD.set_xticklabels(labs, rotation=90, fontsize=FS)
axD.set_ylabel("Mean error, held-out days", fontsize=FS + 0.5); axD.tick_params(axis="y", labelsize=FS)
axD.set_ylim(0, max(perprog[["model", "lineage_mean", "nearest_day"]].values.max() * 1.38, 1))
axD.legend(fontsize=FS, loc="upper left", ncol=1, handletextpad=0.4, labelspacing=0.2, borderpad=0, borderaxespad=0.2, handlelength=1.2)
letter(fig, axD, "D", dx=-0.070, dy=0.008)

# E: share of genes better than linear
axE = fig.add_axes([0.855, 0.455, 0.125, 0.18]); xe = np.arange(len(labs) + 1)
allpct = 100 * nwin / len(win)
axE.bar(xe[:-1], perprog.pct_better, width=0.68, color=BLUE, edgecolor="none"); axE.bar(xe[-1], allpct, width=0.68, color="#143C6B", edgecolor="none")
axE.axhline(50, color=HS["dgrey"], lw=0.7, ls="--", zorder=0)
axE.text(xe[-1], allpct + 2, "%d/%d" % (nwin, len(win)), ha="center", va="bottom", fontsize=FS)
axE.set_xticks(xe); axE.set_xticklabels(labs + ["All genes"], rotation=90, fontsize=FS)
axE.set_ylim(0, 108); axE.set_yticks([0, 25, 50, 75, 100]); axE.tick_params(axis="y", labelsize=FS)
axE.set_ylabel("Genes where StackOT beats\nlinear interpolation (%)", fontsize=FS + 0.5)
letter(fig, axE, "E", dx=-0.085, dy=0.008)

# F: bootstrap
axF = fig.add_axes([RX0, 0.105, RW, 0.18])
step = 100.0 / len(w); edges = np.arange(40 - step / 2, 100 + step, step)
axF.axvspan(lo, hi, color=HS["pale"], zorder=0); axF.hist(boot, bins=edges, color=BLUE, edgecolor="white", linewidth=0.3, zorder=2)
axF.axvline(allpct, color=HS["ink"], lw=1.2, zorder=3); axF.axvline(50, color=HS["dgrey"], lw=0.7, ls="--", zorder=3)
axF.set_xlim(40, 100); axF.set_xlabel("Genes where StackOT beats\nlinear interpolation (%)", fontsize=FS + 0.5); axF.set_ylabel("Bootstrap resamples", fontsize=FS + 0.5)
axF.tick_params(labelsize=FS)
axF.text(0.02, 1.03, "95%% interval %.0f-%.0f%%" % (lo, hi), transform=axF.transAxes, fontsize=FS, va="bottom", ha="left")
letter(fig, axF, "F", dx=-0.070, dy=0.022)

# G: dendrogram of the measured populations (correlation distance between population means over 2,000 variable genes, average linkage)
axG = fig.add_axes([0.830, 0.105, 0.075, 0.18])
Z = linkage(pb.T.values, method="average", metric="correlation")
with plt.rc_context({"lines.linewidth": 1.0}):
    dn = dendrogram(Z, labels=list(pb.columns), orientation="left", ax=axG, color_threshold=0, above_threshold_color=HS["dgrey"])
axG.tick_params(axis="y", labelsize=FS, length=0); axG.tick_params(axis="x", labelsize=FS)
axG.set_xlabel("1 - Pearson r", fontsize=FS + 0.5); axG.spines["left"].set_visible(False); axG.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
letter(fig, axG, "G", dx=-0.035, dy=0.022)

fig.canvas.draw(); print(check_text(fig))
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf", dpi=300)

# ---------------------------------------------------------------- source data
rows = []
for g in order:
    for d in DAYS:
        rows.append(dict(panel="C", program=gs_of[g], gene=g, day=d, held_out=d in HELD, observed_mean=obs.loc[g, d], predicted_mean=pred.loc[g, d],
                         observed_z=zo.loc[g, d], predicted_z=zp.loc[g, d], abs_error_z=err.loc[g, d],
                         linear_z=zlin.loc[g, d] if d in HELD else np.nan, nearest_day_z=znear.loc[g, d] if d in HELD else np.nan,
                         lineage_mean_z=zlm.loc[g, d] if d in HELD else np.nan))
for g in order:
    rows.append(dict(panel="E_gene", program=gs_of[g], gene=g, err_model=e_mod[g], err_linear=e_lin[g], err_nearest_day=e_near[g], err_lineage_mean=e_lm[g],
                     model_better_than_linear=bool(win[g])))
for l in labs:
    r = perprog.loc[l]; rows.append(dict(panel="D_E_program", program=l, err_model=r.model, err_lineage_mean=r.lineage_mean, err_nearest_day=r.nearest_day,
                                         err_linear=r.linear, pct_better=r.pct_better, n_better=r.n_better, n_genes=r.n_genes))
rows.append(dict(panel="E_all", program="All genes", pct_better=allpct, n_better=nwin, n_genes=len(win)))
rows.append(dict(panel="F", program="bootstrap of 50 genes, 10000 resamples, seed 0", pct_better=allpct, boot_lo95=lo, boot_hi95=hi, boot_mean=boot.mean()))
for g in DGENES:
    for p in POPS: rows.append(dict(panel="B", gene=g, population=p, frac_expressing=frac.loc[g, p], mean_lognorm=mean.loc[g, p], n_cells=int((cells.cell_type == p).sum())))
for p in POPS: rows.append(dict(panel="A_label", population=p, UMAP1=cen.loc[p, "UMAP1"], UMAP2=cen.loc[p, "UMAP2"], n_cells=int((cells.cell_type == p).sum())))
cd = 1 - np.corrcoef(pb.T.values)
for i, p in enumerate(pb.columns):
    for j, q in enumerate(pb.columns):
        if i < j: rows.append(dict(panel="G", population=p, population_2=q, correlation_distance=cd[i, j]))
pd.DataFrame(rows).to_csv(OUT + "_source.csv", index=False)
cells[["UMAP1", "UMAP2", "cell_type", "day"] + UGENES].round(4).to_csv(OUT + "_source_panelA_cells.csv.gz")
print("saved")
