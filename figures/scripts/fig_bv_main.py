# fig_bv_main.py (2026-11-29, main figure; restores all seven panels of the user's original blood-vessel figure; built on fig2_bloodvessel_user.py)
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
MNEW = os.environ.get("MARKER_SRC", "old") == "new"   # new = current recipe R1, same design (marker_newhead.py; log1p CP10K)
if MNEW: D = ROOT + "/HANDOFF_20261126/RESULTS/marker_newhead/"
H5 = ROOT + "/OrganoDynaSim_v2/differentiation/data/invitro_for_stack.h5ad"
OUT = ROOT + "/HANDOFF_20261126/FIGURES/fig_bv_main"
if MNEW: OUT += "_newhead"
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
assert set(traj.config) == {"R1_D0_6_14_21" if MNEW else "P2d_K2_D6D14"} and set(anch.config) == set(traj.config)
SETS = [("PSC", "Pluripotent"), ("Mesoderm", "Mesoderm"), ("Endothelial", "Endothelial"), ("Mural", "Mural"), ("Epithelial", "Epithelial"),
        ("NeuralCrest", "Neural crest"), ("VascCurated", "Vascular"), ("Stress", "Stress")]
assert set(real.gene_set) == set(s for s, _ in SETS), set(real.gene_set)
gs_of = {}; order = []
for s, lab in SETS:                                   # a gene listed in two sets (SOX17) is kept in the first one only -> 51 genes
    for g in real[(real.gene_set == s) & (real.day == 0)].gene:
        if g not in gs_of and g != "PHOX2B": gs_of[g] = lab; order.append(g)   # PHOX2B removed (user, 2026-11-27): measured mean <= 0.002 on every day, z-score undefined in practice
assert len(order) == (47 if MNEW else 50), len(order)   # new: EOMES, PAX3, SOX10 are not among the decoded genes of R1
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
from scipy.cluster.hierarchy import linkage, dendrogram
W, H = 7.2, 9.7; DH = 2.3; HF = H + DH; fig = plt.figure(figsize=(W, HF))   # 11/29 (codex 116): band below for panel G (marker-mean scatter moved from Fig. 6c)
_fy = lambda y: (y * H + DH) / HF; _fh = lambda h: h * H / HF; _add, _text, _legend = fig.add_axes, fig.text, fig.legend
fig.add_axes = lambda r, **k: _add([r[0], _fy(r[1]), r[2], _fh(r[3])], **k); fig.text = lambda x, y, s, **k: _text(x, _fy(y), s, **k)
def _leg(*a, **k):
    if "bbox_to_anchor" in k: k["bbox_to_anchor"] = (k["bbox_to_anchor"][0], _fy(k["bbox_to_anchor"][1]))
    return _legend(*a, **k)
fig.legend = _leg
def AX(x0, y0, x1, y1): return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
def it(ax, axis="y"):
    for t in (ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()): t.set_fontstyle("italic")
_u = pd.read_csv(ROOT + "/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0); assert int(cells.index.isin(_u.index).sum()) == len(cells)
cells["UMAP1"] = _u.loc[cells.index, "UMAP_1"].values; cells["UMAP2"] = -_u.loc[cells.index, "UMAP_2"].values
x0, x1 = cells.UMAP1.min(), cells.UMAP1.max(); y0, y1 = cells.UMAP2.min(), cells.UMAP2.max(); dx, dy = x1 - x0, y1 - y0
from naturestyle import umap_axes
# ---- A: cell types + six marker genes, one row of seven tiles
TW = 0.92; TX = [0.10 + i * 1.01 for i in range(7)]; TY0, TY1 = 8.48, 9.32
def tile(col, title, italic=True):
    ax = AX(TX[col], TY0, TX[col] + TW, TY1); ax.set_xlim(x0 - 0.19 * dx, x1 + 0.02 * dx); ax.set_ylim(y0 - 0.04 * dy, y1 + 0.04 * dy); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    if col == 0: umap_axes(ax, frac=0.20, fy=0.26, fs=8, ox=0.10, oy=0.02)
    ax.set_title(title, fontstyle="italic" if italic else "normal", fontsize=10, pad=2); return ax
ax = tile(0, "Cell types", italic=False); o = np.random.RandomState(0).permutation(len(cells))
ax.scatter(cells.UMAP1.values[o], cells.UMAP2.values[o], c=[CT[t] for t in cells.cell_type.values[o]], s=0.35, linewidths=0, rasterized=True)
cen = cells.groupby("cell_type")[["UMAP1", "UMAP2"]].median()
for i, g in enumerate(UGENES):
    ax = tile(1 + i, g); o = np.argsort(cells[g].values, kind="stable"); vm = np.percentile(cells[g], 99.5)
    s = ax.scatter(cells.UMAP1.values[o], cells.UMAP2.values[o], c=np.clip(cells[g].values[o] / vm, 0, 1), s=0.35, cmap="viridis", linewidths=0, rasterized=True, vmin=0, vmax=1)
cax = AX(5.75, 8.22, 6.65, 8.29); cb = fig.colorbar(s, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.set_ticks([0, 1]); cb.set_ticklabels(["0", "99.5th pct."]); cb.ax.tick_params(labelsize=8.5, length=2, pad=1)
fig.text(5.68 / W, 8.255 / H, "Expression", fontsize=9, ha="right", va="center")
hl = [mpl.lines.Line2D([], [], marker="o", ls="", ms=5.5, mfc=CT[p], mec="none") for p in POPS]
fig.legend(hl, POPS, loc="upper left", bbox_to_anchor=(0.10 / W, 8.36 / H), ncol=7, handletextpad=0.05, columnspacing=0.55, borderpad=0, fontsize=9)
# ---- B: dendrogram of the measured cell types (correlation distance of type means over 2,000 variable genes, average linkage) + dot plot (types x genes)
Z = linkage(pb.T.values, method="average", metric="correlation")
dn = dendrogram(Z, labels=list(pb.columns), no_plot=True); leaf = dn["ivl"][::-1]          # top-to-bottom order
BY0, BY1 = 6.62, 7.52; axG = AX(0.12, BY0, 0.62, BY1)
with plt.rc_context({"lines.linewidth": 1.0}):
    dendrogram(Z, labels=list(pb.columns), orientation="left", ax=axG, color_threshold=0, above_threshold_color=US["ink"], no_labels=True)
axG.set_ylim(0, 10 * len(POPS)); axG.invert_yaxis() if False else None
for sp in axG.spines.values(): sp.set_visible(False)
axG.set_xticks([]); axG.set_yticks([])
mean = pd.DataFrame({p: cells.loc[cells.cell_type == p, DGENES].mean() for p in POPS}).loc[DGENES]
frac = pd.DataFrame({p: (cells.loc[cells.cell_type == p, DGENES] > 0).mean() for p in POPS}).loc[DGENES]
rows_ = dn["ivl"]                                    # dendrogram leaves bottom-to-top = y 5, 15, ... in dendrogram units
axB = AX(1.30, BY0, 5.05, BY1); SMAX = 70
xx, yy = np.meshgrid(np.arange(len(DGENES)), np.arange(len(rows_)))
Mv = mean[rows_].values.T; Fv = frac[rows_].values.T
sB = axB.scatter(xx.ravel(), yy.ravel(), s=Fv.ravel() * SMAX, c=Mv.ravel(), cmap="viridis", vmin=0, edgecolors=US["ink"], linewidths=0.3, zorder=3)
axB.set_xlim(-0.6, len(DGENES) - 0.4); axB.set_ylim(-0.5, len(rows_) - 0.5)
axB.set_yticks(range(len(rows_))); axB.set_yticklabels(rows_, fontsize=9); axB.set_xticks(range(len(DGENES))); axB.set_xticklabels(DGENES, rotation=90, fontsize=8.5); it(axB, "x")
axB.xaxis.tick_top(); axB.tick_params(axis="x", length=0, pad=2); axB.tick_params(axis="y", length=0, pad=2)
for sp in axB.spines.values(): sp.set_visible(False)
axB.set_axisbelow(True); axB.grid(color=US["grid"], lw=0.5)
cax = AX(5.35, BY1 - 0.30, 6.35, BY1 - 0.23); cb = fig.colorbar(sB, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8.5, length=2, pad=1)
cb.set_label("Mean expression", fontsize=9, labelpad=2); cb.ax.xaxis.set_label_position("top")
for k, f_ in enumerate([0.25, 0.5, 1.0]):
    fig.legend([mpl.lines.Line2D([], [], marker="o", ls="", ms=np.sqrt(f_ * SMAX), mfc="white", mec=US["ink"], mew=0.5)], ["%d%%" % (100 * f_)], loc="lower left",
               bbox_to_anchor=((5.30 + 0.62 * k) / W, (BY0 - 0.02) / H), handletextpad=0.05, borderpad=0, fontsize=8.5, handlelength=1.0)
fig.text(5.35 / W, (BY0 + 0.30) / H, "Cells detected", fontsize=9, ha="left", va="bottom")
# ---- C: heat maps
sizes = prog.groupby(prog, sort=False).size().loc[labs].values; bounds = np.cumsum(sizes); HY0, HY1, HW = 1.02, 5.98, 1.10; HX = [0.84, 1.98, 3.12]; axC = []
for j, (M, ttl, cm, vmin, vmax) in enumerate([(zo, "Measured", "RdBu_r", -2, 2), (zp, "StackOT", "RdBu_r", -2, 2), (err, "Error", "RdYlGn_r", 0, 2)]):
    ax = AX(HX[j], HY0, HX[j] + HW, HY1); axC.append(ax); im = ax.imshow(M.values, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    for b in bounds[:-1]: ax.axhline(b - 0.5, color="white", lw=1.8)
    for xv in (0.5, 5.5): ax.axvline(xv, color=US["ink"], lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(8)); ax.set_xticklabels([str(d) for d in DAYS], fontsize=8); ax.tick_params(length=2, pad=1.5)
    for k, t in enumerate(ax.get_xticklabels()): t.set_fontweight("bold" if DAYS[k] in HELD else "normal"); t.set_color(US["model"] if DAYS[k] in HELD else US["ink"])
    if j == 0: ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8); it(ax)
    else: ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(ttl, fontsize=10, pad=3, color=US["model"] if j == 1 else US["ink"])
    if j in (0, 2):
        cx0, cx1 = (HX[0] + 0.30, HX[1] + HW - 0.30) if j == 0 else (HX[2] + 0.12, HX[2] + HW - 0.12)
        cax = AX(cx0, 0.40, cx1, 0.47); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8.5, length=2, pad=1)
        cb.set_ticks([-2, -1, 0, 1, 2] if j == 0 else [0, 1, 2]); cb.set_label("Relative expression" if j == 0 else "Absolute error", fontsize=9, labelpad=1)
st = np.r_[0, bounds[:-1]]
for lab, s0, n in zip(labs, st, sizes): axC[2].text(7.75, s0 + n / 2 - 0.5, lab, va="center", ha="left", fontsize=9, clip_on=False)
fig.text((HX[1] + HW / 2) / W, 0.76 / H, "Day", fontsize=9, ha="center", va="center")
# ---- D: error per program, StackOT only (registry 119, 2026-12-04: "Program mean" and "Nearest day" markers and the former panels E-F,
#      genes better than linear interpolation and its bootstrap, removed as self-designed references)
RX0, RX1 = 5.62, 7.08; x = np.arange(len(labs))
axD = AX(RX0, 3.10, RX1, 5.75)
axD.bar(x, perprog.model, width=0.7, color=tint(US["model"]), edgecolor=US["model"], linewidth=1.0, label="StackOT", zorder=1)
for k_ in range(len(labs)):
    v_ = e_mod[(prog == labs[k_]).values].values; axD.scatter(k_ + (np.random.RandomState(k_).rand(len(v_)) - 0.5) * 0.36, v_, s=7, color=US["model"], edgecolor="white", linewidth=0.3, zorder=2, clip_on=False)
axD.set_xticks(x); axD.set_xticklabels(labs, rotation=90, fontsize=9); axD.set_ylabel("StackOT error,\ngenerated days", fontsize=9.5); axD.set_ylim(0, max(2.0, float(np.ceil(e_mod.max() * 5) / 5))); axD.set_yticks([0, 1, 2]); axD.tick_params(labelsize=8.5)
axD.set_xlim(-0.6, len(labs) - 0.4)
for s_, x_, y_ in (("A", 0.02, 9.66), ("B", 0.02, 7.95), ("C", 0.02, 6.30), ("D", 4.95, 6.30)): panel(fig, s_, x_ / W, y_ / H)
fig.add_axes, fig.text, fig.legend = _add, _text, _legend
# ---- G: StackOT mean against measured mean for every marker gene x generated day (moved from Fig. 6c right; same run as C)
_tr = pd.read_csv(D + "marker_gene_trajectories.csv"); _LIN = [("PSC", "#96BCD6"), ("Mesoderm", "#3B9A5F"), ("Endothelial", US["model"]), ("Mural", "#7F6BB0"), ("Epithelial", "#D3A21A"), ("NeuralCrest", "#B5282E")]
_tr = _tr[_tr.gene_set.isin([k for k, _ in _LIN])].drop_duplicates(["held_out_day", "gene"]); FLO = 1e-2 if MNEW else 1e-3
axG = _add([0.95 / W, 0.55 / HF, 1.45 / W, 1.45 / HF])
for k_, c_ in _LIN:
    s2 = _tr[_tr.gene_set == k_]; axG.scatter(np.maximum(s2.true_mean, FLO), np.maximum(s2.pred_mean, FLO), s=11, color=c_, edgecolor="white", lw=0.25, zorder=3, label={"NeuralCrest": "Neural crest", "PSC": "Pluripotent"}.get(k_, k_))
axG.set_xscale("log"); axG.set_yscale("log"); _HI = 10 if MNEW else 60; axG.set_xlim(FLO / 1.5, _HI); axG.set_ylim(FLO / 1.5, _HI); axG.plot([FLO / 1.5, _HI], [FLO / 1.5, _HI], color=US["dgrey"], lw=1.0, ls=(0, (4, 2)), zorder=1)
_T = [1e-2, 1e-1, 1, 10] if MNEW else [1e-3, 1e-1, 1e1]; axG.set_xticks(_T); axG.set_yticks(_T); axG.minorticks_off(); axG.set_xlabel("Measured mean"); axG.set_ylabel("StackOT mean")
from scipy.stats import pearsonr as _pr; _rl = _pr(np.log10(np.maximum(_tr.true_mean, FLO)), np.log10(np.maximum(_tr.pred_mean, FLO)))[0]; axG.set_title("r = %.2f, log" % _rl, pad=4, fontsize=10)
axG.legend(loc="center left", bbox_to_anchor=(1.08, 0.5), frameon=False, handletextpad=0.1, labelspacing=0.3, fontsize=9)
_text(0.02 / W, 2.20 / HF, "E", fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])
GROWS = [dict(panel="E", program=r_.gene_set, gene=r_.gene, held_out_day=r_.held_out_day, measured_mean=r_.true_mean, stackot_mean=r_.pred_mean, plotted_floor=FLO) for _, r_ in _tr.iterrows()]
fig.canvas.draw(); print(check_text(fig))
try:
    from userstyle import check_layout; print("LAYOUT_AUDIT", check_layout(fig))
except Exception as e: print("audit n/a", e)
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf", dpi=300)
rows = []
for g in order:
    for d in DAYS:
        rows.append(dict(panel="C", program=gs_of[g], gene=g, day=d, generated_day=d in HELD, observed_mean=obs.loc[g, d], predicted_mean=pred.loc[g, d], observed_z=zo.loc[g, d], predicted_z=zp.loc[g, d], abs_error_z=err.loc[g, d]))
for g in order: rows.append(dict(panel="D_gene", program=gs_of[g], gene=g, err_model=e_mod[g]))
for l in labs:
    r = perprog.loc[l]; rows.append(dict(panel="D_program", program=l, err_model=r.model, n_genes=r.n_genes))
for g in DGENES:
    for p in POPS: rows.append(dict(panel="B_dot", gene=g, population=p, frac_detected=frac.loc[g, p], mean_lognorm=mean.loc[g, p], n_cells=int((cells.cell_type == p).sum())))
cd = 1 - np.corrcoef(pb.T.values)
for i, p in enumerate(pb.columns):
    for j, q in enumerate(pb.columns):
        if i < j: rows.append(dict(panel="B_dendrogram", population=p, population_2=q, correlation_distance=cd[i, j]))
pd.DataFrame(rows + GROWS).to_csv(OUT + "_source.csv", index=False); print("saved")
