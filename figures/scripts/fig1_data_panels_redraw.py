# fig1_data_panels_redraw.py -- redraw of the data panels of user_fig1_concept_white.png from stored tables (schematics A and D are not redrawn).
# Sources (read-only), all under OrganoDynaSim_v2:
#   B, E : paper_release/results/multiseed_robust/results.csv (three seeds 42, 123, 456; value per seed = mean over the held-out days)
#   C    : paper_release/results/P0_baselines/baselines_table.csv (row "LN-60 + SDE + ZILN", worst of the held-out days D3..D14) and
#          paper_release/results/P2b_strict_endpoint_trajectory/results.json (middle_HELDOUT_worst_r); the same two numbers are hard-coded in
#          figure_package/code/fig_results1_prediction.py (R_BASE, R_STACK)
#   F    : figure_package/data/interp_ablation_cpu.json (pooled_flagship_r, spread_ratio_top200), as in figure_package/code/fig_ablation_suite.py
#   G    : UMAPs computed here from the measured cells (no stored embedding was found); coordinates cached in fig1_data_panels_redraw_umap_source.csv
exec(open("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS/housestyle.py").read()); house_style()
from matplotlib import font_manager as fm
for f in ["arial.ttf","arialbd.ttf","ariali.ttf","arialbi.ttf"]: fm.fontManager.addfont("/u/home/a/amwang/miniconda3/envs/fonts/fonts/"+f)
mpl.rcParams["font.sans-serif"]=["Arial"]
import os, json, pandas as pd
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.2})
O = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"; PR = f"{O}/paper_release/results"
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/fig1_data_panels_redraw"; UCSV = OUT + "_umap_source.csv"
MODEL = "#1860A8"; SRC = []

# ---------------------------------------------------------------- anchors: per-seed means over the held-out days
ms = pd.read_csv(f"{PR}/multiseed_robust/results.csv"); CFG = [("P2b_K0", 0, "Endpoint only"), ("P2c_K1_D6", 1, "1 anchor"), ("P2d_K2_D6_D14", 2, "2 anchors")]
assert set(ms.config) == {c[0] for c in CFG}, set(ms.config)
PS = ms.groupby(["config", "seed"]).agg(pearson_r=("pearson_r", "mean"), orth_cos=("orth_cos", "mean"), n_days=("held_out_day", "nunique"), train_days=("train_days", "first")).reset_index()
MN = PS.groupby("config")[["pearson_r", "orth_cos"]].mean()
print("CHECK three-seed orthogonal cosine (expected about -0.02 / 0.75 / 0.90):", [round(float(MN.loc[c[0], "orth_cos"]), 3) for c in CFG])
print("three-seed Pearson r:", [round(float(MN.loc[c[0], "pearson_r"]), 3) for c in CFG]); print(PS.to_string())

# ---------------------------------------------------------------- endpoint-only worst-day Pearson r
bt = pd.read_csv(f"{PR}/P0_baselines/baselines_table.csv"); P2b = json.load(open(f"{PR}/P2b_strict_endpoint_trajectory/results.json"))
def find(o, k):
    if isinstance(o, dict):
        if k in o: return o[k]
        for v in o.values():
            r = find(v, k)
            if r is not None: return r
    if isinstance(o, list):
        for v in o:
            r = find(v, k)
            if r is not None: return r
    return None
r_model = float(find(P2b, "middle_HELDOUT_worst_r")); MID = ["day=D3", "day=D4", "day=D5", "day=D6", "day=D7", "day=D14"]
lb = bt[(bt.dataset == "Cell2025_hBVO_8tp") & (bt.model == "LN-60 + SDE + ZILN (apples-to-apples vs Stack)") & bt.metric_scope.isin(MID)]; assert len(lb) == 6
r_lin = float(lb.pearson_r.min()); print(f"C: linear-encoder model worst-day r = {r_lin:.3f} ({lb.loc[lb.pearson_r.idxmin(), 'metric_scope']}); StackOT worst-day r = {r_model:.3f}")

IA = json.load(open(f"{O}/figure_package/data/interp_ablation_cpu.json"))["results"]

# ---------------------------------------------------------------- UMAPs of the five time courses (measured cells, coloured by day)
UM = [("bvo", "Blood-vessel organoid", "differentiation/data/invitro_for_stack.h5ad", "day", "counts"),
      ("ie", "Inner-ear organoid", "data/inner_ear_organoid/inner_ear_3k.h5ad", "day_num", "counts"),
      ("kid", "Kidney organoid", "data/kidney_subramanian/kidney_subramanian_subsample.h5ad", "day", "log"),
      ("4d", "4-day differentiation", "differentiation/data/diff_for_stack.h5ad", "day", "log"),
      ("cer", "Cerebral organoid", "data/cerebral_organoid/kanton/kanton_human.h5ad", "day_num", "counts")]
NCAP = 2000   # at most this many cells per day (random, seed 0)
def compute_umaps():
    import anndata as ad, scanpy as sc, scipy.sparse as sp_; rows = []
    for code, lab, path, dcol, kind in UM:
        b = ad.read_h5ad(f"{O}/{path}", backed="r"); dv = b.obs[dcol].astype(str).str.replace("day", "").str.strip().astype(int).values; rs = np.random.RandomState(0)
        idx = np.sort(np.concatenate([rs.choice(np.where(dv == d)[0], min(NCAP, int((dv == d).sum())), replace=False) for d in sorted(set(dv))]))
        a = b[idx].to_memory(); b.file.close(); a.obs["day_int"] = dv[idx]; a.var_names_make_unique()
        if not sp_.issparse(a.X): a.X = sp_.csr_matrix(a.X)
        if kind == "counts": sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)      # "log": the stored matrix is already log-normalised and is used as it is
        sc.pp.highly_variable_genes(a, n_top_genes=2000); a = a[:, a.var.highly_variable].copy(); sc.pp.scale(a, max_value=10)
        sc.tl.pca(a, n_comps=50, random_state=0); sc.pp.neighbors(a, n_neighbors=15, random_state=0); sc.tl.umap(a, min_dist=0.3, random_state=0)
        U = a.obsm["X_umap"]; print("umap", code, a.shape, dict(pd.Series(a.obs.day_int).value_counts().sort_index()), flush=True)
        rows.append(pd.DataFrame(dict(panel="G", course=lab, cell=a.obs_names.values, day=a.obs.day_int.values, umap1=U[:, 0], umap2=U[:, 1])))
    pd.concat(rows).to_csv(UCSV, index=False)
if not os.path.exists(UCSV): compute_umaps()
UD = pd.read_csv(UCSV)

fig = plt.figure(figsize=(8.6, 4.7))
GT = fig.add_gridspec(1, 4, left=0.07, right=0.985, top=0.925, bottom=0.60, wspace=0.62)
GB = fig.add_gridspec(1, 5, left=0.025, right=0.985, top=0.40, bottom=0.03, wspace=0.16)

# ---------------------------------------------------------------- B: Pearson r against orthogonal cosine
ax = axB = fig.add_subplot(GT[0, 0]); k0, k2 = CFG[0][0], CFG[2][0]; x0, x1 = 0.85, 0.92; y0, y1 = -0.3, 1.05
ax.axhspan(0.5, y1, color=HS["pale"], lw=0, zorder=0); ax.axhspan(y0, 0.5, color="#FBEDEA", lw=0, zorder=0)
ax.plot([MN.loc[k0, "pearson_r"], MN.loc[k2, "pearson_r"]], [MN.loc[k0, "orth_cos"], MN.loc[k2, "orth_cos"]], color="#8A8A8A", lw=1.1, zorder=2)
for cfg, col, lab, tx, ty, ha in [(k0, "#AEB4BA", "Endpoint only", 0.006, -0.1, "left"), (k2, MODEL, "2 anchors", -0.008, 0.0, "right")]:
    s_ = PS[PS.config == cfg]; ax.plot(s_.pearson_r, s_.orth_cos, "o", ms=3.2, mfc="white", mec=HS["ink"], mew=0.7, zorder=4)
    ax.plot([MN.loc[cfg, "pearson_r"]], [MN.loc[cfg, "orth_cos"]], "o", ms=6.5, color=col, mec="white", mew=0.8, zorder=3)
    ax.text(MN.loc[cfg, "pearson_r"] + tx, MN.loc[cfg, "orth_cos"] + ty, lab, ha=ha, va="center", fontsize=7)
    for _, r_ in s_.iterrows(): SRC.append(dict(panel="B", condition=lab, config=cfg, seed=r_.seed, train_days=r_.train_days, n_heldout_days=r_.n_days, pearson_r=r_.pearson_r, orthogonal_cosine=r_.orth_cos,
                                                 mean_pearson_r=MN.loc[cfg, "pearson_r"], mean_orthogonal_cosine=MN.loc[cfg, "orth_cos"]))
assert PS.pearson_r.between(x0, x1).all() and PS.orth_cos.between(y0, y1).all()
ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([0.86, 0.88, 0.90, 0.92]); ax.set_xticklabels(["0.86", "0.88", "0.90", "0.92"]); ax.set_xlabel("Pearson r"); ax.set_ylabel("Orthogonal cosine")
letter(fig, ax, "B", dx=-0.06, dy=0.02)

# ---------------------------------------------------------------- C: endpoint-only worst-day Pearson r
ax = axC = fig.add_subplot(GT[0, 1]); bar_dots(ax, 0, [r_lin], "#AEB4BA", width=0.62); bar_dots(ax, 1, [r_model], MODEL, width=0.62)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Linear\nmodel", "StackOT"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 1.0); ax.set_ylabel("Worst-day Pearson r"); ax.set_xlabel("Endpoint only")
SRC += [dict(panel="C", condition="Linear model (LN-60 + SDE + ZILN)", value=r_lin, n=1, source="P0_baselines/baselines_table.csv, minimum over D3..D14"),
        dict(panel="C", condition="StackOT", value=r_model, n=1, source="P2b_strict_endpoint_trajectory/results.json middle_HELDOUT_worst_r")]
letter(fig, ax, "C", dx=-0.06, dy=0.02)

# ---------------------------------------------------------------- E: orthogonal recovery for 0, 1, 2 intermediate anchors
ax = axE = fig.add_subplot(GT[0, 2])
for cfg, k, lab in CFG:
    v = PS[PS.config == cfg].orth_cos.values; bar_dots(ax, k, v, MODEL, width=0.66, jitter=0.18, seed=k)
    for _, r_ in PS[PS.config == cfg].iterrows(): SRC.append(dict(panel="E", condition=f"{k} intermediate anchors", config=cfg, seed=r_.seed, train_days=r_.train_days, n_heldout_days=r_.n_days, orthogonal_cosine=r_.orth_cos, bar_mean=v.mean(), n=len(v)))
ax.axhline(0, color=HS["ink"], lw=0.7); ax.set_xticks([0, 1, 2]); ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.3, 1.05); ax.set_xlabel("Intermediate anchors"); ax.set_ylabel("Orthogonal recovery (cosine)")
letter(fig, ax, "E", dx=-0.06, dy=0.02)

# ---------------------------------------------------------------- F: marker recovery against biological spread
ax = axF = fig.add_subplot(GT[0, 3])
for key, lab, col, off, ha in [("lininterp", "Linear model", "#6E6E6E", (7, 0), "left"), ("ode", "Drift ODE", "#3B9A5F", (-7, 0), "right"), ("sde", "SDE", MODEL, (0, -9), "center")]:
    xv, yv = IA[key]["pooled_flagship_r"], IA[key]["spread_ratio_top200"]; ax.plot([xv], [yv], "o", ms=8, color=col, mec="white", mew=0.8, zorder=3)
    ax.annotate(lab, (xv, yv), textcoords="offset points", xytext=off, ha=ha, va="center" if off[1] == 0 else "top", fontsize=7)
    SRC.append(dict(panel="F", condition=lab, marker_recovery_pooled_r=xv, spread_ratio_top200=yv, n_marker_points=IA[key]["n_flag_points"], source="figure_package/data/interp_ablation_cpu.json"))
ax.set_xlim(0.68, 0.84); ax.set_ylim(0.13, 0.36); ax.set_xticks([0.70, 0.75, 0.80]); ax.set_xticklabels(["0.70", "0.75", "0.80"]); ax.set_yticks([0.15, 0.25, 0.35])
ax.set_xlabel("Marker recovery"); ax.set_ylabel("Biological spread recovered")
axF.remove(); SRC = [r for r in SRC if r.get("panel") != "F"]   # panel dropped (2026-11-27): the stored three-seed rerun reverses the single-run marker-recovery ordering

# ---------------------------------------------------------------- G: UMAPs coloured by day
_u = pd.read_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0)   # authors' stored Seurat UMAP of the blood-vessel course
_m = (UD.course == "Blood-vessel organoid") & UD.cell.isin(_u.index); print("blood-vessel cells with stored UMAP:", int(_m.sum()), "of", int((UD.course == "Blood-vessel organoid").sum()))
UD.loc[_m, "umap1"] = _u.loc[UD.cell[_m], "UMAP_1"].values; UD.loc[_m, "umap2"] = -_u.loc[UD.cell[_m], "UMAP_2"].values; UD = UD[_m | (UD.course != "Blood-vessel organoid")]
cmap = mpl.colormaps["viridis"]; rs_ = np.random.RandomState(0); axG = []
for k, (code, lab, _, _, _) in enumerate(UM):
    gk = GB[0, k].subgridspec(1, 2, width_ratios=[1, 0.3], wspace=0.0); ax = fig.add_subplot(gk[0, 0]); axG.append(ax); d = UD[UD.course == lab]
    if not len(d): ax.set_axis_off(); continue
    days = sorted(d.day.unique()); dc = {x: cmap(i / max(len(days) - 1, 1)) for i, x in enumerate(days)}; o = rs_.permutation(len(d)); U = d[["umap1", "umap2"]].values
    ax.scatter(U[o, 0], U[o, 1], c=[dc[x] for x in d.day.values[o]], s=1.2, lw=0, rasterized=True)
    c_ = (U.min(0) + U.max(0)) / 2; h_ = (U.max(0) - U.min(0)).max() / 2 * 1.08; ax.set_xlim(c_[0] - h_, c_[0] + h_); ax.set_ylim(c_[1] - h_, c_[1] + h_); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_title(lab, loc="center", pad=3)
    kw = dict(xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="#595959", lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=6))
    ax.annotate("", xy=(0.3, 0.0), xytext=(0.0, 0.0), **kw); ax.annotate("", xy=(0.0, 0.3), xytext=(0.0, 0.0), **kw)
    ax.text(0.17, -0.03, "UMAP1", transform=ax.transAxes, ha="center", va="top", fontsize=7, color="#595959"); ax.text(-0.03, 0.17, "UMAP2", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=7, color="#595959")
    hd = [Line2D([], [], marker="s", ls="", color=dc[x], ms=4.2, label=str(x)) for x in days]
    ax.legend(handles=hd, title="Day", title_fontsize=7, loc="center left", bbox_to_anchor=(0.99, 0.5), handletextpad=0.0, labelspacing=0.12, borderaxespad=0.0, borderpad=0.0)
    for x in days: SRC.append(dict(panel="G", condition=lab, day=x, n_cells_shown=int((d.day == x).sum()), source="coordinates in fig1_data_panels_redraw_umap_source.csv"))
letter(fig, axG[0], "G", dx=-0.012, dy=0.03)

fig.canvas.draw(); rep = check_text(fig); print("check_text", rep)
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf", dpi=300)
pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, "rows", len(SRC))
