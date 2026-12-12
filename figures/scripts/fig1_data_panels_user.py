# registry 119 (fork A, 2026-12-04): panel E drops the linear-interpolation point; StackOT's own ablations labelled as ablations.
# fig1_data_panels_redraw.py -- redraw of the data panels of user_fig1_concept_white.png from stored tables (schematics A and D are not redrawn).
# Sources (read-only), all under OrganoDynaSim_v2:
#   B, E : paper_release/results/multiseed_robust/results.csv (three seeds 42, 123, 456; value per seed = mean over the held-out days)
#   C    : paper_release/results/P0_baselines/baselines_table.csv (row "LN-60 + SDE + ZILN", worst of the held-out days D3..D14) and
#          paper_release/results/P2b_strict_endpoint_trajectory/results.json (middle_HELDOUT_worst_r); the same two numbers are hard-coded in
#          figure_package/code/fig_results1_prediction.py (R_BASE, R_STACK)
#   F    : figure_package/data/interp_ablation_cpu.json (pooled_flagship_r, spread_ratio_top200), as in figure_package/code/fig_ablation_suite.py
#   G    : UMAPs computed here from the measured cells (no stored embedding was found); coordinates cached in fig1_data_panels_redraw_umap_source.csv
# user-style version (userstyle.py): panels B, C, E, G kept (letters as in the concept figure; A and D are hand-drawn; F dropped earlier). UMAP coordinates are read from the cache of the redraw script.
import sys; sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from userstyle import user_style, US, CT, panel, bar_dots, check_text
from naturestyle import umap_axes
user_style()
import os, json, pandas as pd
from matplotlib.lines import Line2D
O = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"; PR = f"{O}/paper_release/results"
F_ = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/"; OUT = F_ + "fig1_data_panels_user"; UCSV = F_ + "fig1_data_panels_redraw_umap_source.csv"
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


W, H = 7.2, 6.6; fig = plt.figure(figsize=(W, H)); XS = [0.095, 0.43, 0.765]; wT, yT, hT = 0.21, 0.72, 0.19
# ---- B: overall correlation hides the difference that trajectory recovery shows
ax = fig.add_axes([XS[0], yT, wT, hT]); k0, k2 = CFG[0][0], CFG[2][0]; x0, x1 = 0.85, 0.92; y0, y1 = -0.3, 1.05
ax.plot([MN.loc[k0, "pearson_r"], MN.loc[k2, "pearson_r"]], [MN.loc[k0, "orth_cos"], MN.loc[k2, "orth_cos"]], color=US["grey"], lw=1.5, zorder=2)
for cfg, col, lab in [(k0, US["persist"], "First and last day"), (k2, US["model"], "+ days 6 and 14")]:
    s_ = PS[PS.config == cfg]; ax.plot(s_.pearson_r, s_.orth_cos, "o", ms=4, mfc="white", mec=US["ink"], mew=0.8, zorder=4)
    ax.plot([MN.loc[cfg, "pearson_r"]], [MN.loc[cfg, "orth_cos"]], "o", ms=9, color=col, mec="white", mew=0.8, zorder=3, label=lab)
    for _, r_ in s_.iterrows(): SRC.append(dict(panel="B", condition=lab, config=cfg, seed=r_.seed, train_days=r_.train_days, n_heldout_days=r_.n_days, pearson_r=r_.pearson_r, orthogonal_cosine=r_.orth_cos,
                                                 mean_pearson_r=MN.loc[cfg, "pearson_r"], mean_orthogonal_cosine=MN.loc[cfg, "orth_cos"]))
assert PS.pearson_r.between(x0, x1).all() and PS.orth_cos.between(y0, y1).all()
ax.axhline(0, color=US["ink"], lw=1.0, zorder=1); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([0.86, 0.89, 0.92]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_xlabel("Pearson r"); ax.set_ylabel("Trajectory recovery")
ax.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.02), handletextpad=0.2, labelspacing=0.3, borderaxespad=0)
# ---- C: first and last day only, worst generated day
ax = fig.add_axes([XS[1], yT, wT, hT]); bar_dots(ax, 0, [r_lin], US["persist"], width=0.62); bar_dots(ax, 1, [r_model], US["model"], width=0.62)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Linear\nencoder\n(ablation)", "StackOT"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_ylabel("Worst-day Pearson r")
SRC += [dict(panel="C", condition="Linear model (LN-60 + SDE + ZILN)", value=r_lin, n=1, source="P0_baselines/baselines_table.csv, minimum over D3..D14"),
        dict(panel="C", condition="StackOT", value=r_model, n=1, source="P2b_strict_endpoint_trajectory/results.json middle_HELDOUT_worst_r")]
# ---- E: 0, 1, 2 middle days
ax = fig.add_axes([XS[2], yT, wT, hT])
for cfg, k, lab in CFG:
    v = PS[PS.config == cfg].orth_cos.values; bar_dots(ax, k, v, US["model"] if k else US["persist"], width=0.7, jitter=0.18, seed=k)
    for _, r_ in PS[PS.config == cfg].iterrows(): SRC.append(dict(panel="E", condition=f"{k} intermediate anchors", config=cfg, seed=r_.seed, train_days=r_.train_days, n_heldout_days=r_.n_days, orthogonal_cosine=r_.orth_cos, bar_mean=v.mean(), n=len(v)))
ax.axhline(0, color=US["ink"], lw=1.0); ax.set_xticks([0, 1, 2]); ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.3, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_xlabel("Middle days sequenced"); ax.set_ylabel("Trajectory recovery")
# ---- G: the five time courses, measured cells coloured by day
_u = pd.read_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/hbvo_seurat_reductions/umap.csv", index_col=0)
_m = (UD.course == "Blood-vessel organoid") & UD.cell.isin(_u.index); print("blood-vessel cells with stored UMAP:", int(_m.sum()), "of", int((UD.course == "Blood-vessel organoid").sum()))
UD.loc[_m, "umap1"] = _u.loc[UD.cell[_m], "UMAP_1"].values; UD.loc[_m, "umap2"] = -_u.loc[UD.cell[_m], "UMAP_2"].values; UD = UD[_m | (UD.course != "Blood-vessel organoid")]
cmap = mpl.colormaps["viridis"]; rs_ = np.random.RandomState(0); wG = 0.205; hG = 0.195; XG = [0.04, 0.375, 0.71]; YG = [0.325, 0.035]
TG = {"Blood-vessel organoid": "Blood vessel organoid", "Inner-ear organoid": "Inner ear organoid"}
for k, (code, lab, _, _, _) in enumerate(UM):
    ax = fig.add_axes([XG[k % 3], YG[k // 3], wG, hG]); d = UD[UD.course == lab]
    days = sorted(d.day.unique()); dc = {x: cmap(i / max(len(days) - 1, 1)) for i, x in enumerate(days)}; o = rs_.permutation(len(d)); U = d[["umap1", "umap2"]].values
    ax.scatter(U[o, 0], U[o, 1], c=[dc[x] for x in d.day.values[o]], s=1.5, lw=0, rasterized=True)
    c_ = (U.min(0) + U.max(0)) / 2; h_ = (U.max(0) - U.min(0)) / 2 * 1.06; ax.set_xlim(c_[0] - h_[0], c_[0] + h_[0]); ax.set_ylim(c_[1] - h_[1], c_[1] + h_[1])
    umap_axes(ax, frac=0.16, fs=9); ax.set_title(TG.get(lab, lab), loc="left", pad=6)
    hd = [mpl.lines.Line2D([], [], marker="o", ls="", color=dc[x], ms=6, label=str(x)) for x in days]
    ax.legend(handles=hd, title="Day", title_fontsize=9.5, loc="center left", bbox_to_anchor=(1.04, 0.5), handletextpad=0.0, labelspacing=0.12, borderaxespad=0.0, borderpad=0.0, alignment="left")
    for x in days: SRC.append(dict(panel="G", condition=lab, day=x, n_cells_shown=int((d.day == x).sum()), source="coordinates in fig1_data_panels_redraw_umap_source.csv and RESULTS/hbvo_seurat_reductions/umap.csv"))
# ---- G: marker recovery against cell-to-cell spread (registry 98.6, restored 2026-11-28 with the stored three-seed rerun; both axes shown as they are)
MSA = json.load(open(f"{PR}/marker_trajectories/multiseed_ablation.json")); IAS = json.load(open(f"{PR}/marker_trajectories/interp_ablation_summary.json"))["results"]; ax = fig.add_axes([0.805, 0.095, 0.17, 0.16])
for kind, lab, col, dx, dy, ha in [("sde", "SDE", US["model"], -0.13, 0.045, "left"), ("ode", "Drift ODE\n(ablation)", "#5BA37A", -0.118, -0.075, "left")]:   # registry 119: linear interpolation removed
    xs = [MSA["per_seed"][str(sd)][kind]["flag_r"] for sd in MSA["seeds"]] + [IAS[kind]["pooled_flagship_r"]]; ys = [MSA["per_seed"][str(sd)][kind]["spread"] for sd in MSA["seeds"]] + [IAS[kind]["spread_ratio_top200"]]   # 4 runs: 3-seed rerun + the original run of the user's figure
    ax.plot(xs, ys, "o", ms=3.5, mfc="white", mec=col, mew=0.9, zorder=3)
    ax.errorbar(np.mean(xs), np.mean(ys), xerr=np.std(xs), yerr=np.std(ys), fmt="o", ms=7, color=col, mec="white", mew=0.7, elinewidth=1.2, capsize=0, zorder=4)
    ax.text(np.mean(xs) + dx, np.mean(ys) + dy, lab, color=col, ha=ha, va="center", fontsize=9.5)
    for sd, xv, yv in zip(MSA["seeds"] + ["42 (original run, 15d_interp_ablation.py)"], xs, ys): SRC.append(dict(panel="G", condition=lab, seed=sd, marker_recovery_r=xv, spread_ratio_top200=yv, source="paper_release/results/marker_trajectories/multiseed_ablation.json"))
ax.set_xlim(0.5, 0.86); ax.set_ylim(0.1, 0.4); ax.set_xticks([0.5, 0.65, 0.8]); ax.set_yticks([0.1, 0.25, 0.4]); ax.set_xlabel("Marker recovery, r"); ax.set_ylabel("Cell-to-cell variation,\ngenerated/measured")
for s_, x_, y_ in (("A", 0.012, 0.99), ("B", 0.345, 0.99), ("C", 0.68, 0.99), ("D", 0.012, 0.60), ("E", 0.655, 0.29)): panel(fig, s_, x_, y_)
fig.canvas.draw(); print("check_text", check_text(fig))
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf", dpi=300); pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, "rows", len(SRC))
