# fig4_organoids_user.py -- redraw of the data panels of user_fig2_interpolation_white.png from stored tables.
# Panel A (hand-drawn schematic) is left as an empty slot. Every plotted number is written to fig4_organoids_user_source.csv.
# Sources (read-only):
#   B, C-left : OrganoDynaSim_v2/bench_paper_repro/data/benchmark_v2/{fanout_summary/all_metrics_long.csv,hbvo/metrics_long_interp.csv,
#               fourday/metrics_long_interp.csv}; selection logic copied from bench_paper_repro/fig2.py
#   C-right, D, E, F : OrganoDynaSim_v2/figure_package/data/marker_gene_{trajectories,real_by_day,anchor_days}.csv, flagship.json
#               (model trained on days 0, 6, 14, 21; days 3, 4, 5, 7 held out)
# user-style version (userstyle.py): panels A (slot), B, C (scatter only), D, E (= old F). Old C-right (log scatter) and old E (six marker genes, shown in fig3 C) are dropped.
import sys; sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from userstyle import user_style, US, CT, panel, bar_dots, check_text, dot_handle
user_style(); PALE = "#E9F0F8"
import json, pandas as pd
from matplotlib.lines import Line2D
O = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"; BV = f"{O}/bench_paper_repro/data/benchmark_v2"; FP = f"{O}/figure_package/data"
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/fig4_organoids_user"
MODEL = US["model"]; CM = {"Stack": MODEL, "Squidiff": US["squidiff"], "PCA_linear": US["pca"], "Persistence": US["persist"]}
ML = {"Stack": "StackOT", "Squidiff": "Squidiff-style", "PCA_linear": "PCA-lin", "Persistence": "Persist"}
DS = [("kidney", "Kidney"), ("inner_ear", "Inner ear"), ("kanton_human", "Cerebral"), ("hbvo", "Blood vessel")]
DCOL = {"kidney": "#2F3E75", "inner_ear": "#4C8CC8", "kanton_human": "#7F6BB0", "hbvo": "#3B9A5F", "fourday": "none"}
LIN = [("PSC", "PSC", "#96BCD6"), ("Mesoderm", "Mesoderm", "#3B9A5F"), ("Endothelial", "Endothelial", MODEL), ("Mural", "Mural", "#7F6BB0"),
       ("Epithelial", "Epithelial", "#D3A21A"), ("NeuralCrest", "Neural crest", "#B5282E")]
SRC = []

# ---------------------------------------------------------------- data: B and C-left (logic of bench_paper_repro/fig2.py)
fan = pd.read_csv(f"{BV}/fanout_summary/all_metrics_long.csv"); fan = fan[fan["regime"] == "interp"].copy()
hb = pd.read_csv(f"{BV}/hbvo/metrics_long_interp.csv"); fd = pd.read_csv(f"{BV}/fourday/metrics_long_interp.csv")
for d_ in (hb, fd):
    if "seed" not in d_.columns: d_["seed"] = 0
def best_config(df):
    idx = df.groupby(["dataset", "model", "test_day", "seed"])["pseudobulk_Pearson"].idxmax(); return df.loc[idx.dropna()].copy()
ALL = pd.concat([best_config(fan), best_config(hb), best_config(fd)], ignore_index=True)
KEY = ["dataset", "test_day", "seed"]
bb = ALL[ALL["model"] != "Stack"].groupby(KEY)["pseudobulk_Pearson"].max().reset_index().rename(columns={"pseudobulk_Pearson": "r_best_base"})
st = ALL[ALL["model"] == "Stack"].groupby(KEY)["pseudobulk_Pearson"].max().reset_index().rename(columns={"pseudobulk_Pearson": "r_stack"})
MG = pd.merge(st, bb, on=KEY); n_above = int((MG.r_stack > MG.r_best_base).sum()); n_tot = len(MG)
print(f"CHECK C-left: {n_above} of {n_tot} points above the diagonal (README: 37 of 53)")

# ---------------------------------------------------------------- data: marker tables
traj = pd.read_csv(f"{FP}/marker_gene_trajectories.csv"); real = pd.read_csv(f"{FP}/marker_gene_real_by_day.csv"); anch = pd.read_csv(f"{FP}/marker_gene_anchor_days.csv")
FLAG = list(json.load(open(f"{FP}/flagship.json")).values()); DAYS = sorted(real.day.unique()); TRAIN = sorted(anch.anchor_day.unique()); HELD = sorted(traj.held_out_day.unique())
RW = real.pivot_table(index="gene", columns="day", values="real_mean")[DAYS]
PW = pd.concat([anch.rename(columns={"anchor_day": "day"})[["gene", "day", "pred_mean"]], traj.rename(columns={"held_out_day": "day"})[["gene", "day", "pred_mean"]]]) \
       .pivot_table(index="gene", columns="day", values="pred_mean")
GSET = real.drop_duplicates("gene").set_index("gene")["gene_set"]
print("train days", TRAIN, "held-out days", HELD, "prediction days", list(PW.columns))


W, H = 7.2, 7.45; DH = 2.2; HF = H + DH; fig = plt.figure(figsize=(W, HF)); XL, XR = 0.085, 0.56
# 2026-11-28: row F (epicardioid, registry 102.8) added below. Panels A-E keep their size in inches: every figure-fraction y of the old layout is mapped by fy, every height by fh.
fy = lambda y: (y * H + DH) / HF; fh = lambda h: h * H / HF; _add, _text, _legend = fig.add_axes, fig.text, fig.legend
fig.add_axes = lambda r, **k: _add([r[0], fy(r[1]), r[2], fh(r[3])], **k); fig.text = lambda x, y, s, **k: _text(x, fy(y), s, **k)
def _leg(*a, **k):
    if "bbox_to_anchor" in k: k["bbox_to_anchor"] = (k["bbox_to_anchor"][0], fy(k["bbox_to_anchor"][1]))
    return _legend(*a, **k)
fig.legend = _leg
# ---- A: empty slot for the hand-drawn schematic
# ---- B: four organoids
MS = ["Stack", "Squidiff", "PCA_linear", "Persistence"]; MLL = {"Stack": "StackOT", "Squidiff": "Squidiff-style", "PCA_linear": "PCA, linear", "Persistence": "Nearest day"}
TB = {"Kidney": "Kidney", "Inner ear": "Inner ear", "Cerebral": "Cerebral", "Blood vessel": "Vessel"}; wB, gB = 0.092, 0.014
for k, (ds, lab) in enumerate(DS):
    ax = fig.add_axes([XR + k * (wB + gB), 0.80, wB, 0.15])
    for j, m in enumerate(MS):
        sub = ALL[(ALL.dataset == ds) & (ALL.model == m)].sort_values(["test_day", "seed"]); v = sub["pseudobulk_Pearson"].values
        bar_dots(ax, j, v, CM[m], width=0.74, jitter=0.2, seed=j, dot=2.6)
        for _, r_ in sub.iterrows(): SRC.append(dict(panel="B", organoid=lab, method=MLL[m], test_day=r_.test_day, seed=r_.seed, value=r_.pseudobulk_Pearson, bar_mean=v.mean(), n=len(v)))
    ax.set_ylim(0, 1.0); ax.set_xlim(-0.65, 3.65); ax.set_xticks([]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"] if k == 0 else []); ax.set_title(TB[lab], pad=5)
    for c_ in ax.get_children():
        if isinstance(c_, mpl.lines.Line2D): c_.set_clip_on(False)
    if k == 0: ax.set_ylabel("Pearson r")
fig.legend(handles=[dot_handle(CM[m], MLL[m]) for m in MS], loc="upper left", bbox_to_anchor=(XR - 0.01, 0.782), ncol=2, handlelength=0.9, handleheight=0.9, handletextpad=0.5, columnspacing=1.6, labelspacing=0.3)
# ---- C: StackOT against the best simple estimate, every held-out day
lo, hi = 0.5, 1.0; wC = 0.148; axC = fig.add_axes([XL, 0.365, wC, wC * W / H])
axC.fill_between([lo, hi], [lo, hi], [hi, hi], color=PALE, lw=0, zorder=0); axC.plot([lo, hi], [lo, hi], color=US["dgrey"], lw=1.0, ls=(0, (4, 2)), zorder=1)
for ds, lab in DS + [("fourday", "4-day")]:
    s_ = MG[MG.dataset == ds]
    if ds == "fourday": axC.scatter(s_.r_best_base, s_.r_stack, s=22, facecolor="white", edgecolor=US["ink"], lw=1.0, zorder=4, label=lab)
    else: axC.scatter(s_.r_best_base, s_.r_stack, s=20, color=DCOL[ds], edgecolor="white", lw=0.3, zorder=3, label=lab)
    for _, r_ in s_.iterrows(): SRC.append(dict(panel="C", organoid=lab, test_day=r_.test_day, seed=r_.seed, x_best_baseline_r=r_.r_best_base, y_model_r=r_.r_stack, above_diagonal=bool(r_.r_stack > r_.r_best_base)))
assert MG.r_best_base.min() > lo and MG.r_stack.min() > lo
axC.set_xlim(lo, hi); axC.set_ylim(lo, hi); axC.set_xticks([0.5, 0.75, 1.0]); axC.set_yticks([0.5, 0.75, 1.0]); axC.set_xticklabels(["0.5", "0.75", "1"]); axC.set_yticklabels(["0.5", "0.75", "1"])
axC.set_xlabel("Best simple estimate, r"); axC.set_ylabel("StackOT, r"); axC.set_title(f"{n_above} of {n_tot} above the line", pad=6)
hC, lC = axC.get_legend_handles_labels(); fig.legend(hC, lC, loc="lower left", bbox_to_anchor=(XL - 0.01, 0.365 + wC * W / H + 0.045), ncol=3, handletextpad=0.1, columnspacing=0.8, labelspacing=0.25, borderaxespad=0, markerscale=1.2)
# ---- C right (restored 2026-11-29 from the user's original figure): StackOT mean against measured mean, every marker gene x generated day, blood-vessel course
LCOL = {k: c for k, _, c in LIN}; axC2 = fig.add_axes([XL + wC + 0.088, 0.365, wC, wC * W / H]); FLO = 1e-3
tr_ = traj[traj.gene_set.isin(LCOL)].drop_duplicates(["held_out_day", "gene"])
for k_, _, c_ in LIN:
    s2 = tr_[tr_.gene_set == k_]; axC2.scatter(np.maximum(s2.true_mean, FLO), np.maximum(s2.pred_mean, FLO), s=11, color=c_, edgecolor="white", lw=0.25, zorder=3)
    for _, r_ in s2.iterrows(): SRC.append(dict(panel="C_right", lineage=k_, gene=r_.gene, held_out_day=r_.held_out_day, measured_mean=r_.true_mean, stackot_mean=r_.pred_mean, plotted_floor=FLO))
axC2.set_xscale("log"); axC2.set_yscale("log"); axC2.set_xlim(FLO / 1.5, 60); axC2.set_ylim(FLO / 1.5, 60); axC2.plot([FLO / 1.5, 60], [FLO / 1.5, 60], color=US["dgrey"], lw=1.0, ls=(0, (4, 2)), zorder=1)
axC2.set_xticks([1e-3, 1e-1, 1e1]); axC2.set_yticks([1e-3, 1e-1, 1e1]); axC2.minorticks_off()
from scipy.stats import pearsonr as _pr; _rl = _pr(np.log10(np.maximum(tr_.true_mean, FLO)), np.log10(np.maximum(tr_.pred_mean, FLO)))[0]
axC2.set_xlabel("Measured mean"); axC2.set_ylabel("StackOT mean"); axC2.set_title("r = %.2f, log" % _rl, pad=6)
print("C_right points", len(tr_), "log r", round(_rl, 3))
# ---- D: lineage programs over days
MIN_EXPR = 0.01
LOWX = [g for g in RW.index if GSET[g] in [l[0] for l in LIN] and RW.loc[g].max() < MIN_EXPR]; print("D: genes left out:", {g: float(RW.loc[g].max()) for g in LOWX})
GSETD = GSET[~GSET.index.isin(LOWX)]
mu = RW.mean(1); sd = RW.std(1, ddof=0); ZR = RW.sub(mu, axis=0).div(sd, axis=0); ZP = PW.sub(mu, axis=0).div(sd, axis=0)
zmin = min(-2.0, np.floor(2 * min((ZR.loc[GSETD[GSETD == k].index].mean() - ZR.loc[GSETD[GSETD == k].index].std(ddof=0)).min() for k, _, _ in LIN)) / 2)
zmax = max(2.0, np.ceil(2 * max((ZR.loc[GSETD[GSETD == k].index].mean() + ZR.loc[GSETD[GSETD == k].index].std(ddof=0)).max() for k, _, _ in LIN)) / 2)
LCOL_D = {k: c for k, _, c in LIN}; wD, hD_, gxD, gyD, yD0 = 0.118, 0.10, 0.025, 0.075, 0.335
for i, (key, lab, _) in enumerate(LIN):
    ax = fig.add_axes([XR + (i % 3) * (wD + gxD), yD0 + (1 - i // 3) * (hD_ + gyD), wD, hD_]); gg = GSETD[GSETD == key].index
    m_ = ZR.loc[gg].mean(); s_ = ZR.loc[gg].std(ddof=0); p_ = ZP.loc[gg].mean()
    for h_ in HELD: ax.axvspan(h_ - 0.5, h_ + 0.5, color=PALE, lw=0, zorder=0)
    ax.axhline(0, color="#BDBDBD", lw=0.8, zorder=1); ax.fill_between(DAYS, m_ - s_, m_ + s_, color="#D9D9D9", lw=0, zorder=1); ax.plot(DAYS, m_, color=US["ink"], lw=2.0, zorder=3)
    ax.plot(DAYS, p_[DAYS], color=US["model"], lw=1.2, ls=(0, (3, 1.5)), zorder=4)
    ax.plot(TRAIN, p_[TRAIN], "o", ms=5, mfc="white", mec=US["model"], mew=1.4, zorder=5); ax.plot(HELD, p_[HELD], "o", ms=4.2, color=US["model"], zorder=6)
    assert (m_ - s_).min() >= zmin and (m_ + s_).max() <= zmax and p_.min() >= zmin and p_.max() <= zmax
    ax.set_ylim(zmin, zmax); ax.set_xlim(-1.5, 22.5); ax.set_xticks([0, 7, 14, 21]); ax.set_yticks([-2, 0, 2]); ax.set_title(lab, pad=4, fontsize=10.5, color=LCOL_D[key])
    if i // 3 == 0: ax.set_xticklabels([])
    if i % 3: ax.set_yticklabels([])
    for d in DAYS: SRC.append(dict(panel="D", lineage=lab, genes="|".join(gg), genes_left_out="|".join(g for g in LOWX if GSET[g] == key), day=d, observed_mean_z=m_[d], observed_sd_across_genes=s_[d], predicted_mean_z=p_[d], n_genes=len(gg), day_role="trained" if d in TRAIN else "held-out"))
fig.text(XR - 0.062, yD0 + hD_ + gyD / 2, "Mean z-score", rotation=90, ha="left", va="center", fontsize=10.5); fig.text(XR + 1.5 * wD + gxD, yD0 - 0.045, "Day of differentiation", ha="center", va="top", fontsize=10.5)
hD = [Line2D([], [], color=US["ink"], lw=2.0, label="Measured"), Line2D([], [], marker="o", ls="", mfc="white", mec=US["model"], mew=1.4, ms=5, label="Sequenced day"), Line2D([], [], marker="o", ls="", color=US["model"], ms=4.5, label="Generated day"), Line2D([], [], color=US["model"], lw=1.2, ls=(0, (3, 1.5)), label="StackOT")]
fig.legend(handles=hD, loc="lower left", bbox_to_anchor=(XR - 0.01, yD0 + 2 * hD_ + gyD + 0.032), ncol=2, columnspacing=1.2, handletextpad=0.4, labelspacing=0.3)
# ---- E: error on each generated day for six marker genes (11/29 12:15 user: more genes as in Fig. 3c, no PDGFRA)
EGENES = ["POU5F1", "KDR", "CDH5", "PECAM1", "PDGFRB", "TAGLN"]
FM = [("StackOT", US["model"]), ("Linear", "#555555"), ("Nearest day", US["persist"]), ("Gene mean", US["pca"])]; FSTY = {"StackOT": "-o", "Linear": "-s", "Nearest day": "--^", "Gene mean": ":D"}; rowsF = []
for g_ in EGENES:
    rv = RW.loc[g_]; pv = PW.loc[g_]; sc_ = float(rv.std(ddof=0))
    for h in HELD:
        lo_ = max(t for t in TRAIN if t < h); hi_ = min(t for t in TRAIN if t > h); near = lo_ if (h - lo_) <= (hi_ - h) else hi_
        est = {"StackOT": pv[h], "Linear": rv[lo_] + (rv[hi_] - rv[lo_]) * (h - lo_) / (hi_ - lo_), "Nearest day": rv[near], "Gene mean": rv.mean()}
        for m, e in est.items(): rowsF.append(dict(panel="E", gene=g_, day=h, method=m, observed_mean=rv[h], estimate=e, abs_error=abs(e - rv[h]), sd_across_days=sc_, standardized_error=abs(e - rv[h]) / sc_, flank_days=f"{lo_}|{hi_}", nearest_trained_day=near))
CELLS_E = pd.read_pickle("/u/scratch/a/amwang/fig2_bv_cache/markers6_raw.pkl"); CELLS_E["day"] = CELLS_E["day"].astype(int); _rs = np.random.RandomState(0)
for r_ in rowsF:                                     # 95% interval: resample the measured cells of the generated day (2,000 bootstraps); estimates and the SD scale held fixed
    v_ = CELLS_E.loc[CELLS_E.day == r_["day"], r_["gene"]].values; assert abs(v_.mean() - r_["observed_mean"]) < 1e-4
    bm = v_[_rs.randint(0, len(v_), size=(2000, len(v_)))].mean(1); be = np.abs(r_["estimate"] - bm) / r_["sd_across_days"]; r_["boot_lo95"], r_["boot_hi95"] = np.percentile(be, [2.5, 97.5])
FD = pd.DataFrame(rowsF); SRC += rowsF; ymaxF = float(np.ceil(FD.boot_hi95.max() * 2) / 2)
wE, gE = 0.122, 0.034
for k, g_ in enumerate(EGENES):
    ax = fig.add_axes([XL + k * (wE + gE), 0.068, wE, 0.13])
    for m, col in FM:
        s_ = FD[(FD.gene == g_) & (FD.method == m)]; ax.plot(s_.day, s_.standardized_error, FSTY[m], color=col, ms=5, lw=2.0 if m == "StackOT" else 1.5, label=m, zorder=5 if m == "StackOT" else 3, clip_on=False)
        ax.vlines(s_.day, s_.boot_lo95, s_.boot_hi95, color=col, lw=1.2, zorder=4 if m == "StackOT" else 2, clip_on=False)
    ax.set_xticks(HELD); ax.set_xlim(2.7, 7.3); ax.set_ylim(0, ymaxF); ax.set_title(g_, fontstyle="italic", pad=6)
    if k: ax.set_yticklabels([])
    else: ax.set_ylabel("Error (SD across days)"); hE, lE = ax.get_legend_handles_labels()
fig.legend(hE, lE, loc="lower left", bbox_to_anchor=(XL + 0.06, 0.225), ncol=4, handletextpad=0.5, columnspacing=1.4)
fig.text(XL + 2.5 * wE + 2.5 * gE, 0.012, "Generated day", ha="center", va="bottom", fontsize=10.5)
for s_, x_, y_ in (("A", 0.012, 0.99), ("B", 0.47, 0.99), ("C", 0.012, 0.685), ("D", 0.47, 0.685), ("E", 0.012, 0.265)): panel(fig, s_, x_, y_)
# ---- F: epicardioid course, each interior day held out in turn; StackOT against published generators, each in its own gene space with StackOT
# in the same space (registry 102.18: RESULTS/epi_lodo_compare_rows.csv; registry 104.10: RESULTS/res_epi_comparison_folds.csv, resolution 0.5, no gate).
# Bars = mean over the six held-out days (seed mean per day); points = held-out days; marks = paired bootstrap over held-out days, 95%.
axA = fig.add_axes([0.015, 0.775, 0.44, 0.19]); axA.imshow(plt.imread("../FIGURES/user_schematic_dayX.png")); axA.axis("off")   # A: authors' schematic (crop of user_fig2_interpolation_white.png, panel A)
fig.add_axes, fig.text, fig.legend = _add, _text, _legend
R_ = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/"
EC = pd.read_csv(R_ + "epi_lodo_compare_rows.csv"); EC = EC[EC.seed.astype(str) != "-1"] if "seed" in EC else EC
ER2 = pd.read_csv(R_ + "res_epi_comparison_folds.csv"); ER2 = ER2[(ER2.resolution == 0.5) & (ER2.gate == 0) & (ER2.base == "StackOT")]
PAIRS_F = [("all", "OT-CFM", "OT-CFM", US["otcfm"]), ("scnode2000", "scNODE", "scNODE", US["scnode"]), ("sq500", "Squidiff", "Squidiff", US["squidiff"]), ("sq500", "scGen", "scGen", US["scgen"])]
def fvals(space, method, met):
    if met == "L2_w1":
        x = ER2[(ER2.space == space) & (ER2.other == method)].set_index("hold").sort_index(); return x["L2_w1_base"], x["L2_w1_other"]
    x = EC[(EC.space == space) & (EC.method.isin(["StackOT", method]))].groupby(["method", "held_out_day"])[met].mean()
    return x["StackOT"], x[method]
def fboot(d, n=10000):
    rs = np.random.RandomState(0); d = np.asarray(d); return np.percentile(d[rs.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])
ERF = [("pearson_mean", "Mean over all cells,\nPearson r", "higher", (0, 1.3), [0, 0.5, 1]), ("zero_frac_mae_trainthr", "Zero-fraction\nerror", "lower", (0, 0.5), [0, 0.2, 0.4]),
       ("var_ratio_pc50", "Cell-to-cell variance,\ngenerated / measured", "one", (0, 1.9), [0, 0.5, 1, 1.5]), ("L2_w1", "Distance to measured\ndistributions in clusters", "lower", (0, 0.3), [0, 0.1, 0.2])]
ERF = [ERF[0], ERF[3]]                                    # main figure: the published read-out next to the cluster read-out (all read-outs: Extended Data Fig. 12)
yF, hF = 0.5, 1.2; wF = 2.6; xF = [0.80, 4.45]; yFs = [yF, yF]
for k, (met, yl, better, ylim, yt) in enumerate(ERF):
    ax = fig.add_axes([xF[k] / W, yFs[k] / HF, wF / W, hF / HF]); x = 0; xt = []; xl = []; span = ylim[1] - ylim[0]
    for sp, m, lab, c in PAIRS_F:
        a, b = fvals(sp, m, met); idx = a.index.intersection(b.index); a, b = a[idx], b[idx]
        bar_dots(ax, x, a.values, US["model"], width=0.8, jitter=0.2, seed=1, dot=2.6); bar_dots(ax, x + 1, b.values, c, width=0.8, jitter=0.2, seed=2, dot=2.6)
        g = (np.abs(np.log(b)) - np.abs(np.log(a))) if better == "one" else ((b - a) if better == "lower" else (a - b)); lo, hi = fboot(g.values)
        mark = "*" if lo > 0 else ("†" if hi < 0 else "n.s."); top = max(a.max(), b.max(), 1.0 if better == "one" else -9); yb = min(top, ylim[1] - 0.16 * span) + 0.06 * span
        ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
        ax.text(x + 0.5, yb + 0.035 * span, mark, ha="center", va="bottom", fontsize=9 if mark == "n.s." else 11)
        SRC.append(dict(panel="F", organoid="Epicardioid", quantity=met, comparator=lab, n_days=len(idx), StackOT=a.mean(), comparator_value=b.mean(), gain=g.mean(), ci_lo=lo, ci_hi=hi, call=mark))
        for d_, va, vb in zip(idx, a.values, b.values): SRC.append(dict(panel="F", organoid="Epicardioid", quantity=met, comparator=lab, test_day=d_, StackOT=va, comparator_value=vb))
        xt.append(x + 0.5); xl.append(lab); x += 2.5
    if better == "one": ax.axhline(1, ls="--", color=US["ink"], lw=1.0, zorder=4)
    ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt]); ax.set_xlim(-0.8, x - 0.7); ax.set_xticks(xt); ax.set_xticklabels(xl); ax.tick_params(axis="x", length=0, pad=4); ax.set_ylabel(yl)
fig.legend(handles=[dot_handle(US["model"], "StackOT")] + [dot_handle(c, lab) for _, _, lab, c in PAIRS_F], loc="lower left", bbox_to_anchor=(xF[0] / W - 0.01, (yFs[0] + hF + 0.1) / HF), ncol=5, handlelength=0.9, handletextpad=0.5, columnspacing=1.6, borderaxespad=0)
fig.text(xF[0] / W, (yFs[0] + hF + 0.42) / HF, "Epicardioid organoid", ha="left", va="bottom", fontsize=10.5); panel(fig, "F", 0.012, (yFs[0] + hF + 0.62) / HF)
fig.canvas.draw(); print("check_text", check_text(fig))
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf"); pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, "rows", len(SRC))
