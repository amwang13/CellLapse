# fig4_organoids_redraw.py -- redraw of the data panels of user_fig2_interpolation_white.png from stored tables.
# Panel A (hand-drawn schematic) is left as an empty slot. Every plotted number is written to fig4_organoids_redraw_source.csv.
# Sources (read-only):
#   B, C-left : OrganoDynaSim_v2/bench_paper_repro/data/benchmark_v2/{fanout_summary/all_metrics_long.csv,hbvo/metrics_long_interp.csv,
#               fourday/metrics_long_interp.csv}; selection logic copied from bench_paper_repro/fig2.py
#   C-right, D, E, F : OrganoDynaSim_v2/figure_package/data/marker_gene_{trajectories,real_by_day,anchor_days}.csv, flagship.json
#               (model trained on days 0, 6, 14, 21; days 3, 4, 5, 7 held out)
exec(open("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS/housestyle.py").read()); house_style()
from matplotlib import font_manager as fm
for f in ["arial.ttf","arialbd.ttf","ariali.ttf","arialbi.ttf"]: fm.fontManager.addfont("/u/home/a/amwang/miniconda3/envs/fonts/fonts/"+f)
mpl.rcParams["font.sans-serif"]=["Arial"]
import json, pandas as pd
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.2})
O = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"; BV = f"{O}/bench_paper_repro/data/benchmark_v2"; FP = f"{O}/figure_package/data"
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/fig4_organoids_redraw"
MODEL = "#1860A8"; CM = {"Stack": MODEL, "Squidiff": "#7F6BB0", "PCA_linear": "#96BCD6", "Persistence": "#AEB4BA"}
ML = {"Stack": "StackOT", "Squidiff": "Squidiff", "PCA_linear": "PCA-lin", "Persistence": "Persist"}
DS = [("kidney", "Kidney"), ("inner_ear", "Inner-ear"), ("kanton_human", "Cerebral"), ("hbvo", "Blood-vessel")]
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

fig = plt.figure(figsize=(8.6, 7.2))
G1 = fig.add_gridspec(1, 2, left=0.055, right=0.99, top=0.955, bottom=0.745, wspace=0.2, width_ratios=[1, 1.15])
G2 = fig.add_gridspec(1, 3, left=0.055, right=0.99, top=0.615, bottom=0.405, wspace=0.0, width_ratios=[0.475, 0.135, 0.39])
G3 = fig.add_gridspec(1, 2, left=0.055, right=0.99, top=0.265, bottom=0.06, wspace=0.2, width_ratios=[1, 1.0])

# ---------------------------------------------------------------- A: empty slot
axA = fig.add_subplot(G1[0, 0]); axA.set_xticks([]); axA.set_yticks([]); [s.set_visible(False) for s in axA.spines.values()]
letter(fig, axA, "A", dx=-0.046, dy=0.012)

# ---------------------------------------------------------------- B: pseudobulk Pearson r bars
gB = G1[0, 1].subgridspec(1, 4, wspace=0.12); axB = []
for k, (ds, lab) in enumerate(DS):
    ax = fig.add_subplot(gB[0, k]); axB.append(ax)
    for j, m in enumerate(["Stack", "Squidiff", "PCA_linear", "Persistence"]):
        sub = ALL[(ALL.dataset == ds) & (ALL.model == m)].sort_values(["test_day", "seed"]); v = sub["pseudobulk_Pearson"].values
        bar_dots(ax, j, v, CM[m], width=0.7, jitter=0.2, seed=j, dot=2.3)
        for _, r_ in sub.iterrows(): SRC.append(dict(panel="B", organoid=lab, method=ML[m], test_day=r_.test_day, seed=r_.seed, value=r_.pseudobulk_Pearson, bar_mean=v.mean(), n=len(v)))
    ax.set_ylim(0, 1.02); ax.set_xlim(-0.6, 3.6); ax.set_xticks(range(4)); ax.set_xticklabels([ML[m] for m in ["Stack", "Squidiff", "PCA_linear", "Persistence"]], rotation=55, ha="right", rotation_mode="anchor")
    ax.set_title(lab, pad=3); ax.tick_params(axis="x", length=2, pad=1)
    if k: ax.set_yticklabels([])
    else: ax.set_ylabel("Pseudobulk Pearson r")
letter(fig, axB[0], "B", dx=-0.07, dy=0.012)

# ---------------------------------------------------------------- C: scatter (left) and predicted vs observed mean (right)
gC = G2[0, 0].subgridspec(1, 2, wspace=0.55); axC1 = fig.add_subplot(gC[0, 0]); axC2 = fig.add_subplot(gC[0, 1])
lo, hi = 0.5, 1.0
axC1.fill_between([lo, hi], [lo, hi], [hi, hi], color=HS["pale"], lw=0, zorder=0); axC1.plot([lo, hi], [lo, hi], color="#7F8C99", lw=0.9, ls=(0, (4, 2)), zorder=1)
for ds, lab in DS + [("fourday", "4-day")]:
    s_ = MG[MG.dataset == ds]
    if ds == "fourday": axC1.scatter(s_.r_best_base, s_.r_stack, s=13, facecolor="white", edgecolor=HS["ink"], lw=0.9, zorder=4, label=lab)
    else: axC1.scatter(s_.r_best_base, s_.r_stack, s=11, color=DCOL[ds], edgecolor="white", lw=0.3, zorder=3, label=lab)
    for _, r_ in s_.iterrows(): SRC.append(dict(panel="C_left", organoid=lab, test_day=r_.test_day, seed=r_.seed, x_best_baseline_r=r_.r_best_base, y_model_r=r_.r_stack, above_diagonal=bool(r_.r_stack > r_.r_best_base)))
assert MG.r_best_base.min() > lo and MG.r_stack.min() > lo, "points outside the axis range"
axC1.set_xlim(lo, hi); axC1.set_ylim(lo, hi); axC1.set_aspect("equal", adjustable="box"); axC1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); axC1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
axC1.set_xlabel("Best-baseline Pearson r"); axC1.set_ylabel("StackOT Pearson r")
axC1.legend(loc="upper left", handletextpad=0.1, labelspacing=0.15, borderaxespad=0.1, borderpad=0.1, markerscale=1.1)
axC1.text(0.98, 0.03, f"{n_above} of {n_tot}\nabove the line", transform=axC1.transAxes, va="bottom", ha="right", fontsize=7)
T6 = traj[traj.gene_set.isin([l[0] for l in LIN])].copy(); pos = (T6.pred_mean > 0) & (T6.true_mean > 0); n_drop = int((~pos).sum())
print(f"C-right: {len(T6)} gene x held-out-day points in the six lineages; {n_drop} with a zero value cannot be shown on log axes")
for key, lab, col in LIN:
    s_ = T6[(T6.gene_set == key) & pos]; axC2.scatter(s_.true_mean, s_.pred_mean, s=7, color=col, lw=0, zorder=3, label=lab)
    for _, r_ in T6[T6.gene_set == key].iterrows(): SRC.append(dict(panel="C_right", lineage=lab, gene=r_.gene, day=r_.held_out_day, observed_mean=r_.true_mean, predicted_mean=r_.pred_mean, shown=bool(r_.pred_mean > 0 and r_.true_mean > 0)))
vv = np.r_[T6.true_mean[pos].values, T6.pred_mean[pos].values]; a0, a1 = 10 ** np.floor(np.log10(vv.min())), 10 ** np.ceil(np.log10(vv.max()))
axC2.plot([a0, a1], [a0, a1], color="#7F8C99", lw=0.8, ls=(0, (4, 2)), zorder=1); axC2.set_xscale("log"); axC2.set_yscale("log"); axC2.set_xlim(a0, a1); axC2.set_ylim(a0, a1); axC2.set_aspect("equal", adjustable="box")
def plain(v, _):
    return ("%g" % v)
axC2.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(plain)); axC2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(plain)); axC2.minorticks_off()
axC2.set_xlabel("Observed mean (log)"); axC2.set_ylabel("Predicted mean (log)", labelpad=1)
axC2.legend(loc="center left", handletextpad=0.0, labelspacing=0.2, borderaxespad=0.0, borderpad=0.0, markerscale=1.5, bbox_to_anchor=(1.0, 0.5))
letter(fig, axC1, "C", dx=-0.046, dy=0.012)

# ---------------------------------------------------------------- D: lineage mean z-score over days
# z-score: each gene is centred and scaled by the mean and SD of its eight observed day means; the same centre and scale are applied to its predictions.
MIN_EXPR = 0.01                                    # genes whose observed day mean never reaches this value are left out of panel D (z-score not meaningful); 0 keeps all
LOWX = [g for g in RW.index if GSET[g] in [l[0] for l in LIN] and RW.loc[g].max() < MIN_EXPR]; print("D: genes left out (observed mean never above", MIN_EXPR, "):", {g: float(RW.loc[g].max()) for g in LOWX})
GSETD = GSET[~GSET.index.isin(LOWX)]
mu = RW.mean(1); sd = RW.std(1, ddof=0); ZR = RW.sub(mu, axis=0).div(sd, axis=0); ZP = PW.sub(mu, axis=0).div(sd, axis=0)
gD = G2[0, 2].subgridspec(2, 3, wspace=0.14, hspace=0.42); axD = []; XT = [0, 3, 4, 5, 6, 7, 14, 21]
zmin = min(-2.0, np.floor(2 * min((ZR.loc[GSETD[GSETD == k].index].mean() - ZR.loc[GSETD[GSETD == k].index].std(ddof=0)).min() for k, _, _ in LIN)) / 2)
zmax = max(2.0, np.ceil(2 * max((ZR.loc[GSETD[GSETD == k].index].mean() + ZR.loc[GSETD[GSETD == k].index].std(ddof=0)).max() for k, _, _ in LIN)) / 2)
for i, (key, lab, _) in enumerate(LIN):
    ax = fig.add_subplot(gD[i // 3, i % 3]); axD.append(ax); gg = GSETD[GSETD == key].index
    m_ = ZR.loc[gg].mean(); s_ = ZR.loc[gg].std(ddof=0); p_ = ZP.loc[gg].mean()
    ax.axvspan(2.6, 5.4, color=HS["pale"], lw=0, zorder=0); ax.axvspan(6.6, 7.4, color=HS["pale"], lw=0, zorder=0); ax.axhline(0, color="#BDBDBD", lw=0.6, zorder=1)
    ax.fill_between(DAYS, m_ - s_, m_ + s_, color="#D9D9D9", lw=0, zorder=1); ax.plot(DAYS, m_, color=HS["ink"], lw=1.1, zorder=3)
    ax.plot(p_.index, p_.values, color=MODEL, lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax.plot(TRAIN, p_[TRAIN], "o", ms=3.2, mfc="white", mec=MODEL, mew=0.9, zorder=5); ax.plot(HELD, p_[HELD], "o", ms=3.2, color=MODEL, zorder=6)
    assert (m_ - s_).min() >= zmin and (m_ + s_).max() <= zmax and p_.min() >= zmin and p_.max() <= zmax
    ax.set_ylim(zmin, zmax); ax.set_xlim(-1, 22); ax.set_xticks(XT); ax.set_title(f"{lab} (n = {len(gg)})", pad=2, fontsize=7); ax.tick_params(axis="x", length=2)
    ax.set_xticklabels(["0", "3", "", "5", "", "7", "14", "21"] if i // 3 else [])
    if i % 3: ax.set_yticklabels([])
    else: ax.set_ylabel("Mean z-score", labelpad=1)
    if i // 3: ax.set_xlabel("Day", labelpad=1)
    for d in DAYS: SRC.append(dict(panel="D", lineage=lab, genes="|".join(gg), genes_left_out="|".join(g for g in LOWX if GSET[g] == key), day=d, observed_mean_z=m_[d], observed_sd_across_genes=s_[d], predicted_mean_z=p_[d], n_genes=len(gg), day_role="trained" if d in TRAIN else "held-out"))
hD = [Line2D([], [], color=HS["ink"], lw=1.1, label="Observed"), Line2D([], [], color=MODEL, lw=0.8, ls=(0, (3, 2)), label="Predicted"),
      Line2D([], [], marker="o", ls="", mfc="white", mec=MODEL, mew=0.9, ms=3.4, label="Trained day"), Line2D([], [], marker="o", ls="", color=MODEL, ms=3.4, label="Held-out day")]
pD = G2[0, 2].get_position(fig); fig.legend(handles=hD, loc="lower center", bbox_to_anchor=((pD.x0 + pD.x1) / 2, pD.y1 + 0.028), ncol=4, columnspacing=1.2, handletextpad=0.4, borderaxespad=0)
letter(fig, axD[0], "D", dx=-0.06, dy=0.03)

# ---------------------------------------------------------------- E: six marker genes over days
gE = G3[0, 0].subgridspec(2, 3, wspace=0.34, hspace=0.62); axE = []
for i, g_ in enumerate(FLAG):
    ax = fig.add_subplot(gE[i // 3, i % 3]); axE.append(ax); rv = RW.loc[g_]; pv = PW.loc[g_]
    rr = float(np.corrcoef(rv[HELD].values, pv[HELD].values)[0, 1])          # Pearson r over the four held-out days, as in fig_marker_validation.py
    ax.plot(DAYS, rv.values, color="#333333", lw=1.3, zorder=2)
    ax.plot(TRAIN, pv[TRAIN], "o", ms=3.6, mfc="white", mec=MODEL, mew=1.1, zorder=4); ax.plot(HELD, pv[HELD], "o", ms=3.0, color=MODEL, zorder=5)
    ax.set_xticks([0, 6, 14, 21]); ax.set_xlim(-1.2, 22.2); ax.set_ylim(bottom=min(0, -0.04 * max(rv.max(), pv.max()))); ax.tick_params(axis="x", length=2)
    ax.text(0.0, 1.04, g_, transform=ax.transAxes, fontstyle="italic", fontsize=7.5, ha="left", va="bottom"); ax.text(1.0, 1.04, f"r = {rr:.2f}", transform=ax.transAxes, fontsize=7, ha="right", va="bottom")
    for d in DAYS: SRC.append(dict(panel="E", gene=g_, day=d, observed_mean=rv[d], predicted_mean=pv[d], day_role="anchor" if d in TRAIN else "held-out", r_heldout_days=rr))
    print(f"E {g_}: r over held-out days = {rr:.2f}")
pE = G3[0, 0].get_position(fig); fig.text(pE.x0 - 0.048, (pE.y0 + pE.y1) / 2, "Mean expression", rotation=90, va="center", ha="left", fontsize=7.5)
fig.text((pE.x0 + pE.x1) / 2, pE.y0 - 0.05, "Day of differentiation", ha="center", va="bottom", fontsize=7.5)
hE = [Line2D([], [], color="#333333", lw=1.3, label="Observed"), Line2D([], [], marker="o", ls="", mfc="white", mec=MODEL, mew=1.1, ms=3.8, label="Anchor day"), Line2D([], [], marker="o", ls="", color=MODEL, ms=3.2, label="Predicted day")]
fig.legend(handles=hE, loc="lower center", bbox_to_anchor=((pE.x0 + pE.x1) / 2, pE.y1 + 0.03), ncol=3, columnspacing=1.2, handletextpad=0.4, borderaxespad=0)
letter(fig, axE[0], "E", dx=-0.046, dy=0.045)

# ---------------------------------------------------------------- F: error per held-out day for CDH5 and PDGFRA
# absolute error of the day mean, divided by the SD of the gene's eight observed day means (the denominator of the original panel was not found).
# Linear = straight line between the two flanking trained days; Nearest day = nearest trained day (earlier one on a tie); Gene mean = mean over the eight observed days.
gF = G3[0, 1].subgridspec(1, 2, wspace=0.12); axF = []; FM = [("StackOT", MODEL), ("Linear", "#96BCD6"), ("Nearest day", "#3B9A5F"), ("Gene mean", "#D3A21A")]; rowsF = []
for g_ in ["CDH5", "PDGFRA"]:
    rv = RW.loc[g_]; pv = PW.loc[g_]; sc_ = float(rv.std(ddof=0))
    for h in HELD:
        lo_ = max(t for t in TRAIN if t < h); hi_ = min(t for t in TRAIN if t > h); near = lo_ if (h - lo_) <= (hi_ - h) else hi_
        est = {"StackOT": pv[h], "Linear": rv[lo_] + (rv[hi_] - rv[lo_]) * (h - lo_) / (hi_ - lo_), "Nearest day": rv[near], "Gene mean": rv.mean()}
        for m, e in est.items(): rowsF.append(dict(panel="F", gene=g_, day=h, method=m, observed_mean=rv[h], estimate=e, abs_error=abs(e - rv[h]), sd_across_days=sc_, standardized_error=abs(e - rv[h]) / sc_, flank_days=f"{lo_}|{hi_}", nearest_trained_day=near))
FD = pd.DataFrame(rowsF); SRC += rowsF; ymaxF = float(np.ceil(FD.standardized_error.max() * 10) / 10 + 0.1)
for k, g_ in enumerate(["CDH5", "PDGFRA"]):
    ax = fig.add_subplot(gF[0, k]); axF.append(ax)
    for m, col in FM:
        s_ = FD[(FD.gene == g_) & (FD.method == m)]; ax.plot(s_.day, s_.standardized_error, "-o", color=col, ms=3.2, lw=1.2, label=m, zorder=5 if m == "StackOT" else 3, clip_on=False)
    ax.set_xticks(HELD); ax.set_xlim(2.6, 7.4); ax.set_ylim(0, ymaxF); ax.set_title(g_, fontstyle="italic", pad=3); ax.set_xlabel("Held-out day")
    if k: ax.set_yticklabels([])
    else: ax.set_ylabel("Error / SD across days")
axF[1].legend(loc="upper right", handletextpad=0.4, labelspacing=0.2, borderaxespad=0.0)
letter(fig, axF[0], "F", dx=-0.07, dy=0.012)

fig.canvas.draw(); rep = check_text(fig); print("check_text", rep)
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf")
pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, "rows", len(SRC))
