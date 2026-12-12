# fig6_systems.py (11/29 reorganisation, codex 116): Fig. 6 = generality across systems only. A design table, B four organoids, C StackOT vs best simple estimate,
# D first-and-last-day design over six courses (from ED5 data), E epicardioid vs published generators. Blood-vessel marker panels moved to Fig. 3 / Extended Data.
# (derived from fig4_organoids_user.py -- redraw of the data panels of user_fig2_interpolation_white.png from stored tables.
# Panel A (hand-drawn schematic) is left as an empty slot. Every plotted number is written to fig4_organoids_user_source.csv.
# Sources (read-only):
#   B, C-left : OrganoDynaSim_v2/bench_paper_repro/data/benchmark_v2/{fanout_summary/all_metrics_long.csv,hbvo/metrics_long_interp.csv,
#               fourday/metrics_long_interp.csv}; selection logic copied from bench_paper_repro/fig2.py
#   C-right, D, E, F : OrganoDynaSim_v2/figure_package/data/marker_gene_{trajectories,real_by_day,anchor_days}.csv, flagship.json
#               (model trained on days 0, 6, 14, 21; days 3, 4, 5, 7 held out)
# user-style version (userstyle.py): panels A (slot), B, C (scatter only), D, E (= old F). Old C-right (log scatter) and old E (six marker genes, shown in fig3 C) are dropped.
import sys; sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from userstyle import user_style, US, CT, panel, bar_dots, check_text, dot_handle, tint
user_style(); PALE = "#E9F0F8"
import json, pandas as pd
from matplotlib.lines import Line2D
O = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"; BV = f"{O}/bench_paper_repro/data/benchmark_v2"; FP = f"{O}/figure_package/data"
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/FIGURES/fig6_systems"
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
print("C breakdown", MG.groupby("dataset").agg(n=("r_stack", "size"), days=("test_day", "nunique"), seeds=("seed", "nunique"), above=("r_stack", lambda v: 0)).to_dict()); print("C above by dataset", (MG.r_stack > MG.r_best_base).groupby(MG.dataset).sum().to_dict())

# ---------------------------------------------------------------- data: marker tables
traj = pd.read_csv(f"{FP}/marker_gene_trajectories.csv"); real = pd.read_csv(f"{FP}/marker_gene_real_by_day.csv"); anch = pd.read_csv(f"{FP}/marker_gene_anchor_days.csv")
FLAG = list(json.load(open(f"{FP}/flagship.json")).values()); DAYS = sorted(real.day.unique()); TRAIN = sorted(anch.anchor_day.unique()); HELD = sorted(traj.held_out_day.unique())
RW = real.pivot_table(index="gene", columns="day", values="real_mean")[DAYS]
PW = pd.concat([anch.rename(columns={"anchor_day": "day"})[["gene", "day", "pred_mean"]], traj.rename(columns={"held_out_day": "day"})[["gene", "day", "pred_mean"]]]) \
       .pivot_table(index="gene", columns="day", values="pred_mean")
GSET = real.drop_duplicates("gene").set_index("gene")["gene_set"]
print("train days", TRAIN, "held-out days", HELD, "prediction days", list(PW.columns))


W, H = 7.2, 7.45; DH = 0.0; HF = H + DH; fig = plt.figure(figsize=(W, HF)); XL, XR = 0.085, 0.56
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
lo, hi = 0.5, 1.0; wC = 0.205; axC = fig.add_axes([XL, 0.40, wC, wC * W / H])
axC.fill_between([lo, hi], [lo, hi], [hi, hi], color=PALE, lw=0, zorder=0); axC.plot([lo, hi], [lo, hi], color=US["dgrey"], lw=1.0, ls=(0, (4, 2)), zorder=1)
for ds, lab in DS + [("fourday", "4-day")]:
    s_ = MG[MG.dataset == ds]
    if ds == "fourday": axC.scatter(s_.r_best_base, s_.r_stack, s=22, facecolor="white", edgecolor=US["ink"], lw=1.0, zorder=4, label=lab)
    else: axC.scatter(s_.r_best_base, s_.r_stack, s=20, color=DCOL[ds], edgecolor="white", lw=0.3, zorder=3, label=lab)
    for _, r_ in s_.iterrows(): SRC.append(dict(panel="C", organoid=lab, test_day=r_.test_day, seed=r_.seed, x_best_baseline_r=r_.r_best_base, y_model_r=r_.r_stack, above_diagonal=bool(r_.r_stack > r_.r_best_base)))
assert MG.r_best_base.min() > lo and MG.r_stack.min() > lo
axC.set_xlim(lo, hi); axC.set_ylim(lo, hi); axC.set_xticks([0.5, 0.75, 1.0]); axC.set_yticks([0.5, 0.75, 1.0]); axC.set_xticklabels(["0.5", "0.75", "1"]); axC.set_yticklabels(["0.5", "0.75", "1"])
axC.set_xlabel("Best simple estimate, r"); axC.set_ylabel("StackOT, r"); axC.set_title(f"{n_above} of {n_tot} above the line", pad=6)
hC, lC = axC.get_legend_handles_labels(); fig.legend(hC, lC, loc="lower left", bbox_to_anchor=(XL + wC + 0.01, 0.40), ncol=1, handletextpad=0.1, labelspacing=0.3, borderaxespad=0, markerscale=1.2)
# ---- D: first and last day only, six courses (values of Extended Data Fig. 5 / figED_firstlast_user.py, same tables and rules)
R5 = "../RESULTS/"; MAIN5 = "Stack_R1_without_composition_component"
e5 = pd.read_csv(R5 + "interp_e0_table.csv", low_memory=False); e5 = e5[e5.design == "two ends only (E0)"].assign(code=lambda d: d.dataset.map({"vascular organoid": "vasc", "inner-ear organoid": "ie"}))
c5 = pd.read_csv(R5 + "interp_confirm_table.csv", low_memory=False); c5 = c5[c5.design_code == "e0"].assign(code=lambda d: d.dataset_code)
T5 = pd.concat([e5, c5], ignore_index=True); T5 = T5[T5.block.isin(["skill", "population"]) & (T5.variant.isin(["native", "measured"]))]
T5 = T5[~T5.day.astype(str).str.contains("all|mean|days")]; T5["value"] = pd.to_numeric(T5.value, errors="coerce")
CODES5 = [("vasc", "Vessel"), ("ie", "Inner ear"), ("epi", "Epicardioid"), ("mcc", "hESC-endo"), ("lung", "Lung"), ("adr", "Adrenal")]; SEALED = {"epi", "mcc", "lung", "adr"}
def v5(code, method, space, met):
    x = T5[(T5.code == code) & (T5.method == method) & (T5.gene_space == space) & (T5.metric == met) & (T5.seed == "seed-averaged")]
    return float(x.groupby("day").value.mean().mean()) if len(x) else np.nan
def ndays5(code):
    x = T5[(T5.code == code) & (T5.method == MAIN5) & (T5.metric == "zero_frac_mae_trainthr")]; return int(x.day.nunique())
COMP5 = [("OT_CFM", "all", "OT-CFM, full gene set", US["otcfm"]), ("scNODE", "scnode2000", "scNODE, 2,000 genes", US["scnode"])]
MET5 = [("zero_frac_mae_trainthr", "Zero-fraction\nerror", "lower"), ("total_variance_ratio", "Total variance ratio,\nfull gene set", "one")]
wD5, hD5, gxD5, gyD5, yD50 = 0.19, 0.10, 0.04, 0.05, 0.40
for i, (met, ml, better) in enumerate(MET5):
    for j, (cm, sp, cl, col) in enumerate(COMP5):
        ax = fig.add_axes([XR + j * (wD5 + gxD5), yD50 + (1 - i) * (hD5 + gyD5), wD5, hD5]); nwin = 0
        for k, (code, lab) in enumerate(CODES5):
            a, b = v5(code, MAIN5, sp, met), v5(code, cm, sp, met)
            ax.plot([k, k], [a, b], "-", color=US["grey"], lw=1.2, zorder=1); ax.plot(k, b, "s", ms=5, color=col, mec="white", mew=0.5, zorder=3); ax.plot(k, a, "o", ms=5.5, color=US["model"], mec="white", mew=0.5, zorder=4)
            win = (abs(np.log2(a)) < abs(np.log2(b))) if better == "one" else (a < b); nwin += int(win)
            SRC.append(dict(panel="D", metric=met, comparator=cl, course=lab, sealed=code in SEALED, stackot=a, comparator_value=b, stackot_closer=bool(win)))
        if better == "one":
            ax.set_yscale("log"); ax.set_ylim(0.035, 2.2); ax.axhline(1, color=US["ink"], lw=0.8, ls=":"); ax.set_yticks([0.1, 1]);  # 12/06: one scale for both comparators
            ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f"{y:g}")); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        else: ax.set_ylim(0, 0.45); ax.set_yticks([0, 0.2, 0.4]); ax.set_yticklabels(["0", "0.2", "0.4"])
        ax.set_xlim(-0.6, len(CODES5) - 0.4); ax.set_xticks(range(len(CODES5)))
        ax.set_xticklabels([l for _, l in CODES5] if i == 1 else [], rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
        for tl, (code, _) in zip(ax.get_xticklabels(), CODES5): tl.set_fontweight("bold" if code in SEALED else "normal")
        ax.set_title(f"{nwin} of {len(CODES5)}", fontsize=9.5, pad=3)
        if j == 0: ax.set_ylabel(ml, fontsize=9.5)  # 12/06: tick labels kept on both panels
        if i == 0: fig.text(XR + j * (wD5 + gxD5), yD50 + 2 * hD5 + gyD5 + 0.03, cl, fontsize=10, color=col, fontweight="bold", va="bottom")
# ---- A: design table: which courses enter which test, and how many generated days (all counts read from the tables)
nB = {lab: int(ALL[ALL.dataset == ds].test_day.nunique()) for ds, lab in DS}; nB["4-day"] = int(ALL[ALL.dataset == "fourday"].test_day.nunique())
ROWS_A = [("Kidney", nB.get("Kidney"), None, None, False), ("Inner ear", nB.get("Inner ear"), ndays5("ie"), None, False), ("Cerebral", nB.get("Cerebral"), None, None, False),
          ("Blood vessel", nB.get("Blood vessel"), ndays5("vasc"), None, False), ("4-day endoderm", nB.get("4-day"), None, None, False), ("Epicardioid", None, ndays5("epi"), 6, True),
          ("hESC to endothelium", None, ndays5("mcc"), None, True), ("Fetal lung", None, ndays5("lung"), None, True), ("Fetal adrenal", None, ndays5("adr"), None, True)]
COLS_A = ["One day\nwithheld", "First\nand last\nonly", "Published\ngenerators"]
axA = fig.add_axes([0.235, 0.715, 0.235, 0.20]); axA.set_xlim(-0.5, 2.5); axA.set_ylim(len(ROWS_A) - 0.5, -0.5); axA.axis("off")
for r, (lab, b_, d_, e_, sealed) in enumerate(ROWS_A):
    fig.text(0.23, 0.715 + 0.205 * (1 - (r + 0.5) / len(ROWS_A)), lab, ha="right", va="center", fontsize=9.5, fontweight="bold" if sealed else "normal")
    for c, v in enumerate((b_, d_, e_)):
        if v:
            axA.scatter(c, r, s=150, color=tint(US["model"]), edgecolor=US["model"], lw=1.0, zorder=3); axA.text(c, r, str(v), ha="center", va="center", fontsize=8.5, zorder=4)
            SRC.append(dict(panel="A", course=lab, test=COLS_A[c].replace("\n", " "), n_generated_days=v, sealed=sealed))
for c, t in enumerate(COLS_A): axA.text(c, -0.85, t, ha="center", va="bottom", fontsize=8.5)

for s_, x_, y_ in (("A", 0.012, 0.99), ("B", 0.47, 0.99), ("C", 0.012, 0.685), ("D", 0.47, 0.685), ("E", 0.012, 0.30)): panel(fig, s_, x_, y_)
# ---- F: epicardioid course, each interior day held out in turn; StackOT against published generators, each in its own gene space with StackOT
# in the same space (registry 102.18: RESULTS/epi_lodo_compare_rows.csv; registry 104.10: RESULTS/res_epi_comparison_folds.csv, resolution 0.5, no gate).
# Bars = mean over the six held-out days (seed mean per day); points = held-out days; marks = paired bootstrap over held-out days, 95%.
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
       ("var_ratio_pc50", "Cell-to-cell variance,\ngenerated / measured", "one", (0, 1.9), [0, 0.5, 1, 1.5]), ("L2_w1", "Distance to measured\ndistributions, clusters", "lower", (0, 0.3), [0, 0.1, 0.2])]
ERF = [ERF[0], ERF[3]]                                    # main figure: the published read-out next to the cluster read-out (all read-outs: Extended Data Fig. 12)
yF, hF = 0.50, 1.10; wF = 2.6; xF = [0.80, 4.45]; yFs = [yF, yF]
for k, (met, yl, better, ylim, yt) in enumerate(ERF):
    ax = fig.add_axes([xF[k] / W, yFs[k] / HF, wF / W, hF / HF]); x = 0; xt = []; xl = []; span = ylim[1] - ylim[0]
    for sp, m, lab, c in PAIRS_F:
        a, b = fvals(sp, m, met); idx = a.index.intersection(b.index); a, b = a[idx], b[idx]
        bar_dots(ax, x, a.values, US["model"], width=0.8, jitter=0.2, seed=1, dot=2.6); bar_dots(ax, x + 1, b.values, c, width=0.8, jitter=0.2, seed=2, dot=2.6)
        g = (np.abs(np.log(b)) - np.abs(np.log(a))) if better == "one" else ((b - a) if better == "lower" else (a - b)); lo, hi = fboot(g.values)
        mark = "*" if lo > 0 else ("†" if hi < 0 else "n.s."); top = max(a.max(), b.max(), 1.0 if better == "one" else -9); yb = min(top, ylim[1] - 0.16 * span) + 0.06 * span
        ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
        ax.text(x + 0.5, yb + 0.035 * span, mark, ha="center", va="bottom", fontsize=9 if mark == "n.s." else 11)
        SRC.append(dict(panel="E", organoid="Epicardioid", quantity=met, comparator=lab, n_days=len(idx), StackOT=a.mean(), comparator_value=b.mean(), gain=g.mean(), ci_lo=lo, ci_hi=hi, call=mark))
        for d_, va, vb in zip(idx, a.values, b.values): SRC.append(dict(panel="E", organoid="Epicardioid", quantity=met, comparator=lab, test_day=d_, StackOT=va, comparator_value=vb))
        xt.append(x + 0.5); xl.append(lab); x += 2.5
    if better == "one": ax.axhline(1, ls="--", color=US["ink"], lw=1.0, zorder=4)
    ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt]); ax.set_xlim(-0.8, x - 0.7); ax.set_xticks(xt); ax.set_xticklabels(xl); ax.tick_params(axis="x", length=0, pad=4); ax.set_ylabel(yl)
fig.legend(handles=[dot_handle(US["model"], "StackOT")] + [dot_handle(c, lab) for _, _, lab, c in PAIRS_F], loc="lower left", bbox_to_anchor=(xF[0] / W - 0.01, (yFs[0] + hF + 0.1) / HF), ncol=5, handlelength=0.9, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
fig.text(0.06, 0.268, "Epicardioid organoid", ha="left", va="bottom", fontsize=10.5)
fig.canvas.draw(); print("check_text", check_text(fig))
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf"); pd.DataFrame(SRC).to_csv(OUT + "_source.csv", index=False); print("wrote", OUT, "rows", len(SRC))
