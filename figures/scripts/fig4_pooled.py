# fig4_pooled.py -- main Fig. 4 (user 11/29: pool all six withheld days instead of day 5 alone). Blood-vessel organoid, each of days 3, 4, 5, 6, 7, 14 withheld in turn,
# seed 42; measured = half B of each withheld day; generated = the cells each method produced for that day; all six days pooled per population.
# Data: RESULTS/usable_cells/vasc_pooled6.npz (fig4_pooled_extract.py). Composition per day is shown in Fig. 2d,e and is not repeated here.
#   A  dot plot of 14 lineage genes in endothelial, mesodermal and neural-crest cells (one 500-gene classifier per fold for every population); size = share detected
#      (value >= tau of that fold), colour = mean; a type with < 30 pooled cells blank; Squidiff lacks MEF2C and LIN28A
#   B  CDH5 per cell, pooled; percentage = exactly zero
#   C  genes detected per cell, of the 500 genes of Squidiff of each fold
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
exec(open("userstyle.py").read()); user_style()
Z = np.load("../RESULTS/usable_cells/vasc_pooled6.npz", allow_pickle=True); DOT = list(Z["dot_genes"]); genes = list(Z["genes"]); DAYS = [3, 4, 5, 6, 7, 14]
M = ["Measured", "StackOT", "Squidiff", "OT-CFM", "scNODE"]; COL = {"Measured": US["ink"], "StackOT": US["model"], "Squidiff": US["squidiff"], "OT-CFM": US["otcfm"], "scNODE": US["scnode"]}
SUB = {"Measured": "6 withheld days", "StackOT": "All genes", "Squidiff": "500 genes", "OT-CFM": "All genes", "scNODE": "2,000 genes"}
TY = ["Endo", "Mesoderm", "NC"]; TYL = {"Endo": "Endo", "Mesoderm": "Meso", "NC": "NC"}; src = []
FG = {d: list(np.load(f"/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/stack_cells/stack_vasc_hold{d}_seed42_meta.npz", allow_pickle=True)["genes"]) for d in DAYS}   # gene list of each fold (differs by fold)
TAU = {d: Z[f"tau|{d}"][[FG[d].index(x) for x in DOT]] for d in DAYS}
def per_cell(m):
    day, lab, D, nd = Z[f"{m}|day"], Z[f"{m}|label"].astype(str), Z[f"{m}|dot"], Z[f"{m}|ndet"]
    T = np.vstack([TAU[int(d)] for d in day]); return day, lab, D, D >= T, nd
W, H = 7.2, 7.6; DH = 5.55; OFF = 2.6; HF = H + DH; fig = plt.figure(figsize=(W, HF))   # 11/29 (codex 116): band below for downstream analyses D-F
_fy = lambda y: (y * H + DH) / HF; _fh = lambda h: h * H / HF; _add, _text, _legend = fig.add_axes, fig.text, fig.legend
fig.add_axes = lambda r, **k: _add([r[0], _fy(r[1]), r[2], _fh(r[3])], **k); fig.text = lambda x, y, s, **k: _text(x, _fy(y), s, **k)
def _leg(*a, **k):
    if "bbox_to_anchor" in k: k["bbox_to_anchor"] = (k["bbox_to_anchor"][0], _fy(k["bbox_to_anchor"][1]))
    return _legend(*a, **k)
fig.legend = _leg; L, R = 0.105, 0.865; gx = 0.022; cw = (R - L - 4 * gx) / 5; X = [L + i * (cw + gx) for i in range(5)]
yA0, yA1 = 0.50, 0.915; vmax = 2.5; PC = {m: per_cell(m) for m in M}
for j, m in enumerate(M):
    ax = fig.add_axes([X[j], yA0, cw, yA1 - yA0]); day, lab, D, DT, nd = PC[m]
    for y in range(len(DOT)): ax.axhline(y, color=US["grid"], lw=0.7, zorder=0)
    for x in range(len(TY)): ax.axvline(x, color=US["grid"], lw=0.7, zorder=0)
    for r, gname in enumerate(DOT):
        y = len(DOT) - 1 - r
        if np.isnan(D[:, r]).all(): continue
        for x, t in enumerate(TY):
            k = lab == t
            if k.sum() < 30: continue
            d_, e_ = float(DT[k, r].mean()), float(D[k, r].mean())
            ax.scatter(x, y, s=3 + 80 * d_, c=[min(e_, vmax)], cmap="viridis", vmin=0, vmax=vmax, edgecolors=US["ink"], linewidths=0.5, zorder=3)
            src.append(dict(panel="A", population=m, gene=gname, cell_type=t, n_cells=int(k.sum()), share_detected=d_, mean_expression=e_))
    ax.set_xlim(-0.6, len(TY) - 0.4); ax.set_ylim(-0.7, len(DOT) - 0.3); ax.set_xticks(range(len(TY))); ax.set_xticklabels([TYL[t] for t in TY], fontsize=9, rotation=90)
    ax.set_yticks(range(len(DOT))); ax.set_yticklabels(DOT[::-1] if j == 0 else [], fontstyle="italic"); ax.tick_params(length=0 if j else 3.5, axis="y")
    fig.text(X[j], yA1 + 0.034, m, fontsize=11.5, fontweight="bold", color=COL[m], va="bottom"); fig.text(X[j], yA1 + 0.012, SUB[m], fontsize=9, color=US["ink"], va="bottom")
# B: CDH5 per cell
yB0 = 0.29; hB = 0.10; bins = np.linspace(-0.25, 2.5, 34); kC = DOT.index("CDH5")
for j, m in enumerate(M):
    ax = fig.add_axes([X[j], yB0, cw, hB]); v = PC[m][2][:, kC]
    ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, color=COL[m], weights=np.full(len(v), 1 / len(v))); ax.set_ylim(0, 0.8); ax.set_xlim(bins[0], bins[-1]); ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 0.4, 0.8]); ax.set_yticklabels(["0", "0.4", "0.8"] if j == 0 else []); z0 = float((v == 0).mean())
    ax.text(0.97, 0.97, f"{z0*100:.0f}% zero", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=COL[m])
    if j == 0: ax.set_ylabel("Share of cells")
    src.append(dict(panel="B", population=m, gene="CDH5", n_cells=len(v), share_exactly_zero=z0, **{f"zero_day{d}": float((v[PC[m][0] == d] == 0).mean()) for d in DAYS}))
fig.text((X[2] + cw / 2) - 0.002, yB0 - 0.038, "CDH5", ha="right", va="top", fontsize=10, fontstyle="italic"); fig.text((X[2] + cw / 2) + 0.002, yB0 - 0.038, " per cell", ha="left", va="top", fontsize=10)
# C: genes detected per cell, of 500
ax = fig.add_axes([0.30, 0.055, 0.50, 0.15])
for x, m in enumerate(M):
    v = PC[m][4].astype(float); vp = ax.violinplot([v], positions=[x], vert=False, widths=0.8, showextrema=False)
    for b_ in vp["bodies"]: b_.set_facecolor(tint(COL[m])); b_.set_edgecolor(COL[m]); b_.set_alpha(1); b_.set_linewidth(0.8)
    md = float(np.median(v)); ax.plot([md, md], [x - 0.3, x + 0.3], color=COL[m], lw=1.6); ax.text(492, x, f"{md:.0f}", ha="right", va="center", fontsize=9, color=COL[m])
    src.append(dict(panel="C", population=m, genes_detected_per_cell_median=md, n_cells=len(v), **{f"median_day{d}": float(np.median(v[PC[m][0] == d])) for d in DAYS}))
ax.axvline(float(np.median(PC["Measured"][4])), color=US["ink"], lw=0.8, ls="--", zorder=0)
ax.set_yticks(range(5)); ax.set_yticklabels(M); ax.invert_yaxis(); ax.set_xlim(0, 500); ax.set_xticks([0, 250, 500]); ax.set_xlabel("Genes detected per cell, of 500")
for tl, m in zip(ax.get_yticklabels(), M): tl.set_color(COL[m])
# legends right of A
axl = fig.add_axes([R + 0.015, yA0, 1 - R - 0.02, yA1 - yA0]); axl.axis("off"); cax = axl.inset_axes([0.08, 0.66, 0.18, 0.26]); cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, vmax), "viridis"), cax=cax); cb.set_ticks([0, 1, 2]); cb.outline.set_visible(False); cb.ax.tick_params(length=2.5, labelsize=9)
axl.text(0.0, 0.955, "Mean\nexpression", transform=axl.transAxes, fontsize=9, va="bottom"); axl.text(0.0, 0.47, "Cells with\ngene\ndetected", transform=axl.transAxes, fontsize=9, va="bottom")
for i, f_ in enumerate([0.25, 0.5, 1.0]): axl.scatter(0.16, 0.38 - 0.075 * i, s=3 + 80 * f_, c="white", edgecolors=US["ink"], linewidths=0.7, transform=axl.transAxes, clip_on=False); axl.text(0.42, 0.38 - 0.075 * i, f"{int(f_*100)}%", transform=axl.transAxes, va="center", fontsize=9)
for s_, x_, y_ in (("A", 0.012, yA1 + 0.06), ("B", 0.012, yB0 + hB + 0.035), ("C", 0.012, 0.235)): panel(fig, s_, x_, y_)
fig.add_axes, fig.text, fig.legend = _add, _text, _legend
# ---- D-F: downstream analyses (fig4_downstream_extract.py; per withheld day, two most frequent types of measured half A; matched cell numbers; descriptive)
import json as _json
DD = _json.load(open("../RESULTS/usable_cells/vasc_downstream6.json"))["days"]
MD = ["StackOT", "Squidiff", "OT-CFM", "scNODE", "Nearest_day", "Flanking_mixture"]; MDL = {"Nearest_day": "Nearest\nday", "Flanking_mixture": "Flanking\nmix"}
COLD = {**COL, "Nearest_day": US["persist"], "Flanking_mixture": US["pca"]}
PAN = [("D_mld_pearson", "Cell-type DE,\nPearson r", (0, 1.05), [0, 0.5, 1]), ("E_pathway_pearson", "Pathway scores,\nPearson r", (0, 1.05), [0, 0.5, 1]), ("F_corr_pearson_0", "Gene-gene correlation,\nPearson r", (-0.1, 1.05), [0, 0.5, 1])]
wP, gP = 0.225, 0.11
for k_, (key, yl, ylim, yt) in enumerate(PAN):
    ax = _add([0.10 + k_ * (wP + gP), (1.15 + OFF) / HF, wP, 1.25 / HF])
    ref = [DD[d]["Measured_A"][key] for d in DD]; ax.axhline(np.mean(ref), color=US["ink"], lw=1.0, ls="--", zorder=1)
    if key.startswith("F_"): ax.axhline(np.mean([DD[d]["Shuffled_A"][key] for d in DD]), color=US["ink"], lw=1.0, ls=":", zorder=1)
    for x, m in enumerate(MD):
        v = np.array([DD[d][m][key] for d in DD if key in DD[d].get(m, {})], float); nd = len(v)
        bar_dots(ax, x, v, COLD[m], width=0.74, jitter=0.2, seed=x, dot=2.4)
        src.append(dict(panel="DEF"[k_], readout=key, population=m, mean_over_days=float(np.mean(v)), n_days=nd, measured_split_half=float(np.mean(ref)), **{f"day{d}": DD[d].get(m, {}).get(key, np.nan) for d in DD}))
    ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{t:g}" for t in yt]); ax.set_xlim(-0.6, len(MD) - 0.4); ax.set_xticks(range(len(MD))); ax.set_xticklabels([MDL.get(m, m).replace("\n", " ") for m in MD], rotation=90, fontsize=9)
    for tl, m in zip(ax.get_xticklabels(), MD): tl.set_color(COLD[m])
    ax.set_ylabel(yl, fontsize=9.5)
    panel(fig, "DEF"[k_], 0.012 + k_ * (wP + gP), (2.75 + OFF) / HF)
from matplotlib.lines import Line2D as _L2
fig.legend(handles=[_L2([], [], color=US["ink"], lw=1.0, ls="--", label="Measured, other half"), _L2([], [], color=US["ink"], lw=1.0, ls=":", label="Measured, genes shuffled")], loc="lower center", bbox_to_anchor=(0.5, (0.02 + OFF) / HF), ncol=2, handlelength=1.6, columnspacing=1.2)
# ---- G: DEG recovery (fig4_deg_extract.py; codex 117): top-K Jaccard by Wilcoxon effect, one type vs rest; units = day x type; equal-day weighting for the mean
from scipy.stats import hypergeom
DG6 = _json.load(open("../RESULTS/usable_cells/vasc_deg6.json"))["days"]; KS = [50, 100, 200]; MG_ = ["Measured_A"] + MD
def units(m, key):
    out_ = []
    for d_, rd in DG6.items():
        for t in rd["types_eval"]:
            v = rd[t].get(m, {})
            if key in v and np.isfinite(v[key]): out_.append((int(d_), t, v[key]))
    return out_
def dmean(u):   # mean over types within day, then over days
    df_ = pd.DataFrame(u, columns=["day", "type", "v"]); return float(df_.groupby("day").v.mean().mean()) if len(df_) else np.nan
chance = {K: float(sum(x / (2 * K - x) * hypergeom(500, K, K).pmf(x) for x in range(0, K + 1))) for K in KS}
axG = _add([0.12, 0.90 / HF, 0.34, 1.30 / HF]); COLG = {**COLD, "Measured_A": US["ink"]}; LABG = {"Measured_A": "Measured, other half", "Nearest_day": "Nearest day", "Flanking_mixture": "Flanking mix"}
for j, m in enumerate(MG_):
    ys = [dmean(units(m, f"top{K}_jaccard")) for K in KS]
    axG.plot(range(3), ys, "-o", color=COLG[m], ms=4.5, lw=2.0 if m == "StackOT" else 1.2, ls="--" if m == "Measured_A" else "-", label=LABG.get(m, m), zorder=5 if m == "StackOT" else 3)
    for K, y_ in zip(KS, ys): src.append(dict(panel="G", readout=f"top{K}_jaccard", population=m, mean_equal_day=y_, n_units=len(units(m, f"top{K}_jaccard")), chance=chance[K]))
axG.plot(range(3), [chance[K] for K in KS], ":", color=US["ink"], lw=1.0, label="Chance")
axG.set_xticks(range(3)); axG.set_xticklabels([f"Top {K}" for K in KS]); axG.set_xlim(-0.3, 2.3); axG.set_ylim(0, 1); axG.set_yticks([0, 0.5, 1]); axG.set_yticklabels(["0", "0.5", "1"]); axG.set_ylabel("DEG overlap with measured,\nJaccard", fontsize=9.5)
axG.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9, handlelength=1.4, labelspacing=0.25)
# G right: top-100 up and down separately, every unit as a point
axG2 = _add([0.79, 0.90 / HF, 0.19, 1.30 / HF])
for j, m in enumerate(MD):
    for s_, key, off in (("up", "top100_up_jaccard", -0.18), ("down", "top100_down_jaccard", 0.18)):
        u = units(m, key); v = np.array([x[2] for x in u]); mu_ = dmean(u)
        axG2.scatter(np.full(len(v), j + off) + (np.random.RandomState(j).rand(len(v)) - 0.5) * 0.12, v, s=6, color=COLD[m], alpha=0.55 if s_ == "up" else 0.55, marker="^" if s_ == "up" else "v", lw=0, zorder=2)
        axG2.plot([j + off - 0.14, j + off + 0.14], [mu_, mu_], color=US["ink"], lw=1.4, zorder=3)
        src.append(dict(panel="G_right", readout=key, population=m, mean_equal_day=mu_, n_units=len(v)))
axG2.set_xticks(range(len(MD))); axG2.set_xticklabels([MDL.get(m, m).replace("\n", " ") for m in MD], rotation=90, fontsize=9)
for tl, m in zip(axG2.get_xticklabels(), MD): tl.set_color(COLD[m])
axG2.set_ylim(0, 1); axG2.set_yticks([0, 0.5, 1]); axG2.set_yticklabels(["0", "0.5", "1"]); axG2.set_ylabel("Top 100, Jaccard\n▲ up  ▼ down", fontsize=9.5); axG2.set_xlim(-0.6, len(MD) - 0.4)
panel(fig, "G", 0.012, 2.55 / HF)
pd.DataFrame(src).to_csv("../FIGURES/fig4_pooled_source.csv", index=False); fig.canvas.draw(); print(check_text(fig))
fig.savefig("../FIGURES/fig4_pooled.png", dpi=300); fig.savefig("../FIGURES/fig4_pooled.pdf")
