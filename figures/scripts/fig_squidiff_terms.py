# fig_squidiff_terms.py -- registry 99: StackOT against Squidiff and scGen on Squidiff's own read-outs, in Squidiff's 500-gene space.
# Rows of RESULTS/sq_turf_A_rows.csv (archived pseudobulks; scGen from part C). Bars = mean over held-out days of the seed mean; points = held-out days.
# Dashed line = linear interpolation in expression space between the flanking (or first/last) measured days. Marks: paired bootstrap over held-out days
# (registry 97 / 99.1): * StackOT better, † comparator better, n.s. interval includes 0. Optional Cuomo panel from RESULTS/sq_turf_B_rows.csv.
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from naturestyle import user_style, NS, panel, check_text, dotbar, dot_handle
user_style(); R = "../RESULTS/"; OUT = "../FIGURES/fig_squidiff_terms"
d = pd.read_csv(R + "sq_turf_A_rows.csv"); d = d[(d.space == "sq500")]
M = [("StackOT", NS["model"]), ("Squidiff", NS["squidiff"]), ("scGen", "#B07AA1")]
M = [(m, c) for m, c in M if (d.method == m).any()]
MET = [("pearson_mean", "Pearson r of mean\nexpression", "higher"), ("r2_mean", "R² of mean\nexpression", "higher"),
       ("r2_delta", "R² of the change\nfrom the start day", "higher"), ("opposite_sign_fraction", "Genes changing in\nthe wrong direction", "lower")]
GRP = [("leave_one_day_out", "vasc", "Vessel"), ("leave_one_day_out", "ie", "Inner ear"), ("first_and_last", "vasc", "Vessel"), ("first_and_last", "ie", "Inner ear")]
def per_day(design, ds, m, met):
    x = d[(d.design == design) & (d.dataset == ds) & (d.method == m) & (d.seed >= 0)]
    return x.groupby("held_out_day")[met].mean()
def lin(design, ds, met): return d[(d.design == design) & (d.dataset == ds) & (d.method == "Linear interpolation")].groupby("held_out_day")[met].mean()
def boot(v, n=10000):
    rs = np.random.RandomState(0); v = np.asarray(v); return np.percentile(v[rs.randint(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])
H0, DH = 7.4, 2.3; HF = H0 + DH; fy = lambda y: (y * H0 + DH) / HF; fh = lambda h: h * H0 / HF        # third row (Cuomo task, registry 99.10-99.11) added 2026-11-28; upper rows keep their size in inches
fig = plt.figure(figsize=(7.2, HF)); src = []
W, H = 0.355, 0.25; XS, YS = [0.125, 0.625], [0.56, 0.12]
for k, (met, yl, better) in enumerate(MET):
    ax = fig.add_axes([XS[k % 2], fy(YS[k // 2]), W, fh(H)]); panel(fig, "ABCD"[k], XS[k % 2] - 0.085, fy(YS[k // 2] + H + 0.085))
    x = 0; xt = []; vals = []; offax = []; bars = []
    for gi, (design, ds, lab) in enumerate(GRP):
        a = per_day(design, ds, "StackOT", met)
        for j, (m, c) in enumerate(M):
            v = per_day(design, ds, m, met).reindex(a.index)
            if v.notna().sum() == 0: continue
            dotbar(ax, x + j, v.dropna().values, c, width=0.8, jitter=0.18, seed=gi * 7 + j, ms=3.2); vals += list(v.dropna().values); bars.append((x + j, float(v.dropna().mean()), c))
            if met.startswith("r2") and v.mean() < -1: offax.append(f"{m}, {lab.lower()}: mean {v.mean():.1f}")
            src += [dict(panel="ABCD"[k], metric=met, design=design, course=ds, method=m, held_out_day=int(h), value=float(val)) for h, val in v.dropna().items()]
            if m != "StackOT":
                diff = (a - v).dropna(); sd_ = diff.values if better == "higher" else -diff.values; lo, hi = boot(sd_)
                nw, nd = int((sd_ > 0).sum()), len(sd_); mark = f"{nw}/{nd}"     # registry 119: day-consistency count (days StackOT better), no significance mark
                src.append(dict(panel="ABCD"[k], metric=met, design=design, course=ds, method=f"StackOT vs {m}", held_out_day=-1, value=float(diff.mean()), ci_lo=lo, ci_hi=hi, call=f"StackOT better on {nw} of {nd} held-out days"))
                ax.text(x + j, 1.02 + 0.075 * (j - 1), mark, transform=mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes), ha="center", va="bottom", fontsize=8, clip_on=False)
        n = len(M)                                                         # registry 119: linear-interpolation reference line removed
        xt.append(x + (n - 1) / 2); x += n + 0.8
    ax.set_xticks(xt); ax.set_xticklabels([g[2] for g in GRP]); ax.tick_params(axis="x", length=0, pad=3); ax.set_ylabel(yl)
    lo_, hi_ = np.nanmin(vals + [0]), np.nanmax(vals)
    if met.startswith("r2"): lo_ = max(lo_, -1.0); vals = [v_ for v_ in vals if v_ >= -1.0]
    ax.set_ylim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.08 * (hi_ - lo_))
    y0_ = ax.get_ylim()[0]                                               # 12/06: bars whose mean is below the axis get their value written at the axis floor
    for bx, bm, bc in bars:
        if bm < y0_: ax.text(bx, y0_ + 0.02 * (ax.get_ylim()[1] - y0_), f"{bm:.1f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=7.5, color=bc, rotation=90, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    if offax: print("OFF_AXIS (for the legend):", "ABCD"[k], "; ".join(offax))
    sep = (len(M) + 0.8) * 2 - 0.9; ax.plot([sep, sep], [0, 1], color=NS["grey"], lw=0.8, zorder=0, transform=mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes), clip_on=True)
    tr = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text((xt[0] + xt[1]) / 2, -0.14, "One day held out", transform=tr, ha="center", va="top", fontsize=9.5)
    ax.text((xt[2] + xt[3]) / 2, -0.14, "First and last day only", transform=tr, ha="center", va="top", fontsize=9.5)
h = [dot_handle(c, m) for m, c in M] + [mpl.lines.Line2D([], [], ls="none", label="k/n: held-out days on which StackOT is better than that method")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, fy(0.995)), ncol=len(h), frameon=False, handletextpad=0.3, columnspacing=1.4)
# ---- E-G: the differentiation task of the Squidiff study (Cuomo et al. 2020; days 0 and 3 given, days 1 and 2 generated; 203 genes; three seeds). RESULTS/sq_turf_B_rows.csv
B = pd.read_csv(R + "sq_turf_B_rows.csv"); MB = [("StackOT", "StackOT", NS["model"]), ("Squidiff", "Squidiff", NS["squidiff"]), ("scGen", "scGen", "#B07AA1"), ("Squidiff_default_noise", "Squidiff, default noise term", NS["lookup"])]
WI = 7.2; ye, he, we = 0.5, 1.25, 1.4; xe = [0.9, 3.25, 5.68]
ROW = [("pearson_mean", "Pearson r of mean\nexpression"), ("zero_fraction_error", "Zero-fraction error"), ("variance_ratio", "Cell-to-cell variance,\ngenerated / measured")]
for k, (met, yl) in enumerate(ROW):
    ax = fig.add_axes([xe[k] / WI, ye / HF, we / WI, he / HF]); panel(fig, "EFG"[k], (xe[k] - 0.78) / WI, (ye + he + 0.36) / HF); xt = []
    for gi, day in enumerate([1, 2]):
        x0 = gi * (len(MB) + 0.8)
        for j, (m, lab, c) in enumerate(MB):
            v = B[(B.method == m) & (B.day == day) & (B.seed >= 0)].sort_values("seed")[met].values
            if met == "variance_ratio":
                ax.bar(x0 + j, v.mean() - 1, bottom=1, width=0.8, color=mpl.colors.to_rgba(c, 0.38), edgecolor=c, linewidth=1.0, zorder=1)
                ax.scatter(x0 + j + (np.random.RandomState(gi * 7 + j).rand(len(v)) - 0.5) * 0.36, v, s=14, color=c, edgecolor="white", linewidth=0.5, zorder=3)
            else: dotbar(ax, x0 + j, v, c, width=0.8, jitter=0.18, seed=gi * 7 + j, ms=3.2)
            src += [dict(panel="EFG"[k], metric=met, design="Squidiff differentiation task", course="iPSC (Cuomo 2020)", method=lab, held_out_day=day, seed=int(s), value=float(val)) for s, val in zip([42, 43, 44], v)]
        xt.append(x0 + (len(MB) - 1) / 2)
    ax.set_xticks(xt); ax.set_xticklabels(["Day 1", "Day 2"]); ax.tick_params(axis="x", length=0, pad=3); ax.set_ylabel(yl, labelpad=6 if met == "variance_ratio" else 3); ax.set_xlim(-0.8, xt[1] + (len(MB) - 1) / 2 + 0.8)
    if met == "variance_ratio":
        ax.set_yscale("log"); ax.set_ylim(0.01, 60); ax.axhline(1, color=NS["ink"], lw=1.0, zorder=4); ax.set_yticks([0.01, 0.1, 1, 10]); ax.set_yticklabels(["0.01", "0.1", "1", "10"]); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    elif met == "pearson_mean": ax.set_ylim(0, 1.0)
    else: ax.set_ylim(0, 0.5)
fig.text(xe[0] / WI, (ye + he + 0.52) / HF, "Squidiff differentiation task", ha="left", va="bottom", fontsize=10.5)
fig.legend(handles=[dot_handle(NS["lookup"], "Squidiff, default noise term")], loc="lower right", bbox_to_anchor=((xe[2] + we) / WI, (ye + he + 0.48) / HF), frameon=False, handletextpad=0.3, borderaxespad=0)
fig.canvas.draw(); print(check_text(fig)); pd.DataFrame(src).to_csv(OUT + "_source.csv", index=False); fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf")
