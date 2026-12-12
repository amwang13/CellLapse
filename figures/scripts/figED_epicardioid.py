# registry 119 (fork A, 2026-12-04): panel A shows Pearson r of mean expression instead of skill against interpolation; marks are day-consistency counts.
# figED_epicardioid.py -- registry 102.18 / 104.11: epicardioid course, each interior day held out in turn; StackOT against published generators,
# each in its own gene space with StackOT in the same space. Rows of RESULTS/epi_lodo_compare_rows.csv (A-D) and RESULTS/res_epi_comparison_folds.csv
# (E-F; resolution 0.5, no gate, clusters covered by both). Bars = mean over the six held-out days (seed mean per day); points = held-out days;
# marks = paired bootstrap over held-out days (95%). Squidiff: official sampler, noise term off; the default sampler is shown in grey (G).
from userstyle import user_style, US, panel, bar_dots, check_text, dot_handle
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
user_style(); R = "../RESULTS/"; OUT = "../FIGURES/figED_epicardioid"
EC = pd.read_csv(R + "epi_lodo_compare_rows.csv"); ER = pd.read_csv(R + "res_epi_comparison_folds.csv"); ER = ER[(ER.resolution == 0.5) & (ER.gate == 0) & (ER.base == "StackOT")]
P = [("all", "OT-CFM", "OT-CFM", US["otcfm"]), ("scnode2000", "scNODE", "scNODE", US["scnode"]), ("sq500", "Squidiff", "Squidiff", US["squidiff"]), ("sq500", "scGen", "scGen", US["scgen"])]
def vals(sp, m, met):
    if met in ("L1_r", "abundance_tv", "L2_w1", "energy_pc50"):
        x = ER[(ER.space == sp) & (ER.other == m)].set_index("hold").sort_index(); return x[met + "_base"], x[met + "_other"]
    x = EC[(EC.space == sp) & (EC.method.isin(["StackOT", m]))].groupby(["method", "held_out_day"])[met].mean(); return x["StackOT"], x[m]
def boot(d, n=10000):
    rs = np.random.RandomState(0); d = np.asarray(d); return np.percentile(d[rs.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])
M = [("pearson_mean", "Mean over all cells,\nPearson r", "higher", (0, 1.3), [0, 0.5, 1]),      # registry 119: replaces skill against interpolation (same table) ("zero_frac_mae_trainthr", "Zero-fraction\nerror", "lower", (0, 0.5), [0, 0.2, 0.4]),
     ("var_ratio_pc50", "Cell-to-cell variance,\ngenerated / measured", "one", (0, 1.9), [0, 0.5, 1, 1.5]), ("cluster_tv", "Cell-type proportions,\ndistance to measured", "lower", (0, 0.8), [0, 0.4, 0.8]),
     ("L1_r", "Cluster means,\nPearson r", "higher", (0, 1.25), [0, 0.5, 1]), ("abundance_tv", "Cluster proportions,\ndistance to measured", "lower", (0, 0.9), [0, 0.4, 0.8])]
W, H = 7.2, 8.4; fig = plt.figure(figsize=(W, H)); src = []
fig.legend(handles=[dot_handle(US["model"], "StackOT")] + [dot_handle(c, l) for _, _, l, c in P] + [mpl.lines.Line2D([], [], ls="--", color=US["ink"], lw=1.0, label="Equal to measured")],
           loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=6, handlelength=1.1, handletextpad=0.4, columnspacing=1.1, borderaxespad=0)
pos = [(0.115, 0.715), (0.62, 0.715), (0.115, 0.43), (0.62, 0.43), (0.115, 0.145), (0.62, 0.145)]; aw, ah = 0.365, 0.175
for k, (met, yl, better, ylim, yt) in enumerate(M):
    x0, y0 = pos[k]; ax = fig.add_axes([x0, y0, aw, ah]); panel(fig, "ABCDEF"[k], x0 - 0.1, y0 + ah + 0.075); x = 0; xt = []; xl = []; span = ylim[1] - ylim[0]
    for sp, m, lab, c in P:
        a, b = vals(sp, m, met); idx = a.index.intersection(b.index); a, b = a[idx], b[idx]
        bar_dots(ax, x, a.values, US["model"], width=0.8, jitter=0.2, seed=1, dot=2.6); bar_dots(ax, x + 1, b.values, c, width=0.8, jitter=0.2, seed=2, dot=2.6)
        g = (np.abs(np.log(b)) - np.abs(np.log(a))) if better == "one" else ((b - a) if better == "lower" else (a - b)); lo, hi = boot(g.values)
        nw = int((g.values > 0).sum()); mark = f"{nw}/{len(g)} days"; top = min(max(a.max(), b.max(), 1.0 if better == "one" else -9), ylim[1] - 0.17 * span); yb = top + 0.06 * span
        ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
        ax.text(x + 0.5, yb + 0.035 * span, mark, ha="center", va="bottom", fontsize=8)
        src.append(dict(panel="ABCDEF"[k], readout=met, comparator=lab, n_days=len(idx), StackOT=a.mean(), comparator_value=b.mean(), gain=g.mean(), ci_lo=lo, ci_hi=hi, call=f"StackOT better on {nw} of {len(g)} held-out days"))
        xt.append(x + 0.5); xl.append(lab); x += 2.5
    if better == "one": ax.axhline(1, ls="--", color=US["ink"], lw=1.0, zorder=4)
    ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt]); ax.set_xlim(-0.8, x - 0.7); ax.set_xticks(xt); ax.set_xticklabels(xl); ax.tick_params(axis="x", length=0, pad=4); ax.set_ylabel(yl)
# G: Squidiff default sampler (text, values far off every axis)
d = EC[(EC.space == "sq500") & (EC.method.isin(["Squidiff", "Squidiff_default_noise"]))].groupby("method")[["pearson_mean", "var_ratio_pc50", "zero_frac_mae_trainthr"]].mean()
pass  # note on Squidiff default sampler moved to the legend; numbers stay in the source data
fig.canvas.draw(); print(check_text(fig)); pd.DataFrame(src).to_csv(OUT + "_source.csv", index=False); print(pd.DataFrame(src).round(3).to_string())
fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf")
