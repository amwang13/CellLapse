# fig3d_three_courses_v7.py -- 2026-12-06: Fig. 3d with the epicardioid course added next to the blood-vessel and inner-ear courses.
# Blood-vessel / inner-ear: identical values and drawing rule as gen_user_core_v5.draw(key="res_L2") (RESULTS/res_comparison_folds.csv + PRESCIENT pair).
# Epicardioid: RESULTS/res_epi_comparison_folds.csv (resolution 0.5, gate 0, base StackOT; StackOT and comparator over the clusters covered by both),
# the source of Supplementary Table 6; pairs OT-CFM (all genes), scNODE (2,000), Squidiff (500, sampler without noise term), scGen (500); dashed line
# = REF_B2 (a further part of the measured cells) in the same gene space. One value per held-out day.
from gen_user_core_v5 import *
from matplotlib.lines import Line2D
er = pd.read_csv(R + "res_epi_comparison_folds.csv"); er = er[(er.resolution == 0.5) & (er.gate == 0) & (er.base == "StackOT")]
EP = [("all", "OT-CFM", "Full output\ngene set"), ("scnode2000", "scNODE", "2,000\ngenes"), ("sq500", "Squidiff", "500\ngenes"), ("sq500", "scGen", "500\ngenes")]
def epi(sp, o):
    x = er[(er.space == sp) & (er.other == o)].set_index("hold").sort_index(); f = er[(er.space == sp) & (er.other == "REF_B2")].set_index("hold").sort_index()
    return x.L2_w1_base, x.L2_w1_other, f.L2_w1_other.reindex(x.index).mean()
COL["scGen"] = US["scgen"]
W, H = 7.2, 2.45; fig = plt.figure(figsize=(W, H)); src = []
x0, x1, gap = 0.10, 0.985, 0.022; w = (x1 - x0 - 2 * gap) / 3; yb0, yb1 = 0.22, 0.80; ylim, yt = (0, 0.32), [0, 0.1, 0.2, 0.3]; span = ylim[1]
for j, (ds, dl) in enumerate([("vasc", "Blood-vessel organoid"), ("ie", "Inner-ear organoid"), ("epi", "Epicardioid")]):
    ax = fig.add_axes([x0 + j * (w + gap), yb0, w, yb1 - yb0]); x = 0; xt = []; xl = []
    pairs = [(sp,) + PAIRS[sp] for sp in ["all", "scnode2000", "prescient2000", "sq500"]] if ds != "epi" else [(sp, None, o, None, l) for sp, o, l in EP]
    for sp, cm, cl, gl, gl2 in pairs:
        if ds == "epi": a, b, f = epi(sp, cl)
        else:
            a = vec(ds, sp, MAIN, "res_L2"); b = vec(ds, sp, cm, "res_L2"); d_ = a.index.intersection(b.index); a, b = a[d_], b[d_]
            f = vec(ds, sp, "REF_floor_heldout_other_half", "res_L2").reindex(d_).mean()
        bar_dots(ax, x, a.values, COL[NAME], width=0.8, jitter=0.2, seed=1, dot=2.4); bar_dots(ax, x + 1, b.values, COL[cl], width=0.8, jitter=0.2, seed=2, dot=2.4)
        if np.isfinite(f): ax.plot([x - 0.5, x + 1.5], [f, f], "--", color=US["ink"], lw=1.0, zorder=4)
        g = b - a; wins = int((g > 0).sum()); nd = len(g); top = max(a.max(), b.max()); yb = top + 0.06 * span
        ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
        ax.text(x + 0.5, yb + 0.035 * span, f"{wins}/{nd}", ha="center", va="bottom", fontsize=9)
        src.append(dict(course=ds, comparator=cl, gene_space=gl2.replace("\n", " "), n_days=nd, StackOT=round(a.mean(), 4), comparator_value=round(b.mean(), 4), measured_other_part=round(f, 4), days_StackOT_closer=wins))
        xt.append(x + 0.5); xl.append(gl2); x += 2.6
    ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt] if j == 0 else []); ax.set_xlim(-0.8, x - 0.8); ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=9); ax.tick_params(axis="x", length=0, pad=4)
    ax.set_title(dl, fontsize=10, pad=14, loc="left")
    if j == 0: ax.set_ylabel("Distance to measured\ndistributions in clusters")
    if ds == "epi": ax.legend(handles=[dot_handle(COL["scGen"], "scGen")], loc="upper right", bbox_to_anchor=(1.0, 1.22), frameon=False, handletextpad=0.2, borderaxespad=0, fontsize=9)
fig.canvas.draw(); print(check_text(fig)); S = pd.DataFrame(src); print(S.to_string())
S.to_csv("../FIGURES/fig3d_three_courses_v7_source.csv", index=False); fig.savefig("../FIGURES/fig3d_three_courses_v7.png", dpi=300); fig.savefig("../FIGURES/fig3d_three_courses_v7.pdf")
