# fig_supp8_sampling_ablation.py -- Supplementary Fig. 8 of the Dec-09 manuscript, redrawn to the layout the PI approved.
# Nothing is recomputed: every point is read from REVISION_20261208/RESULTS/k2_*_twolevel_all.csv, which hold the paired
# bootstrap of CellLapse against the no-learned-dynamics control (same encoder, adapter and count decoder; temporal
# integration replaced by time-weighted sampling of the flanking measured days).
#   a  energy distance in 50 principal components, CellLapse minus control: below zero favors CellLapse
#   b  coverage of measured cells in percentage points, CellLapse minus control: above zero favors CellLapse
# Filled marker: the paired 95% interval excludes zero. Open marker: it includes zero.
import os, sys, pandas as pd, numpy as np, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
os.chdir("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/SCRIPTS")
from userstyle import user_style, US, CT, check_text
user_style()
R = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/REVISION_20261208/RESULTS/"
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/REVISION_20261209/FIGURES/SuppFig8_sampling_ablation"

# rows top to bottom, with the file each design's table lives in
DESIGNS = [("e0", "Endpoints only"), ("a_0_6_21", "Days 0, 6 and 21"), ("a_0_3_21", "Days 0, 3 and 21"),
           ("a4", "Four sampled days"), ("dense", "One day withheld")]
SYS = [("blood vessel", "Blood vessel organoid", US["model"], "o"), ("inner ear", "Inner ear organoid", CT["Mural"], "s")]
PAN = [("energy_pc50", "Energy distance", "Below zero favors CellLapse", "CellLapse minus control", 1.0),
       ("coverage_measured", "Coverage of measured cells", "Above zero favors CellLapse", "CellLapse minus control (percentage points)", 100.0)]

rows = []
for tag, lab in DESIGNS:
    t = pd.read_csv(R + "k2_%s_twolevel_all.csv" % tag)
    t = t[t["vs"].astype(str).str.contains("A2")]
    for met, *_ in PAN:
        for course, *_ in SYS:
            q = t[(t.metric == met) & (t.course == course)]
            if len(q) == 0: continue
            r = q.iloc[0]
            rows.append(dict(design=tag, design_label=lab, course=course, metric=met, full_model=r.full_model,
                             control=r.reference, difference=r.mean_diff, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                             excludes_zero=bool(r.excludes_zero), n_pairs=int(r.n_pairs)))
D = pd.DataFrame(rows)
D.to_csv(OUT + "_source.csv", index=False)
print(D.to_string(index=False))

W, H = 7.2, 3.6; fig = plt.figure(figsize=(W, H))
AX = [fig.add_axes([0.205, 0.305, 0.305, 0.490]), fig.add_axes([0.625, 0.305, 0.345, 0.490])]
OFF = {"blood vessel": 0.17, "inner ear": -0.17}
for p, (met, title, sub, xlab, scale) in enumerate(PAN):
    ax = AX[p]
    for i, (tag, lab) in enumerate(DESIGNS):
        y = len(DESIGNS) - 1 - i
        got = False
        for course, _, col, mk in SYS:
            q = D[(D.design == tag) & (D.metric == met) & (D.course == course)]
            if len(q) == 0: continue
            got = True; r = q.iloc[0]; yy = y + OFF[course]
            ax.plot([r.ci_lo * scale, r.ci_hi * scale], [yy, yy], "-", color=col, lw=1.3, zorder=2,
                    solid_capstyle="butt")
            for e in (r.ci_lo, r.ci_hi):
                ax.plot([e * scale, e * scale], [yy - 0.12, yy + 0.12], "-", color=col, lw=1.3, zorder=2)
            ax.plot(r.difference * scale, yy, mk, ms=6.5, mfc=col if r.excludes_zero else "white",
                    mec=col, mew=1.4, zorder=3)
        if got: ax.axhline(y, color=US["grid"], lw=0.8, zorder=0)
        if not got:
            ax.text(0.02, y, "Not scored", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=9, color=US["dgrey"])
    ax.axvline(0, color=US["dgrey"], lw=1.0, zorder=1)
    ax.set_ylim(-0.6, len(DESIGNS) - 0.4); ax.set_yticks(range(len(DESIGNS)))
    ax.set_yticklabels([l for _, l in DESIGNS][::-1] if p == 0 else [], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_xlabel(xlab, fontsize=9.5, labelpad=2)
    fig.text(ax.get_position().x0, 0.955, title, fontsize=10.5, fontweight="bold", color=US["ink"], va="top", ha="left")
    fig.text(ax.get_position().x0, 0.875, sub, fontsize=9, color=US["dgrey"], va="top", ha="left")
AX[0].set_xlim(-2.6, 4.0); AX[0].set_xticks([-2, -1, 0, 1, 2, 3, 4])
AX[1].set_xlim(-24, 26); AX[1].set_xticks([-20, -10, 0, 10, 20])
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker=mk, ls="", mfc=col, mec=col, ms=6.5, label=lab) for _, lab, col, mk in SYS],
           loc="lower center", bbox_to_anchor=(0.6, 0.055), ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.4,
           fontsize=9.5)
fig.text(0.5, 0.012, "Filled symbols, the paired 95% interval excludes zero. The inner ear course was not run in the two three-day designs.",
         ha="center", va="bottom", fontsize=9, color=US["dgrey"])
fig.text(0.012, 0.962, "a", fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])
fig.text(0.545, 0.962, "b", fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])
fig.canvas.draw(); print(check_text(fig))
for e in ("png", "pdf", "svg"):
    with mpl.rc_context({"svg.fonttype": "none"}): fig.savefig(OUT + "." + e, dpi=300)
print("saved", OUT)
