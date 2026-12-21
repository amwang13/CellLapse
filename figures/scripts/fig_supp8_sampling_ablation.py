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
from userstyle import user_style, US, CT, check_text, bar_dots
import json, glob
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

W, H = 10.3, 3.6; fig = plt.figure(figsize=(W, H))
K = 7.2 / W                      # panels a and b keep the physical geometry of the approved two-panel layout
AX = [fig.add_axes([0.205 * K, 0.305, 0.305 * K, 0.490]), fig.add_axes([0.625 * K, 0.305, 0.345 * K, 0.490]),
      fig.add_axes([0.762, 0.305, 0.213, 0.490])]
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
    fig.text(ax.get_position().x0, 0.90, title, fontsize=10.5, fontweight="bold", color=US["ink"], va="top", ha="left")
AX[0].set_xlim(-2.6, 4.0); AX[0].set_xticks([-2, -1, 0, 1, 2, 3, 4])
AX[1].set_xlim(-24, 26); AX[1].set_xticks([-20, -10, 0, 10, 20])
# ---- c  latent dimension: every point a withheld day, mean of three seeds; bar, the mean over days.
# Read from interp_gen/scores_zdim/zdim_*.json (zdim_score.py, pre-registered in zdim/SPEC_zdim.md).
# Nothing is recomputed here. The band is the spread between three seeds at 60 dimensions.
ZR = []
for zf in sorted(glob.glob("/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/scores_zdim/zdim_*.json")):
    for zr in json.load(open(zf))["rows"]:
        if zr["method"] in ("z30", "z60", "z120"):
            ZR.append({"ds": zr["ds"], "hold": zr["hold"], "z": int(zr["method"][1:]), "w1": zr["w1_pc50"]})
ZD = pd.DataFrame(ZR)
ZP = ZD.groupby(["ds", "hold", "z"]).w1.agg(["mean", "std"]).reset_index()
ZTOL = ZP[ZP.z == 60].groupby("ds")["std"].mean().to_dict()
ZW = ZP.pivot_table(index=["ds", "hold"], columns="z", values="mean")
axc = AX[2]; ZSYS = [("vasc", "Blood vessel", US["model"]), ("ie", "Inner ear", CT["Mural"])]
zx, zlab, zsrc = [], [], []
for si, (zds, zdslab, zcol) in enumerate(ZSYS):
    b0 = si * 2.9
    axc.add_patch(plt.Rectangle((b0 - 0.72, -ZTOL[zds]), 2.44, 2 * ZTOL[zds], color=US["grid"], zorder=0))
    zsub = ZW.loc[zds]
    for zi, zz in enumerate((30, 120)):
        dd = (zsub[zz] - zsub[60]).values
        bar_dots(axc, b0 + zi, dd, zcol, width=0.62, jitter=0.15, seed=10 + si * 2 + zi, dot=3.0, err=False)
        if zds == "ie":   # inner ear is drawn with squares in panels a and b and in the shared key
            _ms = mpl.markers.MarkerStyle("s"); axc.collections[-1].set_paths([_ms.get_path().transformed(_ms.get_transform())])
        zx.append(b0 + zi); zlab.append(str(zz))
        for hh, vv in zip(zsub.index, dd):
            zsrc.append({"course": zdslab, "withheld_day": int(hh), "latent_dimension": zz,
                         "delta_w1_pc50_vs_60": round(float(vv), 4), "seed_sd_at_60": round(ZTOL[zds], 4)})
pd.DataFrame(zsrc).to_csv(OUT + "_panelc_source.csv", index=False)
axc.axhline(0, color=US["ink"], lw=1.0, zorder=2)
axc.set_xticks(zx); axc.set_xticklabels(zlab, fontsize=9.5); axc.set_xlim(-0.95, 4.85)
zy0, zy1 = axc.get_ylim(); axc.set_ylim(zy0, zy1 + 0.16 * (zy1 - zy0))
axc.set_xlabel("Latent dimension", fontsize=9.5, labelpad=2)
axc.set_ylabel("Distance minus 60 dimensions", fontsize=9.5, labelpad=2)
for sp_ in ("top", "right"): axc.spines[sp_].set_visible(False)
for si, (zds, zdslab, zcol) in enumerate(ZSYS):
    axc.text(si * 2.9 + 0.5, 1.02, zdslab, transform=axc.get_xaxis_transform(), ha="center", va="bottom",
             fontsize=8.5, color=zcol)
fig.text(axc.get_position().x0, 0.90, "Latent dimension", fontsize=10.5, fontweight="bold", color=US["ink"], va="top", ha="left")

from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker=mk, ls="", mfc=col, mec=col, ms=6.5, label=lab) for _, lab, col, mk in SYS],
           loc="lower center", bbox_to_anchor=(0.6 * K, 0.055), ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.4,
           fontsize=9.5)
fig.text(0.012 * K, 0.962, "A", fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])
fig.text(0.545 * K, 0.962, "B", fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])
fig.text(0.705, 0.962, "C", fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])
fig.canvas.draw(); print(check_text(fig))
for e in ("png", "pdf", "svg"):
    with mpl.rc_context({"svg.fonttype": "none"}): fig.savefig(OUT + "." + e, dpi=300)
print("saved", OUT)
