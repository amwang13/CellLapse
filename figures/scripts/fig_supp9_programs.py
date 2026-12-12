# fig_module_programs.py -- directive item 4 as one figure: the six prespecified developmental programs,
# scored inside each annotated population on withheld days. Plots RESULTS/module_scores_bypop_summary.csv only;
# nothing is recomputed. One message per panel: ahead of the published generators, behind the simple references.
# Modules run down the y axis so their full names fit; the difference runs along x.
import os, sys, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
H = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"
sys.path.insert(0, H + "SCRIPTS"); os.chdir(H + "SCRIPTS")
exec(open("userstyle.py").read()); user_style()

T = pd.read_csv("../REVISION_20261208/RESULTS/module_scores_bypop_summary.csv")
PUB = {"OT_CFM", "scNODE", "PRESCIENT_kegg", "PRESCIENT_kegg_from_previous_day",
       "PRESCIENT_uniform", "PRESCIENT_uniform_from_previous_day"}
REF = {"REF_mixture_flanking_days", "REF_nearest_day_cells", "REF_half_A_measured",
       "K1_scVI_latent_OTCFM_count_decoder"}
T["gain"] = -T.mean_diff                      # mean_diff is CellLapse minus the other arm, so above zero means CellLapse is closer
MOD = ["mesoderm induction", "vascular progenitor specification", "endothelial differentiation",
       "endothelial maturation", "mural differentiation", "neural crest specification"]
SHORT = ["Mesoderm induction", "Vascular progenitor", "Endothelial differentiation",
         "Endothelial maturation", "Mural differentiation", "Neural crest specification"]
CLIP = 3.0                                     # a few comparisons run past this; they are drawn at the edge as arrowheads

fig = plt.figure(figsize=(7.2, 3.55))
rs = np.random.RandomState(0)
AX = [fig.add_axes([0.275, 0.285, 0.335, 0.465]), fig.add_axes([0.645, 0.285, 0.335, 0.465])]
for k, (ax, grp, title, col) in enumerate([(AX[0], PUB, "Comparisons with\npublished models", US["model"]),
                                           (AX[1], REF, "Comparisons with internal\nreferences and controls", US["dgrey"])]):
    d = T[T["CellLapse against"].isin(grp)].copy()
    for i, m in enumerate(MOD):
        v = d[d.module == m]
        y = i + rs.uniform(-0.26, 0.26, len(v))
        x = np.clip(v.gain.values, -CLIP, CLIP); out = np.abs(v.gain.values) > CLIP
        sig = v.excludes_zero.values
        ax.scatter(x[~sig], y[~sig], s=8, facecolor="white", edgecolor=US["grey"], linewidth=0.6, zorder=2)
        ax.scatter(x[sig & ~out], y[sig & ~out], s=10, color=col, edgecolor="white", linewidth=0.3, zorder=3)
        for xx, yy in zip(x[sig & out], y[sig & out]):
            ax.scatter([xx], [yy], s=15, color=col, marker=">" if xx > 0 else "<", edgecolor="white", linewidth=0.3, zorder=3)
    ax.axvline(0, color=US["ink"], lw=1.0, zorder=1)
    ax.set_ylim(len(MOD) - 0.45, -0.55); ax.set_xlim(-CLIP * 1.12, CLIP * 1.12)
    ax.set_yticks(range(len(MOD))); ax.tick_params(axis="y", length=0, pad=4)
    ax.set_yticklabels(SHORT if k == 0 else [])
    ax.set_xticks([-3, -1.5, 0, 1.5, 3]); ax.set_xticklabels(["-3", "-1.5", "0", "1.5", "3"])
    n = len(d); s = d[d.excludes_zero]; w = int((s.favours == "CellLapse").sum()); l = len(s) - w
    ax.set_title(title, fontsize=9.5, pad=29, linespacing=1.25)
    ax.text(0.5, 1.02, "%d of %d intervals exclude zero\n%d favor CellLapse, %d favor the comparator" % (len(s), n, w, l),
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
fig.text(0.6425, 0.205, "Comparator error minus CellLapse error", fontsize=9.5, ha="center", va="top")
fig.text(0.275, 0.02, "Positive values indicate lower CellLapse error.\n"
                      "Filled symbols, the 95% interval excludes zero; arrowheads, a value past the axis.",
         fontsize=9, va="bottom", ha="left")
panel(fig, "a", 0.008, 0.99); panel(fig, "b", 0.618, 0.99)
out = "../REVISION_20261209/FIGURES/SuppFig9_developmental_programs"
fig.canvas.draw(); print(check_text(fig))
T.to_csv(out + "_source.csv", index=False)
for e in ("png", "pdf", "svg"): fig.savefig(out + "." + e, dpi=300)
print("saved", out)
