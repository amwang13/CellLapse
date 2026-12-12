# figED_radiation.py -- registry 105 (design A, the split of the Squidiff study): response to irradiation (T1) or G-CSF (T2) measured in endothelial
# cells only, predicted for mural cells and fibroblasts. RESULTS/rad_redo_A_rows.csv (read-out genes; scGen in its 2,000 genes) and
# rad_redo_A_squidiff_authors_prep_rows.csv (official Squidiff, authors' preprocessing and 596 genes). Bars = mean of seeds; points = seeds
# (deterministic look-ups: one value). StackOT = endothelial shift added in the latent space, decoded to counts.
from userstyle import user_style, US, panel, bar_dots, check_text, dot_handle
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
user_style(); R = "../RESULTS/"; OUT = "../FIGURES/figED_radiation"
A = pd.read_csv(R + "rad_redo_A_rows.csv"); A["seed"] = A.seed.astype(str); S = pd.read_csv(R + "rad_redo_A_squidiff_authors_prep_rows.csv"); S["seed"] = S.seed.astype(str)
CASES = [("T2", "Mural", "G-CSF,\nmural"), ("T2", "Fibroblast", "G-CSF,\nfibroblast"), ("T1", "Mural", "Radiation,\nmural"), ("T1", "Fibroblast", "Radiation,\nfibroblast")]
def v(df, space, m, task, tg, col):
    x = df[(df.space == space) & (df.method == m) & (df.task == task) & (df.target == tg) & (~df.seed.isin(["mean"]))][col].dropna().values; return x
M1 = [(A, "readout", "StackOT_latent_shift", "StackOT", US["model"]), (A, "readout", "lookup_shift", "Endothelial change added", US["persist"]), (A, "readout", "lookup_fold_change", "Endothelial fold change", US["pca"])]
M2 = [(A, "readout", "StackOT_latent_shift", "StackOT", US["model"]), (A, "scgen_hvg2000", "scGen_tutorial_default", "scGen", US["scgen"]), (S, "authors_596_log1pCPM", "Squidiff_authors_prep_no_noise", "Squidiff", US["squidiff"])]
M3 = [(A, "readout", "StackOT_latent_shift", "StackOT", US["model"]), (A, "scgen_hvg2000", "scGen_tutorial_default", "scGen", US["scgen"]), (S, "authors_596_log1pCPM", "Squidiff_authors_prep_no_noise", "Squidiff", US["squidiff"])]
W, H = 7.2, 6.6; fig = plt.figure(figsize=(W, H)); src = []
def draw(ax, MS, col, L):
    for i, (task, tg, lab) in enumerate(CASES):
        for j, (df, sp, m, name, c) in enumerate(MS):
            x = v(df, sp, m, task, tg, col)
            if len(x): bar_dots(ax, i * (len(MS) + 0.9) + j, x, c, width=0.8, jitter=0.15, seed=j, dot=3.0, err=False); src.extend(dict(panel=L, readout=col, case=lab.replace("\n", " "), method=name, value=float(q)) for q in x)
    ax.set_xticks([i * (len(MS) + 0.9) + (len(MS) - 1) / 2 for i in range(4)]); ax.set_xticklabels([c[2] for c in CASES]); ax.tick_params(axis="x", length=0, pad=4); ax.set_xlim(-0.8, 4 * (len(MS) + 0.9) - 1.1)
# v5 (registry 119): look-up panels/bars removed (old A was StackOT vs two endothelial look-ups only; StackOT values repeat in new A)
ax = fig.add_axes([0.115, 0.60, 0.365, 0.25]); draw(ax, M2, "r2_delta", "A"); ax.axhline(0, color=US["ink"], lw=1.0, zorder=2); ax.set_ylim(-11, 2); ax.set_yticks([-10, -5, 0]); ax.set_yticklabels(["-10", "-5", "0"]); ax.set_ylabel("Agreement with the\nmeasured change, R²")
ax = fig.add_axes([0.62, 0.60, 0.365, 0.25]); draw(ax, M3, "zero_fraction_error", "B"); ax.set_ylim(0, 0.42); ax.set_yticks([0, 0.2, 0.4]); ax.set_yticklabels(["0", "0.2", "0.4"]); ax.set_ylabel("Zero-fraction error")
ax = fig.add_axes([0.115, 0.13, 0.365, 0.25]); draw(ax, M3, "variance_ratio", "C"); ax.axhline(1, ls="--", color=US["ink"], lw=1.0, zorder=4); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_ylabel("Cell-to-cell variance,\ngenerated / measured")
for s_, x_, y_ in (("A", 0.012, 0.935), ("B", 0.515, 0.935), ("C", 0.012, 0.465)): panel(fig, s_, x_, y_)
names = [("StackOT", US["model"]), ("scGen", US["scgen"]), ("Squidiff", US["squidiff"])]
fig.legend(handles=[dot_handle(c, n) for n, c in names], loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=3, handlelength=1.0, handletextpad=0.3, columnspacing=0.9, borderaxespad=0)
fig.canvas.draw(); print(check_text(fig)); pd.DataFrame(src).to_csv(OUT + "_source.csv", index=False); fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf")
print(pd.DataFrame(src).groupby(["panel", "method", "case"]).value.mean().round(3).unstack().to_string())
