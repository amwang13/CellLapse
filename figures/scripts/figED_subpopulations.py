# figED_subpopulations.py -- registry 101: sub-populations that the annotation did not separate, in generated cells of 14 held-out days.
# Plots RESULTS/sub_targets.csv only (resolution 0.5; 136 targets; seed means); nothing is recomputed.
# A: share of a held-out day's targets that are present (generated share >= 0.25x the measured share of half B); bars = mean over the 14 days, points = days.
#    Each comparator is scored in its own gene space with StackOT rescored in that space. B: generated against measured share, per target, Squidiff gene space.
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
exec(open("userstyle.py").read()); user_style()
t = pd.read_csv("../RESULTS/sub_targets.csv"); t = t[t.resolution == 0.5].copy(); t["present"] = t.ratio >= 0.25
REFS = [("REF_mixture_flanking", US["dgrey"]), ("REF_start_day_cells", US["persist"])]   # 12/08: put back, removed by registry 119
GR = [("all", "Full output gene set", [("StackOT", US["model"]), ("OT-CFM", US["otcfm"])] + REFS),
      ("scnode2000", "scNODE genes", [("StackOT", US["model"]), ("scNODE", US["scnode"])] + REFS),
      ("sq500", "Squidiff genes", [("StackOT", US["model"]), ("scGen", US["scgen"]), ("Squidiff", US["squidiff"])] + REFS)]
NAME = {"REF_mixture_flanking": "Neighboring days", "REF_start_day_cells": "Start day"}
fig = plt.figure(figsize=(7.2, 3.9)); src = []
ax = fig.add_axes([0.085, 0.17, 0.52, 0.56]); x = 0; xt = []; seen = {}
for gi, (sp, lab, ms) in enumerate(GR):
    x0 = x
    for j, (m, c) in enumerate(ms):
        v = t[(t.space == sp) & (t.method == m)].groupby(["ds", "hold"]).present.mean()
        bar_dots(ax, x, v.values, c, seed=gi * 5 + j, dot=3.0, jitter=0.2); seen[m] = c
        src += [dict(panel="A", gene_space=sp, method=m, course=k[0], held_out_day=k[1], share_present=float(val)) for k, val in v.items()]
        src.append(dict(panel="A", gene_space=sp, method=m, course="both", held_out_day=-1, share_present=float(v.mean()), n_present=int(t[(t.space == sp) & (t.method == m)].present.sum()), n_targets=int(((t.space == sp) & (t.method == m)).sum())))
        x += 1
    xt.append((x0 + x - 1) / 2); x += 0.8
ax.set_xticks(xt); ax.set_xticklabels([g[1] for g in GR]); ax.tick_params(axis="x", length=0, pad=4); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_xlim(-0.7, x - 0.8 - 0.3)
ax.set_ylabel("Share of unannotated\nsub-populations present")
h = [dot_handle(c, NAME.get(m, m)) for m, c in seen.items()]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.075, 0.995), ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.6)
# B
ax = fig.add_axes([0.76, 0.17, 0.225, 0.56]); FL = 2e-4
w = t[t.space == "sq500"].pivot_table(index=["ds", "hold", "subpop"], columns="method", values="share"); mb = t[(t.space == "sq500") & (t.method == "StackOT")].set_index(["ds", "hold", "subpop"]).share_half_B.reindex(w.index)
for m, c, z in (("REF_mixture_flanking", US["dgrey"], 2), ("Squidiff", US["squidiff"], 3), ("StackOT", US["model"], 4)):
    ax.scatter(mb.values * 100, np.maximum(w[m].values, FL) * 100, s=11, color=c, edgecolor="white", linewidth=0.3, zorder=z, alpha=0.9)
    src += [dict(panel="B", method=m, course=k[0], held_out_day=k[1], subpopulation=k[2], measured_share=float(a), generated_share=float(b)) for k, a, b in zip(w.index, mb.values, w[m].values)]
lim = [0.02, 40]; ax.plot(lim, lim, "-", color=US["ink"], lw=1.0, zorder=1); ax.plot(lim, [l * 0.25 for l in lim], "--", color=US["ink"], lw=1.0, zorder=1)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(FL * 100 * 0.6, 100); ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"]); print("B range measured %", float(mb.min() * 100), float(mb.max() * 100), "generated max %", float(w[["StackOT", "Squidiff", "REF_mixture_flanking"]].max().max() * 100)); ax.set_yticks([FL * 100, 0.1, 1, 10]); ax.set_yticklabels(["0", "0.1", "1", "10"]); ax.minorticks_off()
ax.set_xlabel("Measured share (%)"); ax.set_ylabel("Generated share (%)")
fig.legend(handles=[dot_handle(US["model"], "StackOT"), dot_handle(US["squidiff"], "Squidiff"), dot_handle(US["dgrey"], "Neighboring days")],
           loc="upper left", bbox_to_anchor=(0.645, 0.995), ncol=2, frameon=False, handletextpad=0.3, columnspacing=0.8)
panel(fig, "A", 0.008, 0.99); panel(fig, "B", 0.615, 0.99)
out = "../FIGURES/figED_subpopulations"; fig.canvas.draw(); print(check_text(fig)); pd.DataFrame(src).to_csv(out + "_source.csv", index=False); fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
