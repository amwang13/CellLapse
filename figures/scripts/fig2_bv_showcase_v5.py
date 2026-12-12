# fig2_bv_showcase_v5.py -- registry 119: panel E (composition distance) adds PRESCIENT from vasc_comp_alldays_pub119.json; otherwise identical.
# fig2_bv_showcase.py -- new main Fig. 2 (registry 112): blood-vessel organoid, every day 3-14 withheld in turn (leave-one-day-out, seed 42, head of 2026-11-25).
# Data: /u/scratch/a/amwang/fig_umap/umap_dense_vasc.npz (600 cells per group; PCA on measured cells of all days; UMAP refitted on days 3-14 rows only; display only)
# D, E: RESULTS/usable_cells/vasc_comp_alldays.json (fig2_comp_extract.py; all four generators; nearest-day / linear-mixture baselines moved to ED)
#       /u/scratch/a/amwang/fig_umap/umap_dense_vasc_knnlabel.npy (generated cells: 15-NN on 10 PCs, trained on measured cells of the OTHER days only;
#       measured cells keep the annotation). Composition baselines: nearest sequenced day; linear mixture of the two flanking measured days.
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from userstyle import user_style, US, CT, panel, check_text
from naturestyle import umap_axes
user_style()
HF = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"; src = []
UZ = np.load("/u/scratch/a/amwang/fig_umap/umap_dense_vasc.npz", allow_pickle=True); U = UZ["umap"]; s_ = UZ["source"].astype(str); d_ = UZ["day"].astype(int)
lab = np.load("/u/scratch/a/amwang/fig_umap/umap_dense_vasc_knnlabel.npy", allow_pickle=True).astype(str); mk = list(UZ["markers"].astype(str)); E = UZ["marker_expr"]
DAYS = [0, 3, 4, 5, 6, 7, 14, 21]; GD = [3, 4, 5, 6, 7, 14]
# 11/29 04:50 (user): show only the withheld days 3-14; days 0 and 21 (training end points, never generated) dropped; UMAP refitted on the stored PCs of those rows
keep = np.isin(d_, GD); UF = "/u/scratch/a/amwang/fig_umap/umap_dense_vasc_d3to14.npy"
import os
if os.path.exists(UF): U = np.load(UF)
else:
    import umap; U = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(UZ["pc"][keep]); np.save(UF, U)
s_, d_, lab, E = s_[keep], d_[keep], lab[keep], E[keep]
meas = s_ == "measured"; gen = ~meas
ORDER = ["PSC", "Mesoderm", "Endo", "Mural", "NC", "Epi-1", "Epi-2"]; cm = mpl.colormaps["viridis"]; dcol = {d: cm(i / (len(DAYS) - 1)) for i, d in enumerate(DAYS)}
c0 = (U.min(0) + U.max(0)) / 2; hh = (U.max(0) - U.min(0)).max() / 2 * 1.03; XL = (c0[0] - hh, c0[0] + hh); YL = (c0[1] - hh, c0[1] + hh)
W, H = 7.2, 8.4; fig = plt.figure(figsize=(W, H)); rs = np.random.RandomState(0)
def ax_in(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
def sq(x, y, s):
    a = ax_in(x, y, s, s); a.set_xlim(XL); a.set_ylim(YL); return a
def sc(a, m, c, s=2.4):
    i = np.where(m)[0]; i = i[rs.permutation(len(i))]; a.scatter(U[i, 0], U[i, 1], c=[c[j] for j in i] if not isinstance(c, str) else c, s=s, lw=0, rasterized=True)
# ---------------------------------------------------------------- A-C embeddings
S = 2.12; y1 = H - 0.55 - S; xs = [0.28 + i * (S + 0.22) for i in range(3)]
ttl = ["Measured cells, days 3\u201314", "Generated cells, cell type", "Generated cells, day"]
a = sq(xs[0], y1, S); sc(a, meas, [CT[t] for t in lab])
b = sq(xs[1], y1, S); b.scatter(U[meas, 0], U[meas, 1], c="#E4E6E9", s=2.0, lw=0, rasterized=True); sc(b, gen, [CT[t] for t in lab])
c = sq(xs[2], y1, S); c.scatter(U[meas, 0], U[meas, 1], c="#E4E6E9", s=2.0, lw=0, rasterized=True); sc(c, gen, [dcol[d] for d in d_])
for k, (ax, t, L) in enumerate(zip((a, b, c), ttl, "ABC")):
    umap_axes(ax, labels=(k == 0), frac=0.16); fig.text((xs[k] + 0.02) / W, (y1 + S + 0.06) / H, t, fontsize=10, va="bottom", color=US["ink"] if k == 0 else US["model"])
    panel(fig, L, (xs[k] - 0.22) / W, (y1 + S + 0.42) / H)
fig.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", color=CT[t], ms=5.5, label=t) for t in ORDER], loc="upper left", bbox_to_anchor=((xs[0] + 0.55) / W, (y1 - 0.08) / H),
           ncol=4, handletextpad=0.05, columnspacing=0.8, fontsize=9, frameon=False, borderaxespad=0)
fig.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", color=dcol[d], ms=5.5, label=str(d)) for d in GD], loc="upper left", bbox_to_anchor=((xs[2] + 0.62) / W, (y1 - 0.08) / H),
           ncol=3, handletextpad=0.0, columnspacing=0.6, fontsize=9, frameon=False, borderaxespad=0, title=None)
fig.text((xs[2] + 0.30) / W, (y1 - 0.25) / H, "Day", fontsize=9, va="center")
# ---------------------------------------------------------------- D composition, E distance to measured composition
import json; CJ = json.load(open(HF + "RESULTS/usable_cells/vasc_comp_alldays_pub119.json"))   # fig2_comp_extract.py: 500 genes, 15-NN trained on the other days only
C = pd.DataFrame({(w, D): {t: CJ[str(D)]["measured_share" if w == "measured" else "StackOT"]["share" if w != "measured" else t] if False else
                  (CJ[str(D)]["measured_share"].get(t, 0.0) if w == "measured" else CJ[str(D)]["StackOT"]["share"].get(t, 0.0)) for t in ORDER}
                  for D in GD for w in ("measured", "generated")}).T
y2 = y1 - 2.75; hD = 1.55; a = ax_in(0.62, y2, 3.8, hD); x = 0; ticks = []; tl = []
for D in GD:
    for j, who in enumerate(("measured", "generated")):
        bot = 0
        for t in ORDER:
            v = float(C.loc[(who, D), t]); a.bar(x, v, bottom=bot, width=0.78, color=CT[t], edgecolor="white", lw=0.3); bot += v
            src.append(dict(panel="D", population=who, day=D, cell_type=t, share=v))
        ticks.append(x); tl.append("M" if j == 0 else "G"); x += 0.9
    a.text(x - 1.35, -0.09, f"Day {D}", ha="center", va="top", fontsize=9, color=US["model"], fontweight="bold"); x += 0.55
a.set_xticks(ticks); a.set_xticklabels(tl, fontsize=8.5); a.tick_params(axis="x", length=0, pad=2); a.set_xlim(-0.6, x - 0.6); a.set_ylim(0, 1)
a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0.5", "1"]); a.set_ylabel("Share of cells")
panel(fig, "D", 0.03, (y2 + hD + 0.42) / H)
GEN = ["StackOT", "Squidiff", "OT-CFM", "scNODE", "PRESCIENT"]; GC = {"StackOT": US["model"], "Squidiff": US["squidiff"], "OT-CFM": US["otcfm"], "scNODE": US["scnode"], "PRESCIENT": "#A0603A"}
R = pd.DataFrame([dict(day=D, **{m: CJ[str(D)][m]["tv"] for m in GEN}) for D in GD]); src += [dict(panel="E", **r) for r in R.to_dict("records")]
a = ax_in(5.35, y2, 1.75, hD); xx = np.arange(len(GD))
for m in GEN[::-1]:
    a.plot(xx, R[m], color=GC[m], marker="o", ms=4.2 if m != "StackOT" else 5, lw=1.1 if m != "StackOT" else 1.6, mec="white", mew=0.5, label=m, zorder=3 if m == "StackOT" else 2)
a.set_xticks(xx); a.set_xticklabels([str(d) for d in GD]); a.set_xlabel("Withheld day"); a.set_ylim(0, 0.8); a.set_yticks([0, 0.4, 0.8]); a.set_yticklabels(["0", "0.4", "0.8"])
a.set_ylabel("Distance to measured\ncell-type shares"); h_, l_ = a.get_legend_handles_labels()
a.legend(h_[::-1], l_[::-1], loc="upper left", fontsize=8.5, frameon=False, handlelength=1.0, borderaxespad=0, bbox_to_anchor=(-0.02, 1.40), ncol=2, columnspacing=0.5, handletextpad=0.3)
panel(fig, "E", (5.35 - 0.75) / W, (y2 + hD + 0.42) / H)
# ---------------------------------------------------------------- F marker genes
MK = ["POU5F1", "MKI67", "KDR", "CDH5", "PECAM1", "PDGFRB", "TAGLN", "COL1A1"]; s = 0.76; mg = 0.055; mx0 = 0.62; ytop = y2 - 0.75; rows_ = [ytop - s, ytop - 2 * s - 0.05]
panel(fig, "F", 0.03, (ytop + 0.42) / H)
for k, g in enumerate(MK):
    v = E[:, mk.index(g)]; vmax = float(np.percentile(v[meas], 99)) or 1.0; x = mx0 + k * (s + mg)
    fig.text((x + s / 2) / W, (ytop + 0.05) / H, g, fontsize=9.5, fontstyle="italic", ha="center", va="bottom")
    for r, m in enumerate([meas, gen]):
        ax = sq(x, rows_[r], s); umap_axes(ax, labels=False, frac=0.22); o = np.argsort(v[m]); ax.scatter(U[m, 0][o], U[m, 1][o], c=v[m][o], s=1.2, lw=0, cmap="magma_r", vmin=0, vmax=vmax, rasterized=True)
for r, t in enumerate(["Measured", "StackOT"]): fig.text((mx0 - 0.08) / W, (rows_[r] + s / 2) / H, t, fontsize=9.5, rotation=90, ha="right", va="center")
cb = ax_in(W - 1.75, rows_[1] - 0.28, 1.1, 0.08); cbar = fig.colorbar(mpl.cm.ScalarMappable(cmap="magma_r"), cax=cb, orientation="horizontal"); cbar.set_ticks([0, 1]); cbar.set_ticklabels(["0", "99th pct."])
cbar.ax.tick_params(labelsize=8.5, length=2); cbar.outline.set_linewidth(0.6); fig.text((W - 1.85) / W, (rows_[1] - 0.24) / H, "Expression", fontsize=9, ha="right", va="center")
pd.DataFrame(src).to_csv(HF + "FIGURES/fig2_bv_showcase_v5_source.csv", index=False); fig.canvas.draw(); print(check_text(fig)); print(R.round(3)); print(R[GEN].mean().round(3))
fig.savefig(HF + "FIGURES/fig2_bv_showcase_v5.png", dpi=300); fig.savefig(HF + "FIGURES/fig2_bv_showcase_v5.pdf")
