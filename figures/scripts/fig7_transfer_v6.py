# fig7_transfer_v6.py -- 12/05: panel-F legend anchored 0.35 in further left so the longer label "Additive" keeps "Squidiff" inside the canvas; otherwise identical to fig7_transfer_v5.py
# fig7_transfer_v5.py -- 12/04 rename: panel E tick labels at 35 deg (was 50) so the longer name CellLapse stays inside the canvas; otherwise identical to fig7_transfer.py
# fig7_transfer.py -- Fig 7 v4 (registry 112.13). User on v3: too little content, D unlabelled, analyses not visibly separate, no sentences on the figure (short headings only).
# A task; B generated cells: joint UMAP per treatment (one embedding of measured before, measured treated, StackOT, Squidiff; mural cells + fibroblasts; no projection);
# C per-gene change, predicted vs measured, mural cells, both treatments; D genes with the largest change in HALF A shown on half B (radiation, mural cells); E four transfers.
# Data: RESULTS/fig7/*.npz (SCRIPTS/fig7_extract.py, authors' Squidiff space), RESULTS/rad_fig7_rows.csv / _diffs.csv (rad_fig7_score.py).
# Marks: * = cell-bootstrap 95% interval above 0 AND every StackOT seed above the comparator; † reverse; else n.s.
import os, numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from userstyle import user_style, US, panel, bar_dots, check_text, dot_handle, tint
from naturestyle import umap_axes
user_style(); H = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"; F7 = H + "RESULTS/fig7/"; src = []
R = pd.read_csv(H + "RESULTS/rad_fig7_rows.csv"); D = pd.read_csv(H + "RESULTS/rad_fig7_diffs.csv")
SO = "StackOT_latent_shift"; COL = {"stackot": US["model"], "baseline": US["persist"], "squidiff": US["squidiff"], "measured": US["ink"], "before": "#BFC4CA"}
NM = {"stackot": "StackOT", "baseline": "TxPert general baseline", "squidiff": "Squidiff"}; CTC = {"Mural": "#E07B28", "Fibroblast": "#4C9F63"}
TL = {"T1": "Radiation", "T2": "G-CSF"}
W, Hh = 7.2, 9.9; fig = plt.figure(figsize=(W, Hh))
def AX(x0, y0, x1, y1): return fig.add_axes([x0 / W, y0 / Hh, (x1 - x0) / W, (y1 - y0) / Hh])
def head(L, x, y, txt): panel(fig, L, x / W, y / Hh); fig.text((x + 0.32) / W, (y - 0.035) / Hh, txt, fontsize=11, fontweight="bold", va="top", ha="left", color=US["ink"])
h = [dot_handle(COL[k], NM[k]) for k in ("stackot", "baseline", "squidiff")] + [dot_handle(COL["measured"], "Measured, treated"), dot_handle(COL["before"], "Measured, before")]
fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.04, 0.972), ncol=5, handlelength=1.0, handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
# ---- A task
head("A", 0.06, 9.55, "Transfer task")
ax = AX(0.4, 8.55, 7.1, 9.2); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2.2)
def box(x, y, w, h, txt, fc, ec, ls="-", fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=fc, ec=ec, lw=1.2, ls=ls)); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=ec)
ax.text(0.0, 1.65, "Endothelial", ha="left", va="center", fontsize=10); ax.text(0.0, 0.45, "Mural, fibroblast", ha="left", va="center", fontsize=10)
box(2.6, 1.35, 1.6, 0.6, "Before", "white", US["ink"]); box(5.6, 1.35, 1.6, 0.6, "Treated", "white", US["ink"])
box(2.6, 0.15, 1.6, 0.6, "Before", "white", US["ink"]); box(5.6, 0.15, 1.6, 0.6, "Treated", tint(US["model"], 0.85), US["model"], "--")
ax.annotate("", (5.5, 1.65), (4.3, 1.65), arrowprops=dict(arrowstyle="-|>", color=US["ink"], lw=1.4)); ax.text(4.9, 1.78, "measured", ha="center", va="bottom", fontsize=9.5)
ax.annotate("", (5.5, 0.45), (4.3, 0.45), arrowprops=dict(arrowstyle="-|>", color=US["model"], lw=1.4, ls="--")); ax.text(4.9, 0.58, "generated", ha="center", va="bottom", fontsize=9.5, color=US["model"])
box(8.0, 1.35, 1.9, 0.6, "Radiation", "#F4F5F6", US["ink"]); box(8.0, 0.15, 1.9, 0.6, "G-CSF", "#F4F5F6", US["ink"])
# ---- B generated cells (UMAP per treatment)
def emb(task):
    cache = F7 + f"umap_{task}.npz"
    if not os.path.exists(cache):
        import umap; from sklearn.decomposition import PCA
        P = {k: [] for k in ("before", "measured", "stackot", "squidiff")}; typ = {k: [] for k in P}
        for c in ("Mural", "Fibroblast"):
            z = np.load(F7 + f"{task}_{c}.npz", allow_pickle=True)
            for k in P: P[k].append(z[f"cells_{k}"]); typ[k] += [c] * len(z[f"cells_{k}"])
        X = np.vstack([np.vstack(P[k]) for k in P]); lab = np.concatenate([[k] * sum(len(a) for a in P[k]) for k in P]); ty = np.concatenate([typ[k] for k in P])
        meas = np.isin(lab, ["before", "measured"]); mu, sd = X[meas].mean(0), X[meas].std(0) + 1e-6; Z = np.clip((X - mu) / sd, -10, 10)
        pc = PCA(30, random_state=0).fit_transform(Z); E = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(pc); np.savez(cache, E=E, lab=lab, ty=ty)
    u = np.load(cache, allow_pickle=True); return u["E"], u["lab"], u["ty"]
head("B", 0.06, 8.45, "Generated cells")
tw, gx = 1.52, 0.1; TX = [0.55 + i * (tw + gx) for i in range(4)]; BY = {"T1": (6.95, 8.0), "T2": (5.6, 6.65)}
for task in ("T1", "T2"):
    E, lab, ty = emb(task); x0, x1, y0, y1 = E[:, 0].min(), E[:, 0].max(), E[:, 1].min(), E[:, 1].max(); dx, dy = x1 - x0, y1 - y0
    for i, (title, show) in enumerate((("Measured", ["before", "measured"]), ("StackOT", ["stackot"]), ("Squidiff", ["squidiff"]), ("Cell type", None))):
        ax = AX(TX[i], BY[task][0], TX[i] + tw, BY[task][1]); ax.set_xlim(x0 - 0.12 * dx, x1 + 0.03 * dx); ax.set_ylim(y0 - 0.12 * dy, y1 + 0.04 * dy)
        if show is None:
            for c in ("Mural", "Fibroblast"): m = ty == c; ax.scatter(E[m, 0], E[m, 1], s=0.8, color=CTC[c], lw=0, rasterized=True)
        else:
            bg = (lab == "measured") if show != ["before", "measured"] else np.zeros(len(lab), bool); ax.scatter(E[bg, 0], E[bg, 1], s=0.8, color="#DADDE1", lw=0, rasterized=True)
            for k in show: m = lab == k; ax.scatter(E[m, 0], E[m, 1], s=0.8, color=COL[k], lw=0, rasterized=True, alpha=0.85)
        umap_axes(ax, frac=0.16, fy=0.24, fs=8.5, ox=0.08, oy=0.02)
        if task == "T1" and i < 3: ax.set_title(title, fontsize=10.5, pad=2)
    fig.text(0.22 / W, (BY[task][0] + BY[task][1]) / 2 / Hh, TL[task], rotation=90, ha="center", va="center", fontsize=10.5)
fig.legend(handles=[dot_handle(CTC["Mural"], "Mural"), dot_handle(CTC["Fibroblast"], "Fibroblast")], loc="upper left", bbox_to_anchor=((TX[3] - 0.05) / W, 8.42 / Hh), ncol=2, handletextpad=0.1, columnspacing=0.6, fontsize=9)
# ---- C per-gene change, mural cells
head("C", 0.06, 5.33, "Per-gene change, mural cells")
cw, cg = 1.7, 0.55; CX = [0.85 + i * (cw + cg) for i in range(3)]; CY = {"T1": (4.05, 4.95), "T2": (2.9, 3.8)}
for task in ("T1", "T2"):
    z = np.load(F7 + f"{task}_Mural.npz", allow_pickle=True); dt = z["halfB"] - z["before"]; lim = np.abs(dt).max() * 1.08  # 12/06: whole range, so MT2A (largest change, Fig. 4e) is inside
    for i, k in enumerate(("baseline", "squidiff", "stackot")):
        ax = AX(CX[i], CY[task][0], CX[i] + cw, CY[task][1]); dp = z[k] - z["before"]; r = np.corrcoef(dp, dt)[0, 1]
        ax.axhline(0, color=US["grid"], lw=0.8, zorder=0); ax.axvline(0, color=US["grid"], lw=0.8, zorder=0); ax.plot([-lim, lim], [-lim, lim], "--", color=US["ink"], lw=0.9, zorder=1)
        ax.scatter(dt, dp, s=5, color=COL[k], edgecolor="none", alpha=0.6, rasterized=True, zorder=2); ax.set_xlim(-lim, lim)
        lo, hi = min(-lim, dp.min()), max(lim, dp.max()); ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=9.5)
        if task == "T1": ax.set_title(NM[k].replace("TxPert general baseline", "TxPert baseline"), fontsize=10.5, pad=3)
        if task == "T2": ax.set_xlabel("Measured change")
        if i == 0: ax.set_ylabel(f"{TL[task]}\npredicted change")
        src.append(dict(panel="C", case=f"{TL[task]} Mural", method=NM[k], pearson_delta=r, n_genes=len(dt)))
# ---- D example genes (chosen on half A), radiation mural cells
head("D", 0.06, 2.2, "Top changed genes")
z = np.load(F7 + "T1_Mural.npz", allow_pickle=True); G = list(z["genes"]); ex = z["example_idx"][:3]; dw, dg = 1.02, 0.1; DX = [0.75 + i * (dw + dg) for i in range(3)]
for i, j in enumerate(ex):
    ax = AX(DX[i], 0.62, DX[i] + dw, 1.62); data = [z["ex_before"][:, i], z["ex_measured"][:, i], z["ex_stackot"][:, i], z["ex_squidiff"][:, i]]; cols = [COL["before"], COL["measured"], COL["stackot"], COL["squidiff"]]
    over = float((data[3] > 12).mean()); data = [np.minimum(v, 12.5) for v in data]
    vp = ax.violinplot(data, positions=range(4), widths=0.8, showextrema=False)
    for b, c in zip(vp["bodies"], cols): b.set_facecolor(tint(c, 0.35)); b.set_edgecolor(c); b.set_alpha(1); b.set_linewidth(0.8)
    for p, v in enumerate(data): ax.plot([p - 0.22, p + 0.22], [v.mean()] * 2, color=US["ink"], lw=1.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Before", "Treated", "StackOT", "Squidiff"], rotation=35, ha="right", rotation_mode="anchor", fontsize=9); ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylim(0, 14.2); ax.set_yticks([0, 4, 8, 12]); ax.set_yticklabels(["0", "4", "8", "12"] if i == 0 else []); ax.set_ylabel("Radiation, mural\nlog1p CPM" if i == 0 else "")
    ax.text(3, 14.1, f"{100 * over:.0f}% >12", ha="center", va="top", fontsize=8.5, color=COL["squidiff"]); ax.set_title(G[j], fontstyle="italic", fontsize=10.5, pad=3)
    src.append(dict(panel="D", case="Radiation Mural", gene=G[j], before=float(data[0].mean()), measured=float(data[1].mean()), stackot=float(data[2].mean()), squidiff=float(data[3].mean()), squidiff_above_12=over))
# ---- E four transfers
head("E", 4.2, 2.2, "All four transfers")
def vals(m, t, c, met="pearson_delta", space="authors_panel"):
    g = R[(R.space == space) & (R.method == m) & (R.task == t) & (R.target == c)]; g = g[g.seed.astype(str) != "mean"]; return g[met].astype(float).values
def mk(b, t, c):
    r = D[(D.space == "authors_panel") & (D.a == SO) & (D.b == b) & (D.metric == "pearson_delta") & (D.task == t) & (D.target == c)].iloc[0]; sa, bm = vals(SO, t, c), np.nanmean(vals(b, t, c))
    return ("*" if r.ci_lo > 0 and (sa > bm).all() else ("†" if r.ci_hi < 0 and (sa < bm).all() else "n.s.")), r
ax = AX(5.0, 0.62, 7.1, 1.5); x = 0; xt = []; MM = [(SO, "stackot"), ("TxPert_general_baseline", "baseline"), ("Squidiff_notebook", "squidiff")]
for t, c in (("T1", "Mural"), ("T1", "Fibroblast"), ("T2", "Mural"), ("T2", "Fibroblast")):
    tops = []
    for k, (m, kk) in enumerate(MM):
        v = vals(m, t, c); bar_dots(ax, x + k * 0.85, v, COL[kk], width=0.72, jitter=0.12, seed=k + 1, dot=2.4, err=len(v) > 2); tops.append(np.nanmax(v))
        src.append(dict(panel="E", case=f"{t} {c}", method=NM[kk], pearson_delta=float(np.nanmean(v)), per_seed=";".join(f"{q:.3f}" for q in v)))
    yb = max(tops) + 0.06
    for k, (m, kk) in enumerate(MM[1:]):
        s_, r = mk(m, t, c); ax.plot([x, x, x + (k + 1) * 0.85, x + (k + 1) * 0.85], [yb, yb + 0.025, yb + 0.025, yb], "-", color=US["ink"], lw=0.8, clip_on=False)
        ax.text(x + (k + 1) * 0.425, yb + 0.035, s_, ha="center", va="bottom", fontsize=8.5 if s_ == "n.s." else 10); yb += 0.26
        src.append(dict(panel="E", case=f"{t} {c}", method=f"StackOT minus {NM[kk]}", pearson_delta=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, call=s_))
    xt.append(x + 0.85); x += 3.0
ax.set_xticks(xt); ax.set_xticklabels(["Rad.\nmural", "Rad.\nfibro.", "G-CSF\nmural", "G-CSF\nfibro."], fontsize=9); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.6, x - 0.75)
ax.set_ylim(0, 1.6); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("Predicted vs measured\nchange, Pearson r")
fig.legend(handles=[dot_handle(COL["stackot"], "StackOT"), dot_handle(COL["baseline"], "TxPert"), dot_handle(COL["squidiff"], "Squidiff")], loc="lower left", bbox_to_anchor=(4.55 / W, 1.86 / Hh), ncol=3, handletextpad=0.05, columnspacing=0.4, fontsize=9, borderaxespad=0)
fig.text(5.0 / W, 1.82 / Hh, "* StackOT better", ha="left", va="top", fontsize=9)
fig.canvas.draw(); print(check_text(fig)); out = H + "FIGURES/FINAL_v3/Fig7_transfer_v6"; pd.DataFrame(src).to_csv(out + "_source.csv", index=False); fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
