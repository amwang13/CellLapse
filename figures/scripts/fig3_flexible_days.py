# fig3_flexible_days.py -- "sequence any days, generate the others", blood-vessel organoid. Layout after the user's figures (userstyle.py).
# SOURCE = "old": earlier head (paper_release/results; uses a cell-type term in the adapter loss).  SOURCE = "new": current head, prereg 98 (flex_collect.csv).
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
exec(open("userstyle.py").read()); user_style()
B = "../../OrganoDynaSim_v2/"; SOURCE = os.environ.get("FLEX_SOURCE", "old"); DAYS = [0, 3, 4, 5, 6, 7, 14, 21]
if SOURCE == "old":
    ms = pd.read_csv(B + "paper_release/results/multiseed_robust/results.csv").rename(columns={"held_out_day": "day", "orth_cos": "rec"}); k1 = pd.read_csv(B + "paper_release/results/P2c_K1_orthcos/results.csv")
    cfgs = {"0|21": ms[ms.config == "P2b_K0"], "0|6|21": ms[ms.config == "P2c_K1_D6"], "0|6|14|21": ms[ms.config == "P2d_K2_D6_D14"]}
    one = {int(d): [v] for d, v in zip(k1.cand_day, k1.orth_cos_mean)}
else:
    fc = pd.read_csv("../RESULTS/flex_collect.csv"); fc = fc[fc.readout == os.environ.get("FLEX_READOUT", "latent")]; cfgs = {k: g for k, g in fc.groupby("given")}
    one = {d: cfgs[f"0|{d}|21"].groupby("seed").rec.mean().values for d in [3, 4, 5, 6, 7, 14] if f"0|{d}|21" in cfgs}
ROWS = [("0|21", "First and last day"), ("0|6|21", "+ day 6"), ("0|6|14|21", "+ days 6 and 14")]; src = []
if SOURCE != "old": ROWS += [(k, l) for k, l in (("0|4|7|21", "+ days 4 and 7"), ("0|3|14|21", "+ days 3 and 14"), ("0|3|7|14|21", "+ days 3, 7 and 14")) if k in cfgs]
W, H = 7.2, 6.4 + 0.3 * (len(ROWS) - 3); K = 6.4 / H; yl = lambda y: y * K; yu = lambda y: 1 - (1 - y) * K   # lower block keeps its inches from the bottom, upper block from the top
DH = 3.55 if os.environ.get("FLEX_READOUT", "latent") == "latent" else 0.0   # 11/29 reorganisation (codex 116): band below for the gene errors and lineage programs moved from Fig. 6
HF = H + DH; fig = plt.figure(figsize=(W, HF)); cmap = mpl.colormaps["YlGnBu"]; norm = mpl.colors.Normalize(-0.2, 1.0)
_fy = lambda y: (y * H + DH) / HF; _fh = lambda h: h * H / HF; _add, _text, _legend = fig.add_axes, fig.text, fig.legend
fig.add_axes = lambda r, **k: _add([r[0], _fy(r[1]), r[2], _fh(r[3])], **k); fig.text = lambda x, y, s, **k: _text(x, _fy(y), s, **k)
def _leg(*a, **k):
    if "bbox_to_anchor" in k: k["bbox_to_anchor"] = (k["bbox_to_anchor"][0], _fy(k["bbox_to_anchor"][1]))
    return _legend(*a, **k)
fig.legend = _leg
# A: which days were sequenced
ax = fig.add_axes([0.25, yl(0.64), 0.40, yu(0.85) - yl(0.64)])
for i, (key, lab) in enumerate(ROWS):
    y = len(ROWS) - 1 - i; given = [int(x) for x in key.split("|")]; ax.plot([0, len(DAYS) - 1], [y, y], "-", color="#C9CCD0", lw=1.5, zorder=1)
    for j, d in enumerate(DAYS):
        if d in given: ax.plot(j, y, "o", ms=13, mfc="white", mec=US["ink"], mew=1.8, zorder=3)
        else: v = cfgs[key][cfgs[key].day == d].rec.mean(); ax.scatter(j, y, s=260, c=[v], cmap=cmap, norm=norm, edgecolors="none", zorder=3); src.append(dict(panel="A", sequenced=key, day=d, trajectory_recovery=v))
    _text(0.235, ax.get_position().y0 + (y + 0.5) / len(ROWS) * ax.get_position().height, lab, ha="right", va="center", fontsize=10.5)
ax.set_xlim(-0.45, len(DAYS) - 0.55); ax.set_ylim(-0.5, len(ROWS) - 0.5); ax.set_xticks(range(len(DAYS))); ax.set_xticklabels(DAYS); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("Day of differentiation")
ax.plot([], [], "o", ms=9, mfc="white", mec=US["ink"], mew=1.6, label="Sequenced"); ax.scatter([], [], s=120, c=[cmap(norm(0.85))], label="Generated"); ax.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
cax = fig.add_axes([0.545, yu(0.915), 0.105, 0.015 * K]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal"); cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=9, length=2.5); cb.outline.set_visible(False)
fig.text(0.5975, yu(0.94), "Trajectory recovery", ha="center", va="bottom", fontsize=9.5)
# B: 0, 1, 2 intermediate days
ax = fig.add_axes([0.765, yl(0.64), 0.215, yu(0.85) - yl(0.64)])
if len(ROWS) == 3:
    for x, (key, lab) in enumerate(ROWS):
        v = cfgs[key].groupby("seed").rec.mean().values; bar_dots(ax, x, v, US["model"] if x else US["persist"], seed=x)
        for vv in v: src.append(dict(panel="B", sequenced=key, trajectory_recovery=vv))
    ax.axhline(0, color=US["ink"], lw=1.0); ax.set_xticks(range(3)); ax.set_xticklabels(["0", "1", "2"]); ax.set_xlabel("Middle days sequenced"); ax.set_ylabel("Trajectory recovery"); ax.set_ylim(-0.3, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
else:                                                                # one horizontal bar per row of panel A: mean of the seeds, every seed as a point, s.d. whisker
    for i, (key, lab) in enumerate(ROWS):
        y = len(ROWS) - 1 - i; v = cfgs[key].groupby("seed").rec.mean().values; c = US["model"] if i else US["persist"]; m = float(v.mean())
        ax.barh(y, m, height=0.62, color=tint(c), edgecolor=c, linewidth=1.0, zorder=1); ax.plot([m - v.std(ddof=1), m + v.std(ddof=1)], [y, y], color=US["ink"], lw=1.0, zorder=4)
        ax.scatter(v, y + (np.random.RandomState(i).rand(len(v)) - 0.5) * 0.3, s=(3.6 + 0.6) ** 2, color=c, edgecolor="white", linewidth=0.5, zorder=3)
        for vv in v: src.append(dict(panel="B", sequenced=key, trajectory_recovery=vv))
    ax.axvline(0, color=US["ink"], lw=1.0); ax.set_ylim(-0.5, len(ROWS) - 0.5); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-0.3, 1.05); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"]); ax.set_xlabel("Trajectory recovery")
# C: marker genes on generated days (earlier head; days 0, 6, 14, 21 sequenced)
MD = "../RESULTS/marker_newhead/" if os.environ.get("MARKER_SRC", "old") == "new" else B + "figure_package/data/"   # 12/04 registry 120: new = article model R1, same design (marker_newhead.py; log1p CP10K)
tr = pd.read_csv(MD + "marker_gene_trajectories.csv"); re = pd.read_csv(MD + "marker_gene_real_by_day.csv"); an = pd.read_csv(MD + "marker_gene_anchor_days.csv")
assert set(tr.config) == {"R1_D0_6_14_21" if os.environ.get("MARKER_SRC", "old") == "new" else "P2d_K2_D6D14"}
G = (["POU5F1", "KDR", "CDH5", "PECAM1", "PDGFRB", "TAGLN"] if os.environ.get("FLEX_READOUT", "latent") == "latent" else ["POU5F1", "CDH5", "PECAM1", "PDGFRB", "TAGLN", "PDGFRA"]);   # KDR (VEGFR2) added 11/29 at user request (well-known vascular marker); r of 8 candidates was computed before choosing: KDR 1.00, ACTA2 0.97, CDH5 0.94, TAGLN 0.79, VWF 0.71, NANOG 0.52, PDGFRA 0.36, MIXL1 0.14   # main figure: PDGFRA (r = 0.36) shown only in the Extended Data version and the source data (user request 11/29)
pos = {d: i for i, d in enumerate(DAYS)}; x0, y0, w, h, gx, gy = 0.075, yl(0.095), 0.155, yl(0.122), 0.052, yl(0.095)
for n, g in enumerate(G):
    a = fig.add_axes([x0 + (n % 3) * (w + gx), y0 + (1 - n // 3) * (h + gy), w, h]); r = re[re.gene == g].sort_values("day"); p = tr[tr.gene == g].sort_values("held_out_day"); q = an[an.gene == g]
    a.plot([pos[d] for d in r.day], r.real_mean, "-", color=US["ink"], lw=2.0, zorder=1, label="Measured"); a.plot([pos[d] for d in q.anchor_day], q.true_mean, "o", ms=6, mfc="white", mec=US["model"], mew=1.7, zorder=3, label="Sequenced day")
    a.plot([pos[d] for d in p.held_out_day], p.pred_mean, "o", ms=5, color=US["model"], zorder=4, label="Generated day"); a.set_title(g, fontstyle="italic", fontsize=10.5, pad=3); from scipy.stats import pearsonr as _pr; _pp = p.drop_duplicates("held_out_day"); a.set_title("r = %.2f" % _pr(_pp.pred_mean, _pp.true_mean)[0], loc="right", fontsize=9.5, pad=3, color=US["model"]); a.set_xticks([0, 4, 7]); a.set_xticklabels([0, 6, 21]); a.margins(y=0.14); a.set_ylim(bottom=min(0, a.get_ylim()[0]))
    if n == 0: hC, lC = a.get_legend_handles_labels()
    for _, row in p.iterrows(): src.append(dict(panel="C", gene=g, day=row.held_out_day, generated=row.pred_mean, measured=row.true_mean))
fig.text(0.018, y0 + h + gy / 2, "Mean expression", rotation=90, ha="left", va="center", fontsize=10.5); fig.text(x0 + 1.5 * w + gx, yl(0.012), "Day of differentiation", ha="center", va="bottom", fontsize=10.5)
if len(G) == 6: fig.legend(hC, lC, loc="lower left", bbox_to_anchor=(x0 - 0.01, y0 + 2 * h + gy + yl(0.04)), ncol=3, handletextpad=0.4, columnspacing=1.2)
else: fig.legend(hC, lC, loc="center left", bbox_to_anchor=(x0 + 2 * (w + gx), y0 + h / 2), ncol=1, handletextpad=0.4, labelspacing=0.7, frameon=False)
# D: any single intermediate day
ax = fig.add_axes([0.765, yl(0.095), 0.215, yl(0.34)]); ks = sorted(one)
for x, d in enumerate(ks):
    bar_dots(ax, x, one[d], US["model"], seed=x) if len(one[d]) > 1 else ax.bar(x, one[d][0], width=0.72, color=tint(US["model"]), edgecolor=US["model"], linewidth=1.0)
    for vv in one[d]: src.append(dict(panel="D", sequenced=f"0|{d}|21", trajectory_recovery=float(vv)))
k0 = cfgs["0|21"].groupby("seed").rec.mean().mean(); ax.axhline(k0, ls="--", color=US["ink"], lw=1.0)
ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_xlabel("Middle day sequenced"); ax.set_ylabel("Trajectory recovery"); ax.set_ylim(-0.3, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
for s_, x_, y_ in (("A", 0.012, yu(0.985)), ("B", 0.69, yu(0.985)), ("C", 0.012, yl(0.535)), ("D", 0.69, yl(0.535))): panel(fig, s_, x_, y_)
fig.add_axes, fig.text, fig.legend = _add, _text, _legend
if DH > 0:
    # ---- C (continued): error of the six genes on each generated day, StackOT against linear interpolation, nearest sequenced day and gene mean (moved from Fig. 6e)
    from matplotlib.lines import Line2D
    RW = re.pivot_table(index="gene", columns="day", values="real_mean")[DAYS]; PWc = pd.concat([an.rename(columns={"anchor_day": "day"})[["gene", "day", "pred_mean"]], tr.rename(columns={"held_out_day": "day"})[["gene", "day", "pred_mean"]]]).drop_duplicates(["gene", "day"]).pivot_table(index="gene", columns="day", values="pred_mean")
    TRN = sorted(an.anchor_day.unique()); HLD = sorted(tr.held_out_day.unique())
    FM = [("StackOT", US["model"], "-o"), ("Linear", "#555555", "-s"), ("Nearest day", US["persist"], "--^"), ("Gene mean", US["pca"], ":D")]; rowsE = []
    for g_ in G:
        rv = RW.loc[g_]; pv = PWc.loc[g_]; sc_ = float(rv.std(ddof=0))
        for h in HLD:
            lo_ = max(t for t in TRN if t < h); hi_ = min(t for t in TRN if t > h); near = lo_ if (h - lo_) <= (hi_ - h) else hi_
            est = {"StackOT": pv[h], "Linear": rv[lo_] + (rv[hi_] - rv[lo_]) * (h - lo_) / (hi_ - lo_), "Nearest day": rv[near], "Gene mean": rv.mean()}
            for m, e_ in est.items(): rowsE.append(dict(panel="E", gene=g_, day=h, method=m, observed_mean=rv[h], estimate=e_, standardized_error=abs(e_ - rv[h]) / sc_))
    FE = pd.DataFrame(rowsE); src += rowsE; ymx = float(np.ceil(FE.standardized_error.max() * 2) / 2)
    yE, hE, wE, gE = 2.28 / HF, 0.74 / HF, 0.124, 0.031
    for k, g_ in enumerate(G):
        ax = fig.add_axes([0.075 + k * (wE + gE), yE, wE, hE])
        for m, col, sty in FM:
            s_ = FE[(FE.gene == g_) & (FE.method == m)]; ax.plot(s_.day, s_.standardized_error, sty, color=col, ms=4, lw=1.8 if m == "StackOT" else 1.2, label=m, zorder=5 if m == "StackOT" else 3, clip_on=False)
        ax.set_xticks(HLD); ax.set_xlim(2.6, 7.4); ax.set_ylim(0, ymx); ax.set_title(g_, fontstyle="italic", fontsize=10, pad=3)
        if k: ax.set_yticklabels([])
        else: ax.set_ylabel("Error, SD\nacross days", fontsize=9.5); hE_, lE_ = ax.get_legend_handles_labels()
    fig.text(0.075 + 3 * (wE + gE) - gE / 2, yE - 0.24 / HF, "Generated day", ha="center", va="top", fontsize=10)
    fig.legend(hE_, lE_, loc="lower left", bbox_to_anchor=(0.07, yE + hE + 0.20 / HF), ncol=4, handletextpad=0.4, columnspacing=1.2)
    # ---- E: lineage programs over days (moved from Fig. 6d): mean z-score of each program's marker genes, measured course and StackOT
    LIN = [("PSC", "PSC", "#96BCD6"), ("Mesoderm", "Mesoderm", "#3B9A5F"), ("Endothelial", "Endothelial", US["model"]), ("Mural", "Mural", "#7F6BB0"), ("Epithelial", "Epithelial", "#D3A21A"), ("NeuralCrest", "Neural crest", "#B5282E")]
    GSET = re.drop_duplicates("gene").set_index("gene")["gene_set"]; LOWX = [g for g in RW.index if GSET[g] in [l[0] for l in LIN] and RW.loc[g].max() < 0.01]; GS2 = GSET[~GSET.index.isin(LOWX)]
    mu_ = RW.mean(1); sd_ = RW.std(1, ddof=0); ZR = RW.sub(mu_, axis=0).div(sd_, axis=0); ZP = PWc.sub(mu_, axis=0).div(sd_, axis=0)
    yL, hL = 0.50 / HF, 0.78 / HF
    for i, (key, lab, col) in enumerate(LIN):
        ax = fig.add_axes([0.075 + i * (wE + gE), yL, wE, hL]); gg = GS2[GS2 == key].index; m_ = ZR.loc[gg].mean(); s2 = ZR.loc[gg].std(ddof=0); p_ = ZP.loc[gg].mean()
        for h in HLD: ax.axvspan(h - 0.5, h + 0.5, color="#E9F0F8", lw=0, zorder=0)
        ax.fill_between(DAYS, m_ - s2, m_ + s2, color="#D9D9D9", lw=0, zorder=1); ax.plot(DAYS, m_, color=US["ink"], lw=1.8, zorder=3); ax.plot(DAYS, p_[DAYS], color=US["model"], lw=1.1, ls=(0, (3, 1.5)), zorder=4)
        ax.plot(TRN, p_[TRN], "o", ms=4, mfc="white", mec=US["model"], mew=1.2, zorder=5); ax.plot(HLD, p_[HLD], "o", ms=3.6, color=US["model"], zorder=6)
        ax.set_ylim(-2.5, 3.0); ax.set_yticks([-2, 0, 2]); ax.set_xlim(-1.5, 22.5); ax.set_xticks([0, 7, 14, 21]); ax.set_title(lab, fontsize=10, pad=3, color=col)
        if i: ax.set_yticklabels([])
        else: ax.set_ylabel("Mean z-score", fontsize=9.5)
        for d in DAYS: src.append(dict(panel="F", lineage=lab, day=d, measured_mean_z=m_[d], measured_sd_over_genes=s2[d], stackot_mean_z=p_[d], n_genes=len(gg)))
    fig.text(0.075 + 3 * (wE + gE) - gE / 2, yL - 0.24 / HF, "Day of differentiation", ha="center", va="top", fontsize=10)
    hL_ = [Line2D([], [], color=US["ink"], lw=1.8, label="Measured"), Line2D([], [], marker="o", ls="", mfc="white", mec=US["model"], mew=1.2, ms=4.5, label="Sequenced day"), Line2D([], [], marker="o", ls="", color=US["model"], ms=4, label="Generated day"), Line2D([], [], color=US["model"], lw=1.1, ls=(0, (3, 1.5)), label="StackOT")]
    fig.legend(handles=hL_, loc="lower left", bbox_to_anchor=(0.07, yL + hL + 0.18 / HF), ncol=4, handletextpad=0.4, columnspacing=1.2)
    panel(fig, "F", 0.012, yL + hL + 0.50 / HF)
    panel(fig, "E", 0.012, yE + hE + 0.52 / HF)
out = "../FIGURES/fig3_flexible_days" + ("" if SOURCE == "old" else "_newhead" + ("" if os.environ.get("FLEX_READOUT", "latent") == "latent" else "_" + os.environ["FLEX_READOUT"])); pd.DataFrame(src).to_csv(out + "_source.csv", index=False); print(check_text(fig)); fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
