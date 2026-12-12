# figED8_txref.py -- Extended Data Fig. 8, registry 119 (2026-12-04): knockdown and drug transfer against PUBLISHED comparators only.
# Replaces the kd/drug parts of FINAL_v4/ED8 (look-up, ridge, mean response, upper bound and the skill axes over our calibrated constant are gone).
# Read-outs: Pearson delta (no reference) and error reduction relative to the TxPert general baseline, 1 - sum SSE_method / sum SSE_TxPert (0 = TxPert).
# Data (read-only): RESULTS/kd_txref_{scores,contrasts}.csv + kd_lit/out/score_<line>.npz (per-knockdown values; kd_txref_score.py);
#   RESULTS/drug_txref_{scores,contrasts,units}.csv (lit_score_txref.py); RESULTS/kd_magnitude_pergene.csv (panel E, StackOT only, as the old ED8 D).
# Bars = value over all units; whiskers = 95% bootstrap interval over units (2,000, RandomState(0)); marks above comparator bars = Holm-corrected paired
# bootstrap of StackOT minus that comparator within line x read-out (* StackOT better, † comparator better, n.s.).
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from naturestyle import user_style, NS, panel, check_text, tint
user_style(); H = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"; KO = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2/results/ko_integration/kd_lit/out/"
OUT = H + "FIGURES/FINAL_v5/ED8_knockdown_and_drug_transfer"; import os; os.makedirs(H + "FIGURES/FINAL_v5", exist_ok=True)
COL = {"StackOT": NS["model"], "TxPert general baseline": "#8C9198", "CPA": NS["cpa"], "scGen": "#B07AA1", "CPA (cpa-tools tutorial)": NS["cpa"],
       "PerturBench Linear": "#9C755F", "PerturBench CPA*": "#E39B6B"}
LBL = {"StackOT": "StackOT", "TxPert general baseline": "TxPert general baseline", "CPA": "CPA", "scGen": "scGen", "CPA (cpa-tools tutorial)": "CPA (tutorial settings)",
       "PerturBench Linear": "PerturBench Linear", "PerturBench CPA*": "PerturBench CPA"}
LN = ["k562", "rpe1", "jurkat", "hepg2"]; LAB = {"k562": "K562", "rpe1": "RPE1", "jurkat": "Jurkat", "hepg2": "HepG2"}; src = []
KM = ["StackOT", "TxPert general baseline", "CPA", "scGen"]; DM = ["StackOT", "TxPert general baseline", "PerturBench Linear", "PerturBench CPA*", "CPA (cpa-tools tutorial)"]
KC = pd.read_csv(H + "RESULTS/kd_txref_contrasts.csv"); DC = pd.read_csv(H + "RESULTS/drug_txref_contrasts.csv"); DU = pd.read_csv(H + "RESULTS/drug_txref_units.csv")
KNAME = {"K1": "TxPert general baseline", "CPA": "CPA", "scGen": "scGen", "StackOT": "StackOT"}
def boot(fn, n, B=2000):
    ix = np.random.RandomState(0).randint(0, n, (B, n)); b = np.array([fn(i) for i in ix]); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
# per-unit arrays: knockdown
KD = {}
for l in LN:
    z = np.load(f"{KO}score_{l}.npz"); TX = z["K1|sse"].astype(float)
    for k, m in KNAME.items(): KD[(l, m)] = dict(pe=z[f"{k}|i"].astype(float), sse=z[f"{k}|sse"].astype(float), tx=TX)
DR = {}
for T in ["A549", "MCF7"]:
    for m in DM:
        u = DU[(DU.line == T) & (DU.method == m)].sort_values("unit"); DR[(T, m)] = dict(pe=u.pearson_delta.values.astype(float), sse=u.sse.values.astype(float), tx=u.sse_txpert.values.astype(float))
def stats(d):
    pe, sse, tx = d["pe"], d["sse"], d["tx"]; n = len(sse)
    mp = float(np.nanmean(pe)); lo_p, hi_p = boot(lambda i: np.nanmean(pe[i]), n)
    me = float(1 - sse.sum() / tx.sum()); lo_e, hi_e = boot(lambda i: 1 - sse[i].sum() / tx[i].sum(), n)
    return dict(pe=mp, pe_lo=lo_p, pe_hi=hi_p, er=me, er_lo=lo_e, er_hi=hi_e, n=n)
def mark(C, line, ro, comp):
    r = C[(C.line == line) & (C.readout == ro) & (C.comparator == comp)]
    if not len(r): return ""
    c = r.iloc[0]["call"]; return "*" if c == "StackOT better" else ("†" if c == "comparator better" else "n.s.")
def bars(ax, groups, methods, data, key, C, ro, label_of, ylim, clipnote=True):
    w = 0.8 / len(methods); lo, hi = ylim
    for gi, g in enumerate(groups):
        for mi, m in enumerate(methods):
            s = data[(g, m)]; x = gi + (mi - (len(methods) - 1) / 2) * w; v, a, b = s[key], s[key + "_lo"], s[key + "_hi"]
            vb = max(v, lo); ax.bar(x, vb, width=w * 0.92, color=tint(COL[m]), edgecolor=COL[m], linewidth=1.0, zorder=1)
            if v >= lo: ax.plot([x, x], [max(a, lo), min(b, hi)], color=NS["ink"], lw=0.9, zorder=3)
            else: ax.text(x, lo + 0.02 * (hi - lo), f"{v:.1f}".replace("-", "\u2212"), rotation=90, ha="center", va="bottom", fontsize=8.5, color=COL[m], zorder=4)
            cm = m if m != "StackOT" else ("TxPert general baseline" if "TxPert general baseline" not in methods else None)
            if cm is not None:
                t = mark(C, g, ro, cm); top = max(min(b, hi), 0) if v >= lo else 0.0
                ax.text(x, top + 0.02 * (hi - lo), t, ha="center", va="bottom", fontsize=9 if t == "n.s." else 11, rotation=90 if t == "n.s." else 0, color=NS["ink"])
            src.append(dict(panel=ax._plabel, group=g, method=label_of(m), readout=key, value=v, ci_lo=a, ci_hi=b, n_units=s["n"], mark_vs_StackOT=(mark(C, g, ro, cm) if cm else "")))
    ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(len(groups))); ax.set_ylim(lo, hi); ax.set_xlim(-0.55, len(groups) - 0.45)
W, Hh = 7.2, 9.4; fig = plt.figure(figsize=(W, Hh)); L1, wA, L2 = 0.78, 2.72, 4.42; h = 1.85
SK = {(l, m): stats(KD[(l, m)]) for l in LN for m in KM}; SD = {(T, m): stats(DR[(T, m)]) for T in ["A549", "MCF7"] for m in DM}
# row 1: knockdown (Replogle et al. 2022 lines; leave-one-line-out)
y1 = Hh - 0.25 - 0.62 - h
ax = fig.add_axes([L1 / W, y1 / Hh, wA / W, h / Hh]); ax._plabel = "A"
bars(ax, LN, KM, SK, "pe", KC, "pearson_delta", lambda m: m, (0, 0.5)); ax.set_xticklabels([LAB[l] for l in LN]); ax.set_ylabel("Pearson delta,\nper knockdown")
ax.set_yticks([0, 0.25, 0.5])
ax = fig.add_axes([L2 / W, y1 / Hh, wA / W, h / Hh]); ax._plabel = "B"
bars(ax, LN, [m for m in KM if m != "TxPert general baseline"], SK, "er", KC, "err_red_vs_txpert_pooled", lambda m: m, (-1.0, 0.5)); ax.set_xticklabels([LAB[l] for l in LN])
ax.set_ylabel("Error reduction vs\nTxPert general baseline"); ax.set_yticks([-1, -0.5, 0, 0.5])
hs = [mpl.patches.Patch(facecolor=tint(COL[m]), edgecolor=COL[m], label=LBL[m]) for m in KM]
fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(L1 / W, (y1 + h + 0.18) / Hh), ncol=4, handlelength=1.2, columnspacing=1.2, borderaxespad=0)
fig.text(L1 / W, (y1 + h + 0.5) / Hh, "Knockdown, held-out cell line", fontsize=10.5, fontweight="bold", ha="left", va="bottom")
# row 2: drugs (sci-Plex3, highest dose; leave-one-line-out)
y2 = y1 - 1.25 - h
ax = fig.add_axes([L1 / W, y2 / Hh, wA / W, h / Hh]); ax._plabel = "C"
bars(ax, ["A549", "MCF7"], DM, SD, "pe", DC, "pearson_delta", lambda m: LBL[m], (0, 0.3)); ax.set_xticklabels(["A549", "MCF7"]); ax.set_ylabel("Pearson delta,\nper compound")
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax = fig.add_axes([L2 / W, y2 / Hh, wA / W, h / Hh]); ax._plabel = "D"
bars(ax, ["A549", "MCF7"], [m for m in DM if m != "TxPert general baseline"], SD, "er", DC, "err_red_vs_txpert_pooled", lambda m: LBL[m], (-1.0, 0.5)); ax.set_xticklabels(["A549", "MCF7"])
ax.set_ylabel("Error reduction vs\nTxPert general baseline"); ax.set_yticks([-1, -0.5, 0, 0.5])
hs = [mpl.patches.Patch(facecolor=tint(COL[m]), edgecolor=COL[m], label=LBL[m]) for m in DM]
fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(L1 / W, (y2 + h + 0.18) / Hh), ncol=3, handlelength=1.2, columnspacing=1.2, borderaxespad=0)
fig.text(L1 / W, (y2 + h + 0.72) / Hh, "Drug, held-out cell line", fontsize=10.5, fontweight="bold", ha="left", va="bottom")
# row 3: StackOT per-knockdown correlation against the size of the measured response (StackOT only; as the old ED8 D)
y3 = 0.62; h3 = 1.7; PG = pd.read_csv(H + "RESULTS/kd_magnitude_pergene.csv"); M = "rev@anchor|r5"; LC = {"k562": NS["model"], "rpe1": NS["otcfm"], "jurkat": NS["scnode"], "hepg2": NS["squidiff"]}; rho = []
ax = fig.add_axes([L1 / W, y3 / Hh, wA / W, h3 / Hh])
for l in LN:
    g = PG[PG.line == l]; ax.scatter(g.mag_A, g[f"{M}|r_B"], s=5, color=LC[l], alpha=0.45, lw=0, rasterized=True); g = g.dropna(subset=[f"{M}|r_B"]); rho.append(spearmanr(g.mag_A, g[f"{M}|r_B"]).correlation)
    src.append(dict(panel="E", group=LAB[l], method="StackOT", readout="Spearman(response size, Pearson per knockdown)", value=rho[-1], n_units=len(g)))
ax.set_xscale("log"); ax.set_xlim(0.03, 0.32); ax.set_xticks([0.04, 0.08, 0.16]); ax.set_xticklabels(["0.04", "0.08", "0.16"]); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xlabel("Size of measured response"); ax.set_ylabel("StackOT correlation,\nper knockdown")
fig.text(L1 / W, (y3 + h3 + 0.08) / Hh, f"Rank correlation {min(rho):.2f} to {max(rho):.2f} across lines", fontsize=9.5, ha="left", va="bottom")
ax.legend(handles=[mpl.lines.Line2D([], [], marker="o", ls="", color=LC[l], ms=5, label=LAB[l]) for l in LN], loc="upper left", bbox_to_anchor=(1.03, 1.0), handletextpad=0.2, borderaxespad=0)
fig.text(L2 / W + 0.06, (y3 + 0.95) / Hh, "* StackOT better\n† comparator better\nn.s. not separable\n(paired bootstrap, Holm)\nB, D: mark over StackOT =\nStackOT vs TxPert general\nbaseline (the zero line)", fontsize=9, ha="left", va="center", color=NS["ink"])
for s, (x, y) in zip("ABCDE", [(L1, y1 + h), (L2, y1 + h), (L1, y2 + h), (L2, y2 + h), (L1, y3 + h3)]): panel(fig, s, (x - 0.74) / W, (y + 0.62 if s in "AB" else y + (0.82 if s in "CD" else 0.42)) / Hh)
fig.canvas.draw(); check_text(fig); pd.DataFrame(src).to_csv(OUT + "_source.csv", index=False); fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf")
print("saved", OUT, [round(r, 2) for r in rho])
