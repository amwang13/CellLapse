# fig7_knockdown_user.py -- knockdown transfer to an unseen cell line, user style (2026-11-27). Rebuilt from data; replaces the PNG-crop composite fig5_combined_house.
# A, B: RESULTS/kd_fig7_pergene.csv (SCRIPTS/kd_fig7_dump.py = kd_cpa_score.py plus a per-knockdown dump). C: RESULTS/kd_magnitude_tertiles.csv. D: RESULTS/kd_magnitude_pergene.csv.
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from userstyle import user_style, US, panel, check_text
user_style(); H = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"
PG7 = pd.read_csv(H + "RESULTS/kd_fig7_pergene.csv"); TB = pd.read_csv(H + "RESULTS/kd_magnitude_tertiles.csv"); PG = pd.read_csv(H + "RESULTS/kd_magnitude_pergene.csv")
LN = ["k562", "rpe1", "jurkat", "hepg2"]; LAB = {"k562": "K562", "rpe1": "RPE1", "jurkat": "Jurkat", "hepg2": "HepG2"}
NM = {"const": "constant (source mean)", "look": "look-up (calibrated)", "ridge": "ridge R1 (calibrated)", "model": "our generator (archived, calibrated)", "cpa": "CPA raw, minus reconstructed controls [primary]"}
COL = {"const": US["persist"], "look": US["pca"], "ridge": US["scnode"], "model": US["model"], "cpa": US["dgrey"]}
LBL = {"const": "Mean response", "look": "Look-up", "ridge": "Ridge", "model": "StackOT", "cpa": "CPA (tutorial settings)"}
LC = {"k562": US["model"], "rpe1": US["otcfm"], "jurkat": US["scnode"], "hepg2": US["squidiff"]}; src = []
def boot(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; ix = np.random.RandomState(0).randint(0, len(v), (2000, len(v))); b = v[ix].mean(1); return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def grouped(ax, keys, col, pan):
    w = 0.8 / len(keys)
    for i, l in enumerate(LN):
        for j, k in enumerate(keys):
            m, lo, hi = boot(PG7[(PG7.line == l) & (PG7.method == NM[k])][col]); x = i + (j - (len(keys) - 1) / 2) * w
            ax.bar(x, m, width=w * 0.9, color=COL[k], label=LBL[k] if i == 0 else None); ax.plot([x, x], [lo, hi], color=US["ink"], lw=1.0, zorder=3)
            src.append(dict(panel=pan, line=LAB[l], method=LBL[k], quantity=col, mean=m, lo=lo, hi=hi)); print(pan, LAB[l], LBL[k], f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]")
    ax.axhline(0, color=US["ink"], lw=1.0); ax.set_xticks(range(4)); ax.set_xticklabels([LAB[l] for l in LN]); ax.set_xlim(-0.55, 3.55)
W, Hh = 7.2, 6.9; fig = plt.figure(figsize=(W, Hh)); L1, L2, wA = 0.105, 0.60, 0.385; yT, hT, yB, hB = 0.585, 0.285, 0.085, 0.29
# A
ax = fig.add_axes([L1, yT, wA, hT]); grouped(ax, ["look", "ridge", "model"], "skill", "A"); ax.set_ylabel("Skill over mean response"); ax.set_xlabel("Held-out cell line")
# B
ax = fig.add_axes([L2, yT, wA, hT]); grouped(ax, ["const", "look", "ridge", "model", "cpa"], "pearson", "B"); ax.set_ylabel("Correlation per knockdown"); ax.set_xlabel("Held-out cell line")
h_, l_ = ax.get_legend_handles_labels(); fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.53, 0.955), ncol=5, handlelength=1.0, handletextpad=0.4, columnspacing=1.3)
# C
ax = fig.add_axes([L1, yB, wA, hB]); ax.axhline(0, color=US["ink"], lw=1.0); con = "model - look-up"
for i, t in enumerate(["weak", "middle", "strong"]):
    g = TB[TB.tertile.astype(str) == t]; ax.bar(i, g[con].mean(), width=0.72, color=US["pca"], zorder=1)
    for k, l in enumerate(LN):
        r = g[g.line == l].iloc[0]; xx = i + (k - 1.5) * 0.15; ax.plot([xx, xx], [r[con + " lo"], r[con + " hi"]], color=US["ink"], lw=1.0, zorder=3)
        ax.plot(xx, r[con], "o", ms=5.5, mfc=LC[l], mec=US["ink"], mew=0.8, zorder=4, label=LAB[l] if i == 0 else None); src.append(dict(panel="C", line=LAB[l], method="StackOT minus look-up", quantity=f"skill, {t} third", mean=r[con], lo=r[con + " lo"], hi=r[con + " hi"]))
ax.set_xticks(range(3)); ax.set_xticklabels(["Weakest", "Middle", "Strongest"]); ax.set_xlabel("Third of knockdowns by response size"); ax.set_ylabel("StackOT minus look-up, skill")
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=4, handletextpad=0.1, columnspacing=0.5)
# D
ax = fig.add_axes([L2, yB, wA, hB]); M = "rev@anchor|r5"; rho = []
for l in LN:
    g = PG[PG.line == l]; ax.scatter(g.mag_A, g[f"{M}|r_B"], s=5, color=LC[l], alpha=0.45, lw=0, rasterized=True); g = g.dropna(subset=[f"{M}|r_B"]); rho.append(spearmanr(g.mag_A, g[f"{M}|r_B"]).correlation)
    src.append(dict(panel="D", line=LAB[l], method="StackOT", quantity="Spearman of response size vs correlation", mean=rho[-1]))
assert f"{min(rho):.2f}" == "0.74" and f"{max(rho):.2f}" == "0.86", rho
ax.set_xscale("log"); ax.set_xlim(0.03, 0.32); ax.set_xticks([0.04, 0.08, 0.16]); ax.set_xticklabels(["0.04", "0.08", "0.16"]); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.axhline(0, color=US["ink"], lw=1.0)
ax.set_xlabel("Size of measured response"); ax.set_ylabel("StackOT correlation")
fig.text(L2, yB + hB + 0.022, f"Rank correlation {min(rho):.2f} to {max(rho):.2f} across lines", ha="left", va="bottom", fontsize=9.5)
for s_, x_, y_ in (("A", 0.012, 0.985), ("B", 0.505, 0.985), ("C", 0.012, 0.47), ("D", 0.505, 0.47)): panel(fig, s_, x_, y_)
fig.canvas.draw(); print(check_text(fig)); out = H + "FIGURES/fig7_knockdown_user"; pd.DataFrame(src).to_csv(out + "_source.csv", index=False); fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
