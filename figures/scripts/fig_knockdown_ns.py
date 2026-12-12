import os
# fig_knockdown_ns.py -- knockdown transfer to an unseen cell line, second style pass. Same data as fig7_knockdown_user.py; no number is recomputed differently.
# Emphasis moved to the published comparator (CPA); look-up and ridge are grey reference methods.
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from naturestyle import user_style, NS, panel, check_text, dotbar, dot_handle, tint
user_style(); H = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"
PG7 = pd.read_csv(H + "RESULTS/kd_fig7_pergene.csv"); TB = pd.read_csv(H + "RESULTS/kd_magnitude_tertiles.csv"); PG = pd.read_csv(H + "RESULTS/kd_magnitude_pergene.csv")
LN = ["k562", "rpe1", "jurkat", "hepg2"]; LAB = {"k562": "K562", "rpe1": "RPE1", "jurkat": "Jurkat", "hepg2": "HepG2"}; MK = {"k562": "o", "rpe1": "s", "jurkat": "^", "hepg2": "D"}
NM = {"look": "look-up (calibrated)", "ridge": "ridge R1 (calibrated)", "model": "our generator (archived, calibrated)", "cpa": "CPA raw, minus reconstructed controls [primary]"}
COL = {"look": NS["lookup"], "ridge": NS["ridge"], "model": NS["model"], "cpa": NS["cpa"]}; LBL = {"look": "Look-up", "ridge": "Ridge", "model": "StackOT", "cpa": "CPA"}; src = []
DH = 2.7; W, Hh = 7.2, 7.0 + DH; fig = plt.figure(figsize=(W, Hh))        # DH: third row (panels E, F; registry 95.10) added 2026-11-28
# A (hero, full width): every knockdown is a point
ax = fig.add_axes([0.75 / W, (Hh - 0.72 - 2.15) / Hh, 6.25 / W, 2.15 / Hh]); KA = ["cpa", "look", "model"]
for i, l in enumerate(LN):
    for j, k in enumerate(KA):
        v = PG7[(PG7.line == l) & (PG7.method == NM[k])].pearson.dropna().values; m = dotbar(ax, i + (j - 1) * 0.27, v, COL[k], width=0.24, jitter=0.085, ms=1.9, alpha=0.55, err=False, raster=True, seed=j)
        src.append(dict(panel="A", line=LAB[l], method=LBL[k], quantity="Pearson per knockdown", mean=m, n=len(v)))
    ax.text(i, -0.02, f"n = {len(v)}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=NS["ink"])
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(4)); ax.set_xticklabels([LAB[l] for l in LN]); ax.tick_params(axis="x", pad=16, length=0); ax.set_xlim(-0.5, 3.5)
ax.set_ylabel("Correlation with the\nmeasured response"); ax.legend(handles=[dot_handle(COL[k], LBL[k]) for k in KA], loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)
yb, hb, wb = 0.72 + DH, 1.95, 1.72; xb = [0.75, 3.08, 5.28]
# B: skill over no change, one point per held-out line
ax = fig.add_axes([xb[0] / W, yb / Hh, wb / W, hb / Hh]); KB = ["look", "ridge", "model"]   # CPA is not ranked on skill (registry 95.9: its raw output is not calibrated and carries no knockdown identity)
for j, k in enumerate(KB):
    v = [PG7[(PG7.line == l) & (PG7.method == NM[k])].skill.mean() for l in LN]; ax.bar(j, np.mean(v), width=0.62, color=tint(COL[k]), edgecolor=COL[k], linewidth=1.0, zorder=1)
    for q, l in enumerate(LN): ax.plot(j + (q - 1.5) * 0.12, v[q], MK[l], ms=5.5, mfc=COL[k], mec="white", mew=0.6, zorder=3); src.append(dict(panel="B", line=LAB[l], method=LBL[k], quantity="skill over no change", mean=v[q]))
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(3)); ax.set_xticklabels([LBL[k] for k in KB]); ax.set_xlim(-0.6, 2.6); ax.set_ylabel("Skill over mean response")
fig.legend(handles=[mpl.lines.Line2D([], [], marker=MK[l], ls="", color=NS["dgrey"], ms=6, label=LAB[l]) for l in LN], loc="lower left", bbox_to_anchor=(xb[0] / W, (yb + hb + 0.04) / Hh), ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0)
# C: where the gain is
ax = fig.add_axes([xb[1] / W, yb / Hh, wb / W, hb / Hh]); ax.axhline(0, color=NS["ink"], lw=1.0); con = "model - look-up"
for i, t in enumerate(["weak", "middle", "strong"]):
    g = TB[TB.tertile.astype(str) == t]; ax.bar(i, g[con].mean(), width=0.62, color=tint(NS["model"]), edgecolor=NS["model"], linewidth=1.0, zorder=1)
    for q, l in enumerate(LN):
        r = g[g.line == l].iloc[0]; xx = i + (q - 1.5) * 0.12; ax.plot([xx, xx], [r[con + " lo"], r[con + " hi"]], color=NS["ink"], lw=0.9, zorder=2); ax.plot(xx, r[con], MK[l], ms=5.5, mfc=NS["model"], mec="white", mew=0.6, zorder=3)
        src.append(dict(panel="C", line=LAB[l], method="StackOT minus look-up", quantity=f"skill, {t} third", mean=r[con]))
ax.set_xticks(range(3)); ax.set_xticklabels(["Weak", "Middle", "Strong"]); ax.set_xlabel("Response size"); ax.set_ylabel("StackOT − look-up, skill")
# D: larger responses are predicted better
ax = fig.add_axes([xb[2] / W, yb / Hh, wb / W, hb / Hh]); M = "rev@anchor|r5"; rho = []; g = PG[PG.line == "k562"].dropna(subset=[f"{M}|r_B"])
ax.scatter(g.mag_A, g[f"{M}|r_B"], s=7, color=NS["model"], alpha=0.5, lw=0, rasterized=True)
for l in LN: q = PG[PG.line == l].dropna(subset=[f"{M}|r_B"]); rho.append(spearmanr(q.mag_A, q[f"{M}|r_B"]).correlation)
ax.set_xscale("log"); ax.set_xlim(0.03, 0.32); ax.set_xticks([0.04, 0.08, 0.16]); ax.set_xticklabels(["0.04", "0.08", "0.16"]); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter()); ax.axhline(0, color=NS["ink"], lw=1.0)
ax.set_xlabel("Response size"); ax.set_ylabel("StackOT correlation"); fig.text(xb[2] / W, (yb + hb + 0.08) / Hh, f"K562, rank corr. {rho[0]:.2f}", fontsize=9.5, ha="left", va="bottom")
# E, F: the original Stack in-context procedure under two protocols (registry 95.10; RESULTS/stack_fair_summary.csv, registered cell: form iii, common genes, equal weight per knockdown)
SF = pd.read_csv(H + "RESULTS/stack_fair_summary.csv"); SF = SF[SF.metric == "skill_iii_common"].set_index(["line", "method"]); ye, he, we = 0.78, 1.75, 2.45; xe = [0.75, 4.42]
def lines_bar(ax, j, key, col, qty, lab):
    v = [SF.loc[(l, key), "mean"] for l in LN]; ax.bar(j, np.mean(v), width=0.62, color=tint(col), edgecolor=col, linewidth=1.0, zorder=1)
    for q, l in enumerate(LN):
        r = SF.loc[(l, key)]; xx = j + (q - 1.5) * 0.12; ax.plot([xx, xx], [r.ci_lo, r.ci_hi], color=NS["ink"], lw=0.9, zorder=2); ax.plot(xx, r["mean"], MK[l], ms=5.5, mfc=col, mec="white", mew=0.6, zorder=3)
        src.append(dict(panel=lab, line=LAB[l], method=key, quantity=qty, mean=r["mean"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, n=int(r.n_knockdowns)))
ax = fig.add_axes([xe[0] / W, ye / Hh, we / W, he / Hh])
for j, (k, c) in enumerate([("S_old_synthctrl", NS["stack"]), ("S_fair", NS["stack"]), ("model", NS["model"])]): lines_bar(ax, j, k, c, "skill over no change, common genes", "E")
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(3)); ax.set_xticklabels(["Stack,\noriginal", "Stack,\nmatched", "StackOT"]); ax.set_xlim(-0.6, 2.6); ax.set_ylabel("Skill over mean response")
ax = fig.add_axes([xe[1] / W, ye / Hh, we / W, he / Hh])
for j, k in enumerate(["model - S_old_synthctrl", "model - S_fair"]): lines_bar(ax, j, k, NS["model"], "StackOT minus original Stack, skill", "F")
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(2)); ax.set_xticklabels(["Original\nprotocol", "Matched\nprotocol"]); ax.set_xlim(-0.6, 1.6); ax.set_ylabel("StackOT − Stack, skill")
[panel(fig, s, (x - 0.70) / W, (ye + he + 0.42) / Hh) for s, x in zip("AB" if os.environ.get("KD_ED") else "EF", xe)]
panel(fig, "A", 0.012, 1 - 0.015 * 7.0 / Hh); [panel(fig, s, (x - 0.70) / W, (yb + hb + 0.62) / Hh) for s, x in zip("BCD", xb)]
fig.canvas.draw(); print(check_text(fig), [round(r, 2) for r in rho]); out = H + "FIGURES/fig_knockdown_ns"; pd.DataFrame(src).to_csv(out + "_source.csv", index=False); fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
if os.environ.get("KD_ED"):                               # Extended Data version: only the matched-protocol row (registry 95.10), cropped from the same figure
    from matplotlib.transforms import Bbox
    fig.canvas.draw(); bb = Bbox([[0, 0], [W, ye + he + 0.46]]); o2 = H + "FIGURES/figED_matched_stack"; fig.savefig(o2 + ".png", dpi=300, bbox_inches=bb); fig.savefig(o2 + ".pdf", bbox_inches=bb)
