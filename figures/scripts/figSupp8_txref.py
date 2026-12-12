# figSupp8_txref.py -- Supplementary Fig. 8, registry 119 (2026-12-04): the original Stack in-context procedure under two prompt protocols vs StackOT,
# knockdown transfer to a held-out line, now as error reduction relative to the TxPert general baseline (was: skill over the mean-treatment constant).
# Registered cell unchanged (form iii, disjoint anchor, 4,606 common genes, target transcript excluded). Data: RESULTS/stackfair_txref_{scores,contrasts}.csv (sf_txref.py).
# A: pooled error reduction per line (marker) and mean over lines (bar); 0 = TxPert general baseline. B: StackOT minus each Stack protocol, pooled, with 95% paired
# bootstrap interval over knockdowns; Holm over the three StackOT comparisons per line (marks: * StackOT better, n.s.).
import os, numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from naturestyle import user_style, NS, panel, check_text, tint
user_style(); H = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/"; OUT = H + "FIGURES/FINAL_v5/SuppFig8_matched_stack"; os.makedirs(H + "FIGURES/FINAL_v5", exist_ok=True)
S = pd.read_csv(H + "RESULTS/stackfair_txref_scores.csv"); C = pd.read_csv(H + "RESULTS/stackfair_txref_contrasts.csv"); C = C[C.readout == "err_red_vs_txpert_pooled"]
LN = ["k562", "rpe1", "jurkat", "hepg2"]; LAB = {"k562": "K562", "rpe1": "RPE1", "jurkat": "Jurkat", "hepg2": "HepG2"}; MK = {"k562": "o", "rpe1": "s", "jurkat": "^", "hepg2": "D"}; src = []
W, Hh = 7.2, 3.6; fig = plt.figure(figsize=(W, Hh)); y0, h = 0.75, 2.2
ax = fig.add_axes([0.85 / W, y0 / Hh, 2.5 / W, h / Hh])
for j, (m, c, lab) in enumerate([("Stack, original protocol", NS["stack"], "Stack,\noriginal"), ("Stack, matched protocol", NS["stack"], "Stack,\nmatched"), ("StackOT", NS["model"], "StackOT")]):
    v = [float(S[(S.line == l) & (S.method == m)].err_red_vs_txpert_pooled.iloc[0]) for l in LN]; ax.bar(j, np.mean(v), width=0.62, color=tint(c), edgecolor=c, lw=1.0, zorder=1)
    for q, l in enumerate(LN):
        ax.plot(j + (q - 1.5) * 0.12, v[q], MK[l], ms=5.5, mfc=c, mec="white", mew=0.6, zorder=3); src.append(dict(panel="A", line=LAB[l], method=m, err_red_vs_txpert_pooled=v[q]))
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(3)); ax.set_xticklabels(["Stack,\noriginal", "Stack,\nmatched", "StackOT"]); ax.set_xlim(-0.6, 2.6)
ax.set_ylabel("Error reduction vs\nTxPert general baseline"); ax.set_ylim(-0.12, 0.42)
ax.legend(handles=[mpl.lines.Line2D([], [], marker=MK[l], ls="", color=NS["dgrey"], mec="white", ms=6, label=LAB[l]) for l in LN], loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, handletextpad=0.1, columnspacing=0.9, borderaxespad=0)
ax = fig.add_axes([4.45 / W, y0 / Hh, 2.5 / W, h / Hh])
for j, comp in enumerate(["Stack, original protocol", "Stack, matched protocol"]):
    for q, l in enumerate(LN):
        r = C[(C.line == l) & (C.comparator == comp)].iloc[0]; xx = j + (q - 1.5) * 0.15
        ax.plot([xx, xx], [r.ci_lo, r.ci_hi], color=NS["ink"], lw=0.9, zorder=2); ax.plot(xx, r.stackot_minus_comparator, MK[l], ms=5.5, mfc=NS["model"], mec="white", mew=0.6, zorder=3)
        t = "*" if r.call == "StackOT better" else ("†" if r.call == "comparator better" else "n.s."); ax.text(xx, r.ci_hi + 0.006, t, ha="center", va="bottom", fontsize=9 if t == "n.s." else 11, rotation=90 if t == "n.s." else 0)
        src.append(dict(panel="B", line=LAB[l], method=f"StackOT - {comp}", diff_pooled=r.stackot_minus_comparator, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_holm=r.p_holm, call=r.call, n_knockdowns=int(r.n_knockdowns)))
ax.axhline(0, color=NS["ink"], lw=1.0); ax.set_xticks(range(2)); ax.set_xticklabels(["Original\nprotocol", "Matched\nprotocol"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.02, 0.17)
ax.set_ylabel("StackOT − Stack,\nerror reduction")
panel(fig, "A", 0.012, 0.985); panel(fig, "B", 3.62 / W, 0.985)
fig.canvas.draw(); check_text(fig); pd.DataFrame(src).to_csv(OUT + "_source.csv", index=False); fig.savefig(OUT + ".png", dpi=300); fig.savefig(OUT + ".pdf"); print("saved", OUT)
