# ds133_fig2.py -- registry 133, figure after codex review: day-resolved detection of 14 lineage genes in generated cells of withheld days, three seeds.
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt, os
exec(open("userstyle.py").read()); user_style(); mpl.rcParams["svg.fonttype"] = "none"
R = "../RESULTS/downstream133/"; A = pd.read_csv(R + "positive_share_seeds.csv", dtype={"seed": str}); S = pd.read_csv(R + "positive_share_summary_seeds.csv", dtype={"seed": str})
T = pd.read_csv(R + "summary_by_seed.csv", dtype={"seed": str}); T = T[T.set == "own genes"]; CO = pd.read_csv(R + "codetection_summary.csv", dtype={"seed": str})
DAYS = [3, 4, 5, 6, 7, 14]; xs = np.arange(6); SEEDS = ["42", "43", "44"]; M = ["StackOT", "OT-CFM", "scNODE", "PRESCIENT", "Squidiff"]; NAME = {"StackOT": "CellLapse"}
COL = {"Measured": US["ink"], "StackOT": US["model"], "Squidiff": US["squidiff"], "OT-CFM": US["otcfm"], "scNODE": US["scnode"], "PRESCIENT": "#A0603A"}
ORDER = ["POU5F1", "LIN28A", "SOX2", "KRT8", "KRT19", "KDR", "FLT1", "MEF2C", "CDH5", "PECAM1", "TIE1", "SOX17", "PDGFRB", "PAX3"]
fig = plt.figure(figsize=(7.2, 8.4)); src = []
for k, g in enumerate(ORDER):
    ax = fig.add_axes([0.075 + (k % 5) * 0.187, 0.835 - (k // 5) * 0.135, 0.145, 0.085])
    for m in M[::-1]:
        q = A[(A.method == m) & (A.gene == g)].pivot(index="seed", columns="day", values="pos").reindex(columns=DAYS)
        if q.isna().any().any(): continue
        v = q.mean(0).values; big = m == "StackOT"
        if big: ax.fill_between(xs, q.min(0).values, q.max(0).values, color=COL[m], alpha=0.25, lw=0, zorder=3)
        ax.plot(xs, v, color=COL[m], lw=2.0 if big else 1.0, marker="o", ms=3.4 if big else 2.0, mec="white", mew=0.4, zorder=4 if big else 2)
        for d, x in zip(DAYS, v): src.append(dict(panel="A", gene=g, method=NAME.get(m, m), day=d, positive_share_mean_of_seeds=x))
    t = A[(A.method == "Measured") & (A.gene == g)].set_index("day").reindex(DAYS).pos.values; ax.plot(xs, t, color=COL["Measured"], lw=2.0, ls=(0, (3, 1.2)), marker="o", ms=3.4, mec="white", mew=0.4, zorder=5)
    for d, x in zip(DAYS, t): src.append(dict(panel="A", gene=g, method="Measured", day=d, positive_share_mean_of_seeds=x))
    ax.set_xticks(xs); ax.set_xticklabels(DAYS, fontsize=7.5); ax.set_ylim(-0.04, 1.04); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"] if k % 5 == 0 else [], fontsize=7.5); ax.set_title(g, fontstyle="italic", fontsize=9, pad=2)
    if k % 5 == 0 and k // 5 == 1: ax.set_ylabel("Share of cells in which the gene is detected", fontsize=9)
    if k >= 10: ax.set_xlabel("Withheld day", fontsize=8.5, labelpad=1)
h = [mpl.lines.Line2D([], [], color=COL["Measured"], lw=2.0, ls=(0, (3, 1.2)), label="Measured")] + [mpl.lines.Line2D([], [], color=COL[m], lw=2.0 if m == "StackOT" else 1.0, marker="o", ms=3.4, mec="white", label=NAME.get(m, m)) for m in M]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 0.978), ncol=6, columnspacing=1.0, handletextpad=0.4, handlelength=1.5, borderaxespad=0, fontsize=8.5); panel(fig, "A", 0.005, 0.99)
# B: first withheld day on which >= 10% of cells are positive; CellLapse per seed, comparators (identical in the three seeds, asserted)
ax = fig.add_axes([0.80, 0.565, 0.0, 0.0]); ax.axis("off")
axb = fig.add_axes([0.085, 0.125, 0.37, 0.325]); rows_b = ["KDR", "FLT1", "KRT19", "KRT8", "PDGFRB", "SOX2", "POU5F1", "LIN28A", "MEF2C", "CDH5", "PECAM1", "TIE1", "SOX17", "PAX3"]
cols = [("Measured", None)] + [("StackOT", s) for s in SEEDS] + [(m, None) for m in M[1:]]; dcol = {3: "#F1F2F3", 4: "#BFD3EA", 5: "#5E93CC"}
for i, g in enumerate(rows_b):
    for j, (m, s) in enumerate(cols):
        if m == "Measured": v = S[(S.method == "StackOT") & (S.gene == g)].first_meas_10.iloc[0]
        elif s is not None: v = S[(S.method == m) & (S.seed == s) & (S.gene == g)].first_gen_10.iloc[0]
        else:
            q = S[(S.method == m) & (S.gene == g)].first_gen_10
            if len(q) == 0: axb.text(j, i, "–", ha="center", va="center", color="#9A9EA4", fontsize=7.5); continue
            assert q.nunique() == 1, (m, g); v = q.iloc[0]
        axb.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fc=dcol[int(v)], ec="none")); axb.text(j, i, str(int(v)), ha="center", va="center", fontsize=7.5, color="white" if int(v) == 5 else US["ink"])
        src.append(dict(panel="B", gene=g, method=NAME.get(m, m), seed=s, first_day_10pct=int(v)))
axb.set_xlim(-0.6, len(cols) - 0.4); axb.set_ylim(len(rows_b) - 0.5, -0.5); axb.set_xticks(range(len(cols))); axb.set_xticklabels(["Measured", "CellLapse, s42", "CellLapse, s43", "CellLapse, s44", "OT-CFM", "scNODE", "PRESCIENT", "Squidiff"], rotation=40, ha="right", fontsize=8)
axb.set_yticks(range(len(rows_b))); axb.set_yticklabels(rows_b, fontstyle="italic", fontsize=8); axb.tick_params(length=0); [sp.set_visible(False) for sp in axb.spines.values()]
axb.set_title("First withheld day with ≥10% of cells positive", fontsize=9.5); panel(fig, "B", 0.005, 0.50)
# C: error of the positive share, rule of sequenced cells vs searched oracle threshold
ax = fig.add_axes([0.57, 0.335, 0.17, 0.125])
for k, m in enumerate(M):
    q = T[T.method == m]; bar_dots(ax, k - 0.2, q.err.values, COL[m], width=0.36, jitter=0.06, seed=k, dot=2.4, err=False)
    ax.bar(k + 0.2, q.err_oracle.mean(), width=0.36, color="white", edgecolor=COL[m], linewidth=1.0, hatch="////", zorder=1); ax.scatter(np.full(3, k + 0.2), q.err_oracle.values, s=7, color=COL[m], edgecolor="white", linewidth=0.4, zorder=3)
    for s_, a_, b_ in zip(q.seed, q.err, q.err_oracle): src.append(dict(panel="C", method=NAME.get(m, m), seed=s_, error_rule_of_sequenced_cells=a_, error_searched_oracle_threshold=b_))
ax.axhline(T[T.method == "Measured half A"].err.iloc[0], color=US["ink"], lw=0.9, ls=(0, (3, 2)))
ax.set_xticks(range(len(M))); ax.set_xticklabels([NAME.get(m, m) for m in M], rotation=40, ha="right", fontsize=8); ax.set_ylabel("Error of positive share", fontsize=9); ax.set_ylim(0, 0.45); ax.set_yticks([0, 0.2, 0.4]); panel(fig, "C", 0.49, 0.50)
# D: co-detection beyond the marginals
ax = fig.add_axes([0.845, 0.335, 0.145, 0.125])
for k, m in enumerate(M):
    q = CO[CO.method == m]; bar_dots(ax, k, q.r_excess.values, COL[m], seed=k, dot=2.4, jitter=0.12, err=False)
    for s_, a_, n_ in zip(q.seed, q.r_excess, q.n_pairs): src.append(dict(panel="D", method=NAME.get(m, m), seed=s_, correlation_of_codetection_excess=a_, n_pairs=n_))
ax.axhline(CO[CO.method == "Measured half A"].r_excess.iloc[0], color=US["ink"], lw=0.9, ls=(0, (3, 2))); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
ax.set_xticks(range(len(M))); ax.set_xticklabels([NAME.get(m, m) for m in M], rotation=40, ha="right", fontsize=8); ax.set_ylabel("Co-detection,\ncorrelation\nwith measured", fontsize=8.5); panel(fig, "D", 0.755, 0.50)
# E: later-crossing genes matched at three cut-offs
ax = fig.add_axes([0.57, 0.125, 0.42, 0.085]); cut = [5, 10, 20]
for i, c in enumerate(cut):
    for k, m in enumerate(M):
        q = T[T.method == m][f"late_ok_{c}"].str.split("/", expand=True).astype(int); v = (q[0] / q[1]).values; x = i + (k - 2) * 0.16
        ax.bar(x, v.mean(), width=0.14, color=tint(COL[m]), edgecolor=COL[m], linewidth=0.9, zorder=1); ax.scatter(np.full(3, x), v, s=7, color=COL[m], edgecolor="white", linewidth=0.4, zorder=3)
        for s_, a_, b_ in zip(T[T.method == m].seed, q[0], q[1]): src.append(dict(panel="E", cutoff_pct=c, method=NAME.get(m, m), seed=s_, genes_matched=a_, genes_crossing_after_day3=b_))
ax.set_xticks(range(3)); ax.set_xticklabels(["≥5%", "≥10%", "≥20%"], fontsize=8.5); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_ylabel("Genes with the\nmeasured first day", fontsize=9); ax.set_xlabel("Cut-off for the share of positive cells", fontsize=8.5, labelpad=1); panel(fig, "E", 0.49, 0.262)
os.makedirs("../FIGURES/explore133", exist_ok=True)
for e in ("png", "svg", "pdf"): fig.savefig(f"../FIGURES/explore133/positive_cells_timing_v2.{e}", dpi=300)
pd.DataFrame(src).to_csv("../FIGURES/explore133/positive_cells_timing_v2_source.csv", index=False); print("ok")
