# figED3_v5.py -- registry 119 (fork A, 2026-12-04): Extended Data Fig. 3 rebuilt without self-designed references.
# Old ED3 = clips of fig6_generators_user.py (A: mean over all cells; E: cell-to-cell variance) and fig6_systems.py (B: four organoids with
# "Squidiff-style", "PCA, linear", "Nearest day"; C: StackOT vs best simple estimate; D: epicardioid). Old B and C are dropped (self-designed comparators).
# Same tables, same per-day values; marks are day-consistency counts (held-out days on which StackOT is better), not significance marks (117.4 / 119).
#   A  mean expression over all cells, Pearson r, leave one day out, blood-vessel and inner-ear courses, each comparator in its own gene space (registry 104)
#   B  epicardioid course, mean over all cells, Pearson r, StackOT against OT-CFM, scNODE, Squidiff, scGen (registry 102.18)
#   C  cell-to-cell variance, generated / measured (gen_user_core PANELS["var"])
from v5A_core import *
W, H = 7.2, 6.1; fig = plt.figure(figsize=(W, H)); src = []
legend(fig, 1 - 0.32 / H, methods=("StackOT", "OT-CFM", "scNODE", "Squidiff", "scGen"), x=0.06)
draw_days(fig, "A", "res_bulk", 0.11, 0.985, 1 - 2.55 / H, 1 - 1.05 / H, src, gap=0.04, short=False); panel(fig, "A", 0.012, 1 - 0.62 / H)
# B: epicardioid
R_ = "../RESULTS/"; EC = pd.read_csv(R_ + "epi_lodo_compare_rows.csv"); EC = EC[EC.seed.astype(str) != "-1"] if "seed" in EC else EC
PAIRS_F = [("all", "OT-CFM", "OT-CFM", US["otcfm"]), ("scnode2000", "scNODE", "scNODE", US["scnode"]), ("sq500", "Squidiff", "Squidiff", US["squidiff"]), ("sq500", "scGen", "scGen", US["scgen"])]
def fvals(space, method, met):
    x = EC[(EC.space == space) & (EC.method.isin(["StackOT", method]))].groupby(["method", "held_out_day"])[met].mean(); return x["StackOT"], x[method]
yb0, yb1 = 0.62 / H, 2.22 / H
ax = fig.add_axes([0.11, yb0, 0.36, yb1 - yb0]); x = 0; xt = []; xl = []; ylim = (0, 1.3); span = ylim[1] - ylim[0]
for sp, m, lab, c in PAIRS_F:
    a, b = fvals(sp, m, "pearson_mean"); idx = a.index.intersection(b.index); a, b = a[idx], b[idx]
    bar_dots(ax, x, a.values, US["model"], width=0.8, jitter=0.2, seed=1, dot=2.6); bar_dots(ax, x + 1, b.values, c, width=0.8, jitter=0.2, seed=2, dot=2.6)
    g = a - b; nw = int((g.values > 0).sum()); mark = f"{nw}/{len(g)} days"; yb = max(a.max(), b.max()) + 0.06 * span
    ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
    ax.text(x + 0.5, yb + 0.035 * span, mark, ha="center", va="bottom", fontsize=8)
    src.append(dict(panel="B", organoid="Epicardioid", metric="pearson_mean", comparator=lab, n_days=len(idx), this_model=a.mean(), comparator_value=b.mean(), gain_this_model=g.mean(), call=f"StackOT better on {nw} of {len(g)} held-out days"))
    src += [dict(panel="B", organoid="Epicardioid", metric="pearson_mean", comparator=lab, held_out_day=d_, this_model=va, comparator_value=vb) for d_, va, vb in zip(idx, a.values, b.values)]
    xt.append(x + 0.5); xl.append(lab); x += 2.5
ax.set_ylim(*ylim); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"]); ax.set_xlim(-0.8, x - 0.7); ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=9); ax.tick_params(axis="x", length=0, pad=4)
ax.set_ylabel("Mean over all cells,\nPearson r"); ax.set_title("Epicardioid organoid", fontsize=10, pad=5); panel(fig, "B", 0.012, 2.62 / H)
draw_days(fig, "C", "var", 0.60, 0.985, yb0, yb1, src, gap=0.03); panel(fig, "C", 0.515, 2.62 / H)
pd.DataFrame(src).to_csv("../FIGURES/figED3_v5_source.csv", index=False); print(check_text(fig))
fig.savefig("../FIGURES/figED3_v5.png", dpi=300); fig.savefig("../FIGURES/figED3_v5.pdf")
