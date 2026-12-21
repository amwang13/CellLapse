# figED_firstlast_user.py -- StackOT against published generators with only the first and last day given, six time courses (four sealed until the recipe
# was frozen). Same values and rules as fig3_headtohead.py (RESULTS/interp_e0_table.csv, interp_confirm_table.csv); redrawn in the user style.
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from userstyle import user_style, US, panel, check_text
user_style(); R = "../RESULTS/"; MAIN = "Stack_R1_without_composition_component"; SQ = "Squidiff_path_firstlast_nonoise"
e = pd.read_csv(R + "interp_e0_table.csv", low_memory=False); e = e[e.design == "two ends only (E0)"].assign(code=lambda d: d.dataset.map({"vascular organoid": "vasc", "inner-ear organoid": "ie"}))
c = pd.read_csv(R + "interp_confirm_table.csv", low_memory=False); c = c[c.design_code == "e0"].assign(code=lambda d: d.dataset_code)
# 2026-12-20: Squidiff by the protocol of its authors' differentiation notebook (first-day cells, first-to-last direction), noise term off: sqdir_e0_table.py
x = pd.read_csv(R + "interp_e0_sqdir_table.csv", low_memory=False).assign(code=lambda d: d.dataset.map({"vascular organoid": "vasc", "inner-ear organoid": "ie"}))
T = pd.concat([e, c, x], ignore_index=True); T = T[T.block.isin(["skill", "population"]) & (T.variant.isin(["native", "measured"]))]
T = T[~T.day.astype(str).str.contains("all|mean|days")]; T["value"] = pd.to_numeric(T.value, errors="coerce")
CODES = [("vasc", "Vessel"), ("ie", "Inner ear"), ("epi", "Epicardioid"), ("mcc", "hESC-endo"), ("lung", "Lung"), ("adr", "Adrenal")]
COMPS = [("OT_CFM", "all", "OT-CFM", "full output gene set", US["otcfm"]), ("scNODE", "scnode2000", "scNODE", "2,000 genes", US["scnode"]), (SQ, "sq500", "Squidiff", "500 genes", US["squidiff"])]
METS = [("zero_frac_mae_trainthr", "Zero-fraction\nerror", "lower", "lin"), ("total_variance_ratio", "Variance ratio,\ngenerated/real", "one", "log"),
        ("gene_variance_pearson", "Per-gene variance,\ncorrelation", "higher", "lin"), ("energy_pc50", "Energy distance\nto measured", "lower", "lin"),
        ("composition_tv", "Proportions,\ndistance", "lower", "lin")]
# registry 119 (fork A, 2026-12-04): the former sixth row, mean-expression skill against the straight line, is removed (self-designed reference; the tables
# hold no reference-free mean-expression read-out for all six courses). Mean expression in this design: Extended Data Fig. 5 (Pearson r, two courses).
def val(code, method, space, met):
    seeds = ["ensemble of 3 seeds"] if met == "skill_vs_linear_interp" else ["seed-averaged"]
    x = T[(T.code == code) & (T.method == method) & (T.gene_space == space) & (T.metric == met) & T.seed.isin(seeds)]
    return float(x.groupby("day").value.mean().mean()) if len(x) else np.nan
def ref(code, space, met):
    x = T[(T.code == code) & (T.method == "REF_floor_heldout_other_half") & (T.gene_space == space) & (T.metric == met)]
    return float(x.groupby("day").value.mean().mean()) if len(x) else np.nan
ncs = [sum(np.isfinite(val(cd, cm, sp, METS[0][0])) for cd, _ in CODES) for cm, sp, _, _, _ in COMPS]
W, H = 7.2, 7.85; fig = plt.figure(figsize=(W, H)); L0, R0, T0, B0 = 1.25, 7.05, 7.07, 1.25; gapx = 0.58; unit = (R0 - L0 - 2 * gapx) / sum(ncs); rowh, gapy = 0.88, 0.30; src = []; wins = {}
x0 = L0
for j, (cm, sp, cl, spl, col) in enumerate(COMPS):
    wj = unit * ncs[j]
    for i, (met, ml, better, scale) in enumerate(METS):
        if cl == "Squidiff" and met == "composition_tv": continue   # Squidiff is not scored on composition (STAR Methods): one population per sampler call
        y1 = T0 - i * (rowh + gapy); ax = fig.add_axes([x0 / W, (y1 - rowh) / H, wj / W, rowh / H]); k = 0; xt = []
        for code, lab in CODES:
            a, b, f = val(code, MAIN, sp, met), val(code, cm, sp, met), ref(code, sp, met)
            if np.isnan(b): continue
            ax.plot([k, k], [a, b], "-", color=US["grey"], lw=1.2, zorder=1); ax.plot(k, b, "s", ms=6, color=col, mec="white", mew=0.5, zorder=3); ax.plot(k, a, "o", ms=6.5, color=US["model"], mec="white", mew=0.5, zorder=4)
            if met != "skill_vs_linear_interp" and np.isfinite(f): ax.plot([k - 0.3, k + 0.3], [f, f], "-", color=US["ink"], lw=1.2, zorder=2)
            w = (abs(np.log2(a)) < abs(np.log2(b))) if better == "one" else ((a < b) if better == "lower" else (a > b)); wins.setdefault((cl, met), []).append(bool(w))
            src.append(dict(comparator=cl, gene_space=spl, metric=met, course=code, stackot=a, comparator_value=b, measured_other_half=f, stackot_better=bool(w))); xt.append(lab); k += 1
        if scale == "log": ax.set_yscale("log"); ax.axhline(1, color=US["ink"], lw=0.8, ls=":"); ax.set_yticks([0.1, 0.5, 1]); ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f"{y:g}")); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        if met == "skill_vs_linear_interp": ax.axhline(0, color=US["ink"], lw=0.8, ls=":")
        ax.set_xlim(-0.6, k - 0.4); ax.set_xticks(range(k)); ax.margins(y=0.18)
        if i == len(METS) - 1 or (cl == "Squidiff" and i == len(METS) - 2): ax.set_xticklabels(xt, rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
        else: ax.set_xticklabels([])
        if j == 0: ax.set_ylabel(ml, fontsize=9.5)
        n = wins[(cl, met)]; ax.text(0.5, 1.03, f"{sum(n)} of {len(n)}", transform=ax.transAxes, fontsize=9, color=US["ink"], ha="center", va="bottom")
        if i == 0: fig.text((x0 + wj / 2) / W, (y1 + 0.34) / H, f"{cl}\n{spl}", fontsize=10, ha="center", va="bottom", color=col, fontweight="bold", linespacing=1.1)
    x0 += wj + gapx
from matplotlib.lines import Line2D
hs = [Line2D([], [], marker="o", ls="", ms=6.5, color=US["model"], mec="white", label="StackOT"), Line2D([], [], marker="s", ls="", ms=6, color=US["dgrey"], mec="white", label="Published generator"),
      Line2D([], [], ls="-", color=US["ink"], lw=1.2, label="Measured cells, other half")]
fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(L0 / W, 0.35 / H), ncol=3, columnspacing=1.4, handletextpad=0.4)
pass
pass
fig.canvas.draw(); print(check_text(fig)); pd.DataFrame(src).to_csv("../FIGURES/figED_firstlast_user_source.csv", index=False); fig.savefig("../FIGURES/figED_firstlast_user.png", dpi=300); fig.savefig("../FIGURES/figED_firstlast_user.pdf")
S = pd.DataFrame(src); print(S.groupby(["comparator", "metric"]).stackot_better.agg(["sum", "size"]).to_string())
