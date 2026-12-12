# gen_user_core_v5.py -- registry 119 copy of gen_user_core.py: (1) PRESCIENT (KEGG growth, primary; its own 2,000 genes) added as its own pair, with StackOT
# scored next to it from the same files (zero fraction: interp_gen/scores/{scnode,prescient}_*.json, rows reference=full, seeds 42-44 averaged per day;
# cluster distance: interp_gen/scores_res_pub117, same truth-share-weighted rule as res_comparison_folds.csv, checked identical for scNODE);
# (2) no stars: each pair is labelled with the number of withheld days on which StackOT is better (frozen 117.4 rule; no significance claim).
# gen_user_core.py -- shared data + drawing for fig6_generators_user.py / figED_generators_user.py (user style, absolute grids).
# Same values, tests and marks as fig6_generators_main.py / fig4_generators_userstyle.py: RESULTS/interp_e0_table.csv (zero fraction, leave-one-day-out)
# and RESULTS/ct_all_folds.csv (prereg 97/97.1). Each comparator is scored in its own gene space with StackOT scored in the same space next to it.
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
from userstyle import user_style, US, CT, panel, bar_dots, check_text, dot_handle
user_style()
NAME = "StackOT"; R = "../RESULTS/"; MAIN = "Stack_R1_without_composition_component"
COL = {NAME: US["model"], "OT-CFM": US["otcfm"], "scNODE": US["scnode"], "Squidiff": US["squidiff"], "PRESCIENT": "#A0603A"}
e = pd.read_csv(R + "interp_e0_table.csv", low_memory=False)
e = e[(e.design == "dense (leave one day out)") & (e.metric == "zero_frac_mae_trainthr") & e.variant.isin(["native", "measured"])].copy()
e["ds"] = e.dataset.map({"vascular organoid": "vasc", "inner-ear organoid": "ie"}); e["value"] = pd.to_numeric(e.value); e["hold"] = e.day.astype(int)
e = e.rename(columns={"gene_space": "space"})[["ds", "hold", "space", "method", "value"]].assign(metric="zero")
c = pd.read_csv(R + "ct_all_folds.csv"); c["method"] = c.method.replace({"this_model": MAIN, "REF_other_half": "REF_floor_heldout_other_half"})
T = pd.concat([e, c[["ds", "hold", "space", "method", "metric", "value"]]], ignore_index=True)
# registry 104 (RESULTS/res_comparison_folds.csv; resolution 0.5, no gate; StackOT and comparator over the clusters covered by both)
_r = pd.read_csv(R + "res_comparison_folds.csv"); _r = _r[(_r.resolution == 0.5) & (_r.gate == 0) & (_r.base == "StackOT")]
_RM = {"res_bulk_r": "bulk_pearson", "res_L1": "L1_r", "res_L2": "L2_w1", "res_tv": "abundance_tv", "res_energy": "energy_pc50"}
_RO = {("all", "OT-CFM"): ("all", "OT_CFM"), ("scnode2000", "scNODE"): ("scnode2000", "scNODE"), ("sq500", "Squidiff"): ("sq500", "Squidiff_path_flank_nonoise"), ("sq500", "scGen"): ("sq500g", "scGen")}
_rows = []
for (sp, o), (alias, code) in _RO.items():
    x = _r[(_r.space == sp) & (_r.other == o)]; f_ = _r[(_r.space == sp) & (_r.other == "REF_B2")]
    for k, col in _RM.items():
        _rows += [dict(ds=d_, hold=h_, space=alias, method=MAIN, metric=k, value=v_) for d_, h_, v_ in zip(x.ds, x.hold, x[col + "_base"])]
        _rows += [dict(ds=d_, hold=h_, space=alias, method=code, metric=k, value=v_) for d_, h_, v_ in zip(x.ds, x.hold, x[col + "_other"])]
        _rows += [dict(ds=d_, hold=h_, space=alias, method="REF_floor_heldout_other_half", metric=k, value=v_) for d_, h_, v_ in zip(f_.ds, f_.hold, f_[col + "_other"])]
T = pd.concat([T, pd.DataFrame(_rows)], ignore_index=True); COL["scGen"] = US["scgen"]

# ---- registry 119: PRESCIENT pair (space alias "prescient2000")
import json as _json, os as _os
_IG = "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen"; _SEEDS = [42, 43, 44]; _p = []
def _rowval(path, method, variant, col):
    if not _os.path.exists(path): return np.nan
    r = pd.DataFrame(_json.load(open(path))["rows"]); r = r[(r.method == method) & (r.variant == variant) & (r.reference == "full") & (r.seed.isin(_SEEDS))]
    if variant == "measured": r = pd.DataFrame(_json.load(open(path))["rows"]); r = r[(r.method == method) & (r.variant == variant) & (r.reference == "halfA")]; return float(r[col].astype(float).mean()) if len(r) else np.nan
    return float(r[col].astype(float).mean()) if len(r) == len(_SEEDS) else np.nan
def _res_pair(path, other, space="scnode2000"):
    rows = _json.load(open(path))["rows"]; key = {(r["space"], r["resolution"], r["gate"], r["entity"], r["seed"]): r for r in rows}; ms, cs = [], []
    for sd in _SEEDS:
        a, b = key.get((space, 0.5, 0, "StackOT", sd)), key.get((space, 0.5, 0, other, sd))
        if a is None or b is None: return np.nan, np.nan
        w = np.array(a["share_B1"], float); both = (np.array(a["n_assigned"]) >= 30) & (np.array(b["n_assigned"]) >= 30)
        x, y = np.array(a["L2_w1"], float), np.array(b["L2_w1"], float); m_ = both & np.isfinite(x) & np.isfinite(y)
        ms.append((x[m_] * w[m_]).sum() / w[m_].sum()); cs.append((y[m_] * w[m_]).sum() / w[m_].sum())
    return float(np.mean(ms)), float(np.mean(cs))
for _ds, _days in (("vasc", [3, 4, 5, 6, 7, 14]), ("ie", [3, 6, 8, 10, 13, 18, 24, 30])):
    for _h in _days:
        _p += [dict(ds=_ds, hold=_h, space="prescient2000", method=MAIN, metric="zero", value=_rowval(f"{_IG}/scores/scnode_{_ds}_hold{_h}.json", MAIN, "native", "zero_frac_mae_trainthr")),
               dict(ds=_ds, hold=_h, space="prescient2000", method="PRESCIENT_kegg", metric="zero", value=_rowval(f"{_IG}/scores/prescient_{_ds}_hold{_h}.json", "PRESCIENT_kegg", "native", "zero_frac_mae_trainthr")),
               dict(ds=_ds, hold=_h, space="prescient2000", method="REF_floor_heldout_other_half", metric="zero", value=_rowval(f"{_IG}/scores/scnode_{_ds}_hold{_h}.json", "REF_floor_heldout_other_half", "measured", "zero_frac_mae_trainthr"))]
        _a, _b = _res_pair(f"{_IG}/scores_res_pub117/res_{_ds}_hold{_h}.json", "PRESCIENT_kegg"); _f = _res_pair(f"{_IG}/scores_res_pub117/res_{_ds}_hold{_h}.json", "REF_B2")[1]
        _p += [dict(ds=_ds, hold=_h, space="prescient2000", method=MAIN, metric="res_L2", value=_a), dict(ds=_ds, hold=_h, space="prescient2000", method="PRESCIENT_kegg", metric="res_L2", value=_b),
               dict(ds=_ds, hold=_h, space="prescient2000", method="REF_floor_heldout_other_half", metric="res_L2", value=_f)]
T = pd.concat([T, pd.DataFrame(_p)], ignore_index=True)
DS = [("vasc", "Blood-vessel organoid"), ("ie", "Inner-ear organoid")]
PAIRS = {"all": ("OT_CFM", "OT-CFM", "full output gene set", "Full output\ngene set"), "scnode2000": ("scNODE", "scNODE", "2,000 genes", "2,000\ngenes"), "sq500": ("Squidiff_path_flank_nonoise", "Squidiff", "500 genes", "500\ngenes"),
         "sq500g": ("scGen", "scGen", "500 genes", "500\ngenes"), "prescient2000": ("PRESCIENT_kegg", "PRESCIENT", "2,000 genes", "2,000\ngenes")}
def vec(ds, sp, m, met): return T[(T.ds == ds) & (T.space == sp) & (T.method == m) & (T.metric == met)].groupby("hold").value.mean()
def boot(d, n=10000, seed=0):
    rs = np.random.RandomState(seed); d = np.asarray(d); b = d[rs.randint(0, len(d), (n, len(d)))].mean(1); return np.percentile(b, [2.5, 97.5])
PANELS = {"zero": ("zero", "Zero-fraction error", ["all", "scnode2000", "prescient2000", "sq500"], "lower", (0, 0.5), [0, 0.2, 0.4]),
          "var": ("total_var_ratio_pc50", "Cell-to-cell variance,\ngenerated / measured", ["all", "scnode2000"], "one", (0, 1.6), [0, 0.5, 1, 1.5]),
          "within": ("within_type_r", "Within-type expression,\nPearson r", ["all", "scnode2000"], "higher", (0.5, 1.2), [0.5, 0.75, 1]),
          "prop": ("type_tv", "Cell-type proportions,\ndistance to measured", ["all", "scnode2000"], "lower", (0, 0.9), [0, 0.4, 0.8]),
          "res_bulk": ("res_bulk_r", "Mean over all cells,\nPearson r", ["all", "scnode2000", "sq500"], "higher", (0, 1.3), [0, 0.5, 1]),
          "res_L2": ("res_L2", "Distance to measured\ndistributions in clusters", ["all", "scnode2000", "prescient2000", "sq500"], "lower", (0, 0.32), [0, 0.1, 0.2, 0.3]),
          "res_L2g": ("res_L2", "Distance to measured\ndistributions in clusters", ["all", "scnode2000", "sq500", "sq500g"], "lower", (0, 0.32), [0, 0.1, 0.2, 0.3]),
          "res_L1": ("res_L1", "Cluster means,\nPearson r", ["all", "scnode2000", "sq500", "sq500g"], "higher", (0, 1.5), [0, 0.5, 1]),
          "res_tv": ("res_tv", "Cluster proportions,\ndistance to measured", ["all", "scnode2000", "sq500", "sq500g"], "lower", (0, 1.0), [0, 0.4, 0.8]),
          "res_energy": ("res_energy", "Multivariate distance\nwithin clusters", ["all", "scnode2000", "sq500", "sq500g"], "lower", (0, 12), [0, 4, 8]),
          "time": ("time_acc", "Cells assigned to\nthe held-out day", ["all", "scnode2000"], "higher", (0, 1.3), [0, 0.5, 1])}
def draw(fig, L, key, x0, x1, y0, y1, src, gap=0.025, short=True):
    met, yl, spaces, better, ylim, yt = PANELS[key]; w = (x1 - x0 - gap) / 2; span = ylim[1] - ylim[0]
    for j, (ds, dl) in enumerate(DS):
        ax = fig.add_axes([x0 + j * (w + gap), y0, w, y1 - y0]); x = 0; xt = []; xl = []
        for sp in spaces:
            cm, cl, gl, gl2 = PAIRS[sp]; a = vec(ds, sp, MAIN, met); b = vec(ds, sp, cm, met); days = a.index.intersection(b.index); a, b = a[days], b[days]
            bar_dots(ax, x, a.values, COL[NAME], width=0.8, jitter=0.2, seed=1, dot=3.0); bar_dots(ax, x + 1, b.values, COL[cl], width=0.8, jitter=0.2, seed=2, dot=3.0)
            f = vec(ds, sp, "REF_floor_heldout_other_half", met).reindex(days).mean()
            if np.isfinite(f) and better != "one": ax.plot([x - 0.5, x + 1.5], [f, f], "--", color=US["ink"], lw=1.0, zorder=4)
            g = (np.abs(np.log(b)) - np.abs(np.log(a))) if better == "one" else ((b - a) if better == "lower" else (a - b)); lo, hi = boot(g.values)
            nd = len(g); wins = int((g > 0).sum()); mark = f"{wins}/{nd}"
            top = max(a.max(), b.max(), f if (np.isfinite(f) and better == "higher") else -9, 1.0 if better == "one" else -9); yb = top + 0.06 * span
            ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
            ax.text(x + 0.5, yb + 0.035 * span, mark, ha="center", va="bottom", fontsize=9)
            src.append(dict(panel=L, metric=met, course=ds, gene_space=gl, comparator=cl, n_days=len(days), this_model=a.mean(), comparator_value=b.mean(), measured_other_half=f,
                            gain_this_model=g.mean(), ci_lo=lo, ci_hi=hi, days_stackot_better=wins, call=("StackOT better" if wins >= {6: 5, 8: 7}.get(nd, nd) else ("comparator better" if nd - wins >= {6: 5, 8: 7}.get(nd, nd) else "not separable"))))
            xt.append(x + 0.5); xl.append(gl2); x += 2.6
        if better == "one": ax.axhline(1, ls="--", color=US["ink"], lw=1.0, zorder=4)
        ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt] if j == 0 else []); ax.set_xlim(-0.8, x - 0.8); ax.set_xticks(xt); ax.set_xticklabels(xl); ax.tick_params(axis="x", length=0, pad=4)
        ax.set_title(dl.replace(' organoid', '') if short else dl, fontsize=10, pad=5)
        if j == 0: ax.set_ylabel(yl)
def legend(fig, y, methods=("StackOT", "OT-CFM", "scNODE", "PRESCIENT", "Squidiff"), x=0.10):
    h = [dot_handle(COL[m], m) for m in methods] + [Line2D([], [], ls="--", color=US["ink"], lw=1.0, label="Sequenced cells")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(x - 0.012, y), ncol=len(h), handlelength=1.3, handleheight=0.8, handletextpad=0.4, columnspacing=1.3, borderaxespad=0)
