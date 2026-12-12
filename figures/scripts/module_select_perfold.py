# module_select_perfold.py -- apply the selection rule to every module gene, ONCE PER FOLD, using only the
# days that fold's model was given. The withheld day never enters the selection. Measured cells only; no
# generated cell is read and no module score is computed here.
#
# RULE, version 2 (2026-12-08). Version 1 also carried a "the detection peak must fall inside the window of
# days this step should occupy" clause. It is withdrawn: it emptied the two modules that have no annotated
# target population, because their genes either rise and then stay on (KDR, LMO2) or are sparse (TAL1), and
# every repair of the window was a judgment call made after seeing the data. Version 2 has no window and one
# threshold:
#   (a) A module WITH an annotated target population keeps a gene if
#         P(a random cell of that population expresses it above a random cell of any other population) >= 0.70
#       on library-normalized log1p expression, AND it is detected in >= 10% of that population.
#   (b) A module with NO annotated target population (mesoderm induction, vascular progenitor specification)
#       keeps the collaborator's literature genes as given, subject only to the sparsity guard (>= 10% on at
#       least one day the fold saw). No data-based adaptation is possible for these two, and that is reported.
import sys, json, numpy as np, scipy.sparse as sp, pandas as pd
sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/code")
import igen_common as g
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/REVISION_20261208/RESULTS"
C = g.ic.cache("vasc")
genes = json.load(open(f"{C}/genes.json")); gi = {n: i for i, n in enumerate(genes)}
obs = pd.read_csv(f"{C}/obs.csv", index_col=0)
day = obs["day"].values.astype(int); ct = obs["cell_type"].values
Xr = sp.load_npz(f"{C}/counts_csr.npz"); X = Xr.tocsc(); tot = np.asarray(Xr.sum(axis=1)).ravel()
MOD = {
 "mesoderm induction":               (None,   ["TBXT", "MIXL1", "EOMES"]),
 "vascular progenitor specification":(None,   ["KDR", "ETV2", "TAL1", "LMO2"]),
 "endothelial differentiation":      ("Endo", ["CDH5", "PECAM1", "ERG", "ESAM", "TIE1"]),
 "endothelial maturation":           ("Endo", ["VWF", "TEK", "KLF2", "CLDN5"]),
 "mural differentiation":            ("Mural",["PDGFRB", "ACTA2", "RGS5", "TAGLN", "NOTCH3", "CSPG4",
                                               "KCNJ8", "ABCC9", "MCAM", "ANPEP", "DES", "MYH11", "CNN1",
                                               "MYL9", "CALD1", "HIGD1B", "NDUFA4L2", "HEYL", "EDNRA"]),
 "neural crest specification":       ("NC",   ["PAX3", "TFAP2A", "TFAP2B", "NGFR"]),
}
AUC_T, MINDET_T = 0.70, 10.0
HOLD = [3, 4, 5, 6, 7, 14]                      # days 0 and 21 are never withheld
def auc(v, pos):
    r = pd.Series(v).rank().values; n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rows = []
for h in HOLD:
    keep = day != h; d_in = sorted(set(day[keep].tolist()))
    for mod, (pop, gl) in MOD.items():
        for w in gl:
            if w not in gi:
                rows.append({"fold_withheld_day": h, "module": mod, "gene": w, "present": False,
                             "kept": False, "verdict": "absent from gene set"}); continue
            c = np.asarray(X[:, gi[w]].todense()).ravel()
            best = max(100 * (c[day == d] > 0).mean() for d in d_in)
            if pop is None:
                a, det = None, best; ok = best >= MINDET_T
                verdict = "kept (literature, no population to adapt to)" if ok else "too sparse"
            else:
                m = keep & (ct == pop)
                a = round(auc(np.log1p(c[keep] / np.maximum(tot[keep], 1) * 1e4), (ct == pop)[keep]), 3)
                det = round(100 * (c[m] > 0).mean(), 1)
                ok = (det >= MINDET_T) and (a >= AUC_T)
                verdict = "kept" if ok else ("too sparse" if det < MINDET_T else "does not separate its population")
            rows.append({"fold_withheld_day": h, "module": mod, "gene": w, "present": True,
                         "target_population": pop or "(none annotated)", "auc_target_vs_rest": a,
                         "detected_%": round(det, 1), "kept": bool(ok), "verdict": verdict})
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/module_selection_perfold.csv", index=False)
p = T[T.present].pivot_table(index=["module", "gene"], columns="fold_withheld_day", values="kept", aggfunc="first")
p["folds_kept"] = p[HOLD].sum(axis=1).astype(int)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(f"wrote {OUT}/module_selection_perfold.csv  ({len(T)} rows, {len(HOLD)} folds)\n")
one = T[T.fold_withheld_day == 3].set_index(["module", "gene"])
print("=== per gene: separation from the rest, detection, verdict (fold withholding day 3 shown) ===")
print(one[["target_population", "auc_target_vs_rest", "detected_%", "verdict"]].to_string())
u = p[(p.folds_kept > 0) & (p.folds_kept < len(HOLD))]
print("\n=== genes whose verdict differs between folds ===")
print("none -- every gene gets the same verdict in all 6 folds" if u.empty else u.to_string())
print("\n=== final modules, genes kept in all 6 folds ===")
for mod in MOD:
    k = [gn for (m, gn) in p.index if m == mod and p.loc[(m, gn), "folds_kept"] == len(HOLD)]
    print(f"  {mod}: {len(k)} -> {', '.join(k) if k else 'EMPTY'}"
          + ("   [fewer than 3: report as individual genes]" if len(k) < 3 else ""))
