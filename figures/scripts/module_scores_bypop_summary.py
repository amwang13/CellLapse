# module_scores_bypop_summary.py -- CellLapse against each arm on the programme read-out WITHIN a population.
# Read-out: |module score of the arm - module score of the measured withheld day|, inside that population.
# Pairing is within (withheld day, population, module, gene space). Two-level bootstrap: resample the
# withheld days in which the population is present, then the independently trained models within each day.
# Every population the assignment reaches is reported, including those present in only one or two folds,
# with the fold count next to it, rather than dropped for low n.
import pandas as pd, numpy as np
R = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/REVISION_20261208/RESULTS"
d = pd.read_csv(f"{R}/module_scores_bypop_rows.csv"); d["err"] = d["diff"].abs()
A = "CellLapse"; NB = 10000; rows = []
for sp in sorted(d.gene_space.unique()):
    for mod in sorted(d.module.unique()):
        for pop in sorted(d.population.unique()):
            m = d[(d.gene_space == sp) & (d.module == mod) & (d.population == pop)]
            a = m[m.arm == A][["hold", "seed", "err", "n_cells_arm"]]
            if a.empty: continue
            for B in sorted(set(m.arm) - {A}):
                b = m[m.arm == B][["hold", "seed", "err"]]
                key = ["hold", "seed"] if set(b.seed) == set(a.seed) and b.seed.nunique() > 1 else ["hold"]
                M = a.merge(b.drop(columns=[] if key == ["hold", "seed"] else ["seed"]), on=key,
                            suffixes=("_a", "_b"))
                if M.empty: continue
                M["df"] = M.err_a - M.err_b
                hs = sorted(M.hold.unique()); G = [M[M.hold == h]["df"].values for h in hs]
                n = min(len(x) for x in G); Garr = np.array([x[:n] for x in G])
                rs = np.random.RandomState(0)
                di = rs.randint(0, len(hs), (NB, len(hs))); si = rs.randint(0, n, (NB, len(hs), n))
                samp = Garr[di[:, :, None], si].mean(axis=2).mean(axis=1)
                lo, hi = np.percentile(samp, [2.5, 97.5]); mn = M["df"].mean()
                rows.append({"gene space": sp, "module": mod, "population": pop, "CellLapse against": B,
                             "n_withheld_days": len(hs), "withheld_days": ",".join(map(str, hs)),
                             "median cells of this population per arm": int(M.n_cells_arm.median()),
                             "CellLapse error": round(M.err_a.mean(), 4), "other error": round(M.err_b.mean(), 4),
                             "mean_diff": round(mn, 4), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                             "excludes_zero": bool(hi < 0 or lo > 0),
                             "favours": "CellLapse" if mn < 0 else "the other arm",
                             "n_pairs": len(M), "pairs CellLapse better": int((M["df"] < 0).sum())})
T = pd.DataFrame(rows); T.to_csv(f"{R}/module_scores_bypop_summary.csv", index=False)
# No silent drops. A comparison needs CellLapse and the other arm in the SAME gene space; any arm that has
# rows but never reaches a comparison is named here. Until 2026-12-08 scNODE and all four PRESCIENT arms
# were dropped exactly this way, because they live in the 2,000-gene space and CellLapse had no row there.
seen = set(zip(T["gene space"], T["CellLapse against"])) if len(T) else set()
have = {(sp, ar) for sp, ar in zip(d.gene_space, d.arm) if ar != A}
missed = sorted(have - seen)
if missed:
    print("\nARMS WITH ROWS BUT NO COMPARISON (CellLapse has no row in that gene space):")
    for sp, ar in missed: print(f"  - {ar} in gene space {sp}")
else:
    print("\nevery arm that has rows is compared in its own gene space")
pd.set_option("display.width", 270, "display.max_columns", 30)
print(f"{len(T)} comparisons -> {R}/module_scores_bypop_summary.csv")
print("\n=== every population reached, with how many withheld days it appears in ===")
print(d.groupby("population").hold.nunique().to_string())
w = T[T.excludes_zero]
print(f"\nintervals excluding zero: {len(w)} of {len(T)}; CellLapse ahead in "
      f"{int((w.favours=='CellLapse').sum())}, behind in {int((w.favours!='CellLapse').sum())}")
print("\n=== the mural programme inside the mural population (the negative result of the all-cells version) ===")
mm = T[(T.module == "mural differentiation") & (T.population == "Mural")]
print(mm[["gene space", "CellLapse against", "n_withheld_days", "median cells of this population per arm",
          "CellLapse error", "other error", "mean_diff", "ci_lo", "ci_hi", "excludes_zero", "favours",
          "pairs CellLapse better", "n_pairs"]].to_string(index=False) if len(mm) else "no rows")
print("\n=== all intervals excluding zero ===")
print(w[["gene space", "module", "population", "CellLapse against", "n_withheld_days", "CellLapse error",
         "other error", "mean_diff", "ci_lo", "ci_hi", "favours", "pairs CellLapse better",
         "n_pairs"]].to_string(index=False) if len(w) else "none")
