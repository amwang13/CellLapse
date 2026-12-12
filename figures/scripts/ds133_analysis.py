# ds133_analysis.py -- registry 133 (post hoc, exploratory): day-resolved detection of the 14 lineage genes of Fig. 2d in generated cells of withheld days.
# Input RESULTS/downstream133/vasc_dot14_seeds.npz (ds133_extract_seeds.py): blood-vessel organoid, days 3,4,5,6,7,14 withheld in turn, seeds 42-44.
# positive = value >= tau (smallest non-zero value of the gene among training-day cells of the fold; Fig. 1d / Fig. 2d). Reference = measured half B; ceiling = measured half A.
# Changes after codex review 133: three cut-offs for the first evaluated day; later-crossing genes reported separately; identical gene-day support; searched oracle
# threshold next to the standard rule; threshold-free temporal rank agreement; co-detection beyond the marginals; three seeds, none selected.
import numpy as np, pandas as pd, itertools
from scipy.stats import spearmanr
R = "../RESULTS/downstream133/"; Z = np.load(R + "vasc_dot14_seeds.npz", allow_pickle=True); DOT = list(Z["dot_genes"]); DAYS = [3, 4, 5, 6, 7, 14]; SEEDS = [42, 43, 44]
GEN = ["StackOT", "OT-CFM", "scNODE", "PRESCIENT", "Squidiff"]; nG = len(DOT)
def X(m, d, s): return Z[f"Measured|{d}|{s}"] if m.startswith("Measured") else Z[f"{m}|{d}|{s}"]
pops = [("Measured", "B")] + [("Measured half A", "A")] + [(m, s) for m in GEN for s in SEEDS]
rows = []
for m, s in pops:
    for d in DAYS:
        x = X(m, d, s); tau = Z[f"tau|{d}"]
        for j, g in enumerate(DOT):
            ok = not np.isnan(x[:, j]).any()
            rows.append(dict(method=m, seed=s, day=d, gene=g, n=len(x), pos=float((x[:, j] >= tau[j]).mean()) if ok else np.nan, mean=float(x[:, j].mean()) if ok else np.nan))
A = pd.DataFrame(rows); A.to_csv(R + "positive_share_seeds.csv", index=False)
meas = A[A.method == "Measured"].pivot(index="gene", columns="day", values="pos").loc[DOT, DAYS]; mmean = A[A.method == "Measured"].pivot(index="gene", columns="day", values="mean").loc[DOT, DAYS]
def first_day(v, c): return next((d for d, x in zip(DAYS, v) if x >= c), 0)          # 0 = never reaches the cut-off on the six evaluated days
S = []; ORC = []
for m, s in pops[1:]:
    P = A[(A.method == m) & (A.seed == s)].pivot(index="gene", columns="day", values="pos").loc[DOT, DAYS]; Mn = A[(A.method == m) & (A.seed == s)].pivot(index="gene", columns="day", values="mean").loc[DOT, DAYS]
    for g in DOT:
        if P.loc[g].isna().any(): continue                                             # a gene enters only when the method outputs it on all six folds
        v = P.loc[g].values; t = meas.loc[g].values; rec = dict(method=m, seed=s, gene=g, err=np.abs(v - t).mean())
        for c in (0.05, 0.10, 0.20): rec[f"first_meas_{int(c*100)}"] = first_day(t, c); rec[f"first_gen_{int(c*100)}"] = first_day(v, c)
        rec["rho_pos"] = spearmanr(v, t)[0] if np.ptp(v) > 0 else np.nan              # rank agreement of the positive share over the six days
        rec["rho_mean"] = spearmanr(Mn.loc[g].values, mmean.loc[g].values)[0] if np.ptp(Mn.loc[g].values) > 0 else np.nan   # threshold-free: mean expression over the six days
        if m in GEN:                                                                   # searched oracle: one threshold per gene, same on six days, chosen on the measured shares themselves
            j = DOT.index(g); xs = [X(m, d, s)[:, j] for d in DAYS]; allv = np.concatenate(xs); cand = np.unique(np.r_[np.quantile(allv, np.linspace(0, 1, 401)), allv.max() + 1])
            E = np.array([[np.abs((x >= c).mean() - tt) for x, tt in zip(xs, t)] for c in cand]).mean(1); k = int(E.argmin()); vo = np.array([(x >= cand[k]).mean() for x in xs])
            rec["err_oracle"] = E[k]; rec["thr_oracle"] = cand[k]; rec["first_oracle_10"] = first_day(vo, 0.10)
        S.append(rec)
S = pd.DataFrame(S); S.to_csv(R + "positive_share_summary_seeds.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
late = [g for g in DOT if first_day(meas.loc[g].values, 0.10) > 3]; print("genes whose measured share first reaches 10% after day 3:", late)
common = [g for g in DOT if all(((S.method == m) & (S.gene == g)).any() for m in GEN)]; print("genes output by every method on all folds:", len(common), common)
def summ(df, tag):
    o = []
    for (m, s), q in df.groupby(["method", "seed"]):
        r = dict(method=m, seed=s, n_genes=len(q), err=q.err.mean(), err_oracle=q.err_oracle.mean() if "err_oracle" in q and q.err_oracle.notna().any() else np.nan, rho_pos=q.rho_pos.mean(), rho_mean=q.rho_mean.mean(), n_rho_undefined=int(q.rho_pos.isna().sum()))
        for c in (5, 10, 20):
            r[f"first_ok_{c}"] = int((q[f"first_meas_{c}"] == q[f"first_gen_{c}"]).sum()); ql = q[q[f"first_meas_{c}"] > 3]; r[f"late_ok_{c}"] = f"{int((ql[f'first_meas_{c}'] == ql[f'first_gen_{c}']).sum())}/{len(ql)}"
        r["first_ok_oracle_10"] = int((q.first_meas_10 == q.first_oracle_10).sum()) if m in GEN else np.nan
        o.append(r)
    o = pd.DataFrame(o); o["set"] = tag; return o
T = pd.concat([summ(S, "own genes"), summ(S[S.gene.isin(common)], "common genes")]); T.to_csv(R + "summary_by_seed.csv", index=False)
print(T[T.set == "own genes"].round(3).to_string(index=False)); print(T[T.set == "common genes"][["method", "seed", "n_genes", "err", "err_oracle", "rho_pos", "rho_mean", "first_ok_10", "late_ok_10"]].round(3).to_string(index=False))
# co-detection beyond the marginals: d = p_ab - p_a * p_b per pair and day; error |d_gen - d_meas|; reference "independent" = |d_meas|
C = []
for m, s in pops:
    for d in DAYS:
        x = X(m, d, s); P = x >= Z[f"tau|{d}"][None, :]; has = ~np.isnan(x).any(0)
        for a, b in itertools.combinations(range(nG), 2):
            if has[a] and has[b]: pa, pb, pab = P[:, a].mean(), P[:, b].mean(), (P[:, a] & P[:, b]).mean(); C.append(dict(method=m, seed=s, day=d, pair=DOT[a] + "+" + DOT[b], both=pab, excess=pab - pa * pb))
C = pd.DataFrame(C); C.to_csv(R + "codetection_seeds.csv", index=False); ref = C[C.method == "Measured"].set_index(["pair", "day"])
o = []
for (m, s), q in C[C.method != "Measured"].groupby(["method", "seed"]):
    q = q.set_index(["pair", "day"]); full = q.groupby(level=0).size(); keep = full[full == 6].index; q = q[q.index.get_level_values(0).isin(keep)]; r = ref.loc[q.index]
    o.append(dict(method=m, seed=s, n_pairs=len(keep), err_both=np.abs(q.both - r.both).mean(), err_excess=np.abs(q.excess - r.excess).mean(), err_excess_if_independent=np.abs(r.excess).mean(), r_excess=np.corrcoef(q.excess, r.excess)[0, 1]))
o = pd.DataFrame(o); o.to_csv(R + "codetection_summary.csv", index=False); print(o.round(3).to_string(index=False))
