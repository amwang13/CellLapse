# sq_turf_B.py -- registry 99.3/99.5, part B: Squidiff's own iPSC task (Cuomo 2020), train days 0 and 3, generated days 1 and 2.
# Truth = log1p(CP10k) of measured test cells (unrounded Salmon counts, CP10k over all genes) on the 203 genes; start = measured day-0 training mean.
# StackOT counts -> log1p(CP10k over all its read-out genes) -> the 203 genes. Metrics of 99.1 + zero-fraction error + variance ratio.
import os, json, glob, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import r2_score
D = "/u/scratch/a/amwang/squidiff_turf/cuomo"; OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS"
T = np.load(f"{D}/truth.npz"); G = list(T["genes"]); start = T["day0"].mean(0).astype(np.float64)
_tr = np.concatenate([T["day0"].ravel(), T["day3"].ravel()]); TAU = float(_tr[_tr > 0].min())      # detection threshold: smallest non-zero value among training-day cells (as in the main analysis)
def metrics(Y, d):
    t = T[f"day{d}"].astype(np.float64); p = Y.mean(0).astype(np.float64); tm = t.mean(0); dp, dt = p - start, tm - start
    return {"pearson_mean": float(np.corrcoef(p, tm)[0, 1]), "r2_mean_squidiff_order": float(r2_score(p, tm)), "r2_mean": float(r2_score(tm, p)),
            "pearson_delta": float(np.corrcoef(dp, dt)[0, 1]), "r2_delta": float(r2_score(dt, dp)), "r2_delta_squidiff_order": float(r2_score(dp, dt)),
            "opposite_sign_fraction": float(np.count_nonzero(((dp > 0) & (dt < 0)) | ((dp < 0) & (dt > 0))) / dp.size),
            "zero_fraction_error": float(np.abs((Y < TAU).mean(0) - (t < TAU).mean(0)).mean()), "zero_fraction_error_exact0": float(np.abs((Y <= 0).mean(0) - (t <= 0).mean(0)).mean()), "variance_ratio": float(Y.var(0).sum() / t.var(0).sum()), "n_cells": int(len(Y))}
rows = []
for sd in (42, 43, 44):
    f = f"{D}/sq/seed{sd}/gen.npz"
    if os.path.exists(f):
        z = np.load(f)
        for d in (1, 2):
            for tag, name in (("nonoise", "Squidiff"), ("default_noise", "Squidiff_default_noise")):
                rows.append({"method": name, "seed": sd, "day": d, **metrics(z[f"day{d}_{tag}"], d)})
    for d in (1, 2):
        f = f"{D}/scgen/seed{sd}/gen_hold{d}.npz"
        if os.path.exists(f): rows.append({"method": "scGen", "seed": sd, "day": d, **metrics(np.load(f)["path_firstlast"], d)})
        f = f"{D}/stackot/seed{sd}/gen_day{d}.npz"
        if os.path.exists(f):
            X = sp.load_npz(f).tocsr().astype(np.float64); gm = json.load(open(f.replace(".npz", "_meta.json"))); genes = list(gm["genes"]); assert X.shape[1] == len(genes)
            lib = np.asarray(X.sum(1)).ravel(); X = sp.diags(1e4 / np.maximum(lib, 1)) @ X; X.data = np.log1p(X.data)
            idx = [genes.index(g) for g in G]; rows.append({"method": "StackOT", "seed": sd, "day": d, **metrics(np.asarray(X[:, idx].todense()), d)})
for d in (1, 2):                                                    # sanity baselines: straight line between measured day-0 and day-3 training means; nearest day
    lin = start + d / 3 * (T["day3"].mean(0) - start); r_ = metrics(np.tile(lin, (2, 1)), d); r_["zero_fraction_error"] = r_["zero_fraction_error_exact0"] = r_["variance_ratio"] = float("nan"); rows.append({"method": "Linear interpolation", "seed": -1, "day": d, **r_})
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/sq_turf_B_rows.csv", index=False)
print(df.groupby(["method", "day"])[["pearson_mean", "r2_mean", "r2_delta", "opposite_sign_fraction", "zero_fraction_error", "variance_ratio"]].mean().round(3).to_string())
