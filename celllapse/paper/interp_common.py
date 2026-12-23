# interp_common.py -- shared constants of the capability-1 (temporal interpolation) track, pre-registration v2.0 section 1.
import os, json, numpy as np
# Set CELLLAPSE_WORK to the directory that holds cache/, runs/ and scores/ (written by this code),
# and CELLLAPSE_DATA to the directory that holds the prepared AnnData inputs. Both default to
# ./work and ./data under the current working directory.
R = os.environ.get("CELLLAPSE_WORK", "./work")
B = os.environ.get("CELLLAPSE_DATA", "./data")
PIPE_MD5 = "1d38dbc85d1a0b66d19dae3936f8f05d"                       # delivered stack_pipeline.py (artifact 263415d6), DECODE_CLAMP = 200
GRID = [2000, 4000, 6000, 10000, 20000, 40000]   # registered SDE step grid
A_STEPS, S_STEPS = 40000, 40000                  # adapter+decoder budget (formal, as in the earlier round); SDE run length = top of the grid
SEEDS = [42, 43, 44]
DATASETS = {
    "vasc": {"days": [0, 3, 4, 5, 6, 7, 14, 21], "tmax": 21.0, "cluster_col": "annot_celltype", "emb": "emb_modeC.npy"},
    "ie":   {"days": [0, 3, 6, 8, 10, 13, 18, 24, 30, 36], "tmax": 36.0, "cluster_col": "seurat_clusters", "emb": "emb_modeC.npy"},
}
def cache(ds): return f"{R}/cache/{ds}"
def interior(ds): return DATASETS[ds]["days"][1:-1]
def inner_day(ds, hold):
    """Registered rule: the interior training day nearest in time to the held-out day that is NOT adjacent to it in the
    measured-day sequence (so the inner gap does not merge with the outer gap); ties -> the earlier day."""
    days = DATASETS[ds]["days"]; i = days.index(hold); assert 0 < i < len(days) - 1
    adj = {days[i - 1], days[i + 1]}
    cand = [d for d in days[1:-1] if d != hold and d not in adj]
    if not cand: cand = [d for d in days[1:-1] if d != hold]
    return sorted(cand, key=lambda d: (abs(d - hold), d))[0]
def run_dir(ds, hold, inner, seed):
    tag = "outer" if inner < 0 else f"in{inner}"
    return f"{R}/runs/{ds}{os.environ.get('I2_TAG', '')}/hold{hold}_{tag}_seed{seed}"
def score_dir(): return f"{R}/scores{os.environ.get('I2_TAG', '')}{os.environ.get('IS_SCORE_TAG', '')}"
def fold_genes(ds, hold):
    """Genes detected in >= 1% of the cells of the OUTER training days (all days except the held-out day)."""
    D = DATASETS[ds]; st = np.load(f"{cache(ds)}/day_stats.npz"); assert list(st["days"]) == D["days"]
    k = [D["days"].index(d) for d in D["days"] if d != hold]; n = st["n"][k].astype(float)
    det = (st["det"][k] * n[:, None]).sum(0) / n.sum()
    return np.where(det >= 0.01)[0]
