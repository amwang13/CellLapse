# igen_common.py -- shared fold set-up for the capability-1 generator comparison (prereg section 20; interp_gen_methods.md).
# Everything here mirrors the R1 scorer (interp_score2.py): same gene set, same fixed permutation, same scoring space.
import os, sys, json, numpy as np, pandas as pd, scipy.sparse as sp_
sys.path.insert(0, "/u/scratch/a/amwang/interp2/code"); import interp_common as ic
W = "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen"
SQW = "/u/scratch/a/amwang/interp_gen_sq"            # Squidiff run directories (checkpoints are large; scratch)
SEEDS = [42, 43, 44]; NSTART = 6000; SQ_N = 2000; SQ_G = int(os.environ.get("SQ_G", "500"))
FOLDS = [("ie", h) for h in ic.interior("ie")] + [("vasc", h) for h in ic.interior("vasc")]
class Fold:
    def __init__(s, DS, HOLD, counts=True):
        D = ic.DATASETS[DS]; s.DS, s.HOLD, s.DAYS, s.TMAX = DS, HOLD, D["days"], D["tmax"]; C_ = ic.cache(DS)
        obs = pd.read_csv(f"{C_}/obs.csv", index_col=0); s.day = obs["day"].values.astype(int); s.lab_all = obs[D["cluster_col"]].astype(str).values
        genes_all = json.load(open(f"{C_}/genes.json")); s.gsel = ic.fold_genes(DS, HOLD); s.genes = [genes_all[i] for i in s.gsel]; s.G = len(s.genes)
        rs_ = np.random.RandomState(1234); s.perm = {d: rs_.permutation(np.where(s.day == d)[0]) for d in s.DAYS}      # same stream as R1
        s.train_days = [d for d in s.DAYS if d != HOLD]; s.lo = max(d for d in s.train_days if d < HOLD); s.hi = min(d for d in s.train_days if d > HOLD)
        s.w = (HOLD - s.lo) / (s.hi - s.lo); s.near = sorted(s.train_days, key=lambda d: (abs(d - HOLD), d))[0]; s.first, s.last = s.DAYS[0], s.DAYS[-1]
        s.train_idx = np.where(s.day != HOLD)[0]
        if counts:
            X = sp_.load_npz(f"{C_}/counts_csr.npz"); s.Xg = X[:, s.gsel].tocsr().astype(np.float64); del X
    def sspace(s, idx):                                  # measured cells -> scoring space (CP10K over the decoded genes, log1p), sparse
        sub = s.Xg[idx]; t = np.asarray(sub.sum(1)).ravel(); sub = sp_.diags(np.where(t > 0, 1e4 / np.maximum(t, 1e-12), 0.0)) @ sub
        sub = sub.tocsr(); sub.data = np.log1p(sub.data); return sub
    def start_idx(s, d=None, n=NSTART): return np.sort(s.perm[s.lo if d is None else d][-n:])
def sqdir(DS, HOLD, g=None): return f"{SQW}/g{SQ_G if g is None else g}/{DS}_hold{HOLD}"
