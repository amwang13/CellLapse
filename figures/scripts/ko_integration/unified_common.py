# ko_integration/unified_common.py
"""Shared fold construction, features, read-outs and metrics for the unified METHODS protocol.

Everything that defines the protocol lives here so that the CPU harness (run_unified_methods.py)
and the GPU scripts (run_gears_unified.py, run_stack_purged.py) cannot drift apart.

Fold reconstruction replicates the archived runs bit-for-bit:
  K562  ko_large_split.json (817 train / 349 held-out), controls split once (seed 0), phi from
        ctrl_A, one RandomState(1) consumed in the published order (ctrl_A, ctrl_B, every training
        gene TWICE, then the held-out genes).  Gate: prereg349b r_mean_treatment / r_pca_linear.
  RPE1  pool = perturbations with >= 100 cells that phi covers (660), RandomState(1) consumed as
        ctrl_A then the pool in sorted order.  Gate: rpe1_replication.json phi/prior records.
"""
import json
import os
import time
from collections import defaultdict

import numpy as np

BASE = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"
PD = "/u/project/xyang123/amwang/project/BarbaraCell/perturbation-diffusion/data/processed"
RES = f"{BASE}/results/ko_integration"
CTRL = "non-targeting"
CAP = 200
COND_DIM = 32
SEED = 0
THR = 0.7                 # STRING high-confidence cutoff defining the purge graph
NPC = 128                 # PCA dimension of the STRING prior feature (task_t17 / run_metric_change)
NPC_ALT = 32              # the other archived STRING block dimension (extra_features 'string32')
MIN_PARTNERS = 5
COL = {"score": 0, "nscore": 1, "fscore": 2, "pscore": 3, "ascore": 4,
       "escore": 5, "dscore": 6, "tscore": 7}
PRIOR = 0.041
NO_COEX = ["nscore", "fscore", "pscore", "escore", "dscore", "tscore"]
RIDGE_ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]

PARTNERS = {"K562": "/u/scratch/a/amwang/gpuworker/partners_channels.json",
            "RPE1": "/u/scratch/a/amwang/partners_rpe1.json"}
SPLIT_SEED_BASE = {"K562": 3000, "RPE1": 3000}      # run_metric_change / External-track convention
GATE_SEED_BASE = {"K562": 1000, "RPE1": 2000}       # task_t17 / run_rpe1_replication (archived gates)
N_HELDOUT = {"K562": 250, "RPE1": 200}
N_REPS = 5

log = lambda *a: print(*a, flush=True)


def to_dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


def safe_pearson(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


# ----------------------------------------------------------------------------- folds
def load_fold(ds):
    import scanpy as sc
    from ko_integration import gene_features as gf
    t0 = time.time()
    if ds == "K562":
        split = json.load(open(f"{RES}/replogle_ko_large/ko_large_split.json"))
        a = sc.read_h5ad(f"{PD}/replogle_K562_essential.h5ad")
        a.obs["gene"] = a.obs["gene"].astype(str)
        if "gene_name" in a.var:
            a.var_names = a.var["gene_name"].astype(str).values
        a.var_names_make_unique()
        common = sorted(a.var_names)
        assert common == split["readout_genes"], "readout gene set drifted"
        must = split["panel_genes"]
    else:
        a = sc.read_h5ad(f"{PD}/replogle_rpe1.h5ad")
        a.obs["gene"] = a.obs["gene"].astype(str)
        a.var_names = [str(x) for x in a.var["gene_name"].values]
        a.var_names_make_unique()
        common = list(a.var_names)
        cnt = a.obs["gene"].value_counts().to_dict()
        must = sorted([g for g, n in cnt.items() if g != CTRL and n >= 100])
    log(f"  [{ds}] loaded {a.shape} ({time.time()-t0:.0f}s)")
    ctrl_all = a[a.obs["gene"].values == CTRL].copy()
    rs = np.random.RandomState(SEED)
    perm = rs.permutation(ctrl_all.n_obs)
    half = ctrl_all.n_obs // 2
    ctrl_A = ctrl_all[perm[:half]].copy()
    ctrl_B = ctrl_all[perm[half:]].copy()
    assert len(set(ctrl_A.obs_names) & set(ctrl_B.obs_names)) == 0
    phi = gf.coexpr_gene_embedding(ctrl_A, must_include=must, hvg_n=2000, dim=COND_DIM, seed=SEED)
    log(f"  [{ds}] phi for {len(phi)} genes ({time.time()-t0:.0f}s)")
    rng2 = np.random.RandomState(SEED + 1)

    def cap(sub):
        if sub.n_obs > CAP:
            sub = sub[rng2.choice(sub.n_obs, CAP, replace=False)].copy()
        return sub

    # reordering columns is only needed when `common` is sorted (K562); RPE1 keeps var order
    def gmean(sub):                       # float32 mean, exactly as the archived runs
        return to_dense(sub[:, common].X).mean(0)

    ctrl_A_mean = gmean(cap(ctrl_A))
    delta = {}
    fold = {"ds": ds, "common": common, "gidx": {g: i for i, g in enumerate(common)}, "phi": phi,
            "ctrl_A_mean": ctrl_A_mean.astype(np.float64), "n_ctrl_A": int(ctrl_A.n_obs), "n_ctrl_B": int(ctrl_B.n_obs)}
    if ds == "K562":
        ctrl_B_mean = gmean(cap(ctrl_B))
        train = [g for g in split["train_genes"] if g in phi]
        hu = [g for g in split["heldout_genes"] if g in phi]
        for g in train:
            delta[g] = (gmean(cap(a[a.obs["gene"].values == g].copy())) - ctrl_A_mean).astype(np.float64)
        _ = [cap(a[a.obs["gene"].values == g].copy()) for g in train]      # second pass keeps rng in step
        for g in hu:
            delta[g] = (gmean(cap(a[a.obs["gene"].values == g].copy())) - ctrl_A_mean).astype(np.float64)
        fold.update(train=train, hu=hu, ctrl_B_mean=ctrl_B_mean.astype(np.float64), pool=sorted(delta))
    else:
        pool = [g for g in must if g in phi]
        for g in pool:
            delta[g] = (gmean(cap(a[a.obs["gene"].values == g])) - ctrl_A_mean).astype(np.float64)
        rng3 = np.random.RandomState(SEED + 2)     # External-track convention: separate rng for the ctrl_B sample
        ctrl_B_mean = gmean(ctrl_B[rng3.choice(ctrl_B.n_obs, CAP, replace=False)].copy())
        fold.update(train=None, hu=None, pool=pool, ctrl_B_mean=ctrl_B_mean.astype(np.float64))
    fold["delta"] = delta
    # truth shift for the disjoint anchor: (m_g - ctrl_B) = (m_g - ctrl_A) + (ctrl_A - ctrl_B)
    fold["shift_B"] = (fold["ctrl_A_mean"] - fold["ctrl_B_mean"]).astype(np.float64)
    log(f"  [{ds}] {len(delta)} deltas on the ctrl_A anchor ({time.time()-t0:.0f}s)")
    del a, ctrl_all, ctrl_A, ctrl_B
    return fold


# ----------------------------------------------------------------------------- STRING prior
def combine(vals, chans):
    keep = 1.0
    for c in chans:
        sp = (vals[COL[c]] - PRIOR) / (1.0 - PRIOR)
        if sp > 0:
            keep *= (1.0 - sp)
    comb = 1.0 - keep
    return comb + PRIOR * (1.0 - comb)


def string_features(part, pool, common, gidx):
    """pool x readout matrix of recombined no-co-expression STRING scores, plus the purge graph."""
    pix = {g: i for i, g in enumerate(pool)}
    M = np.zeros((len(pool), len(common)), dtype=np.float32)
    ninr = {}
    adj = defaultdict(set)
    for g in pool:
        n = 0
        for p, v in part.get(g, {}).items():
            j = gidx.get(p)
            if j is not None:
                s = combine(v, NO_COEX)
                if s > PRIOR:
                    M[pix[g], j] = s
                    n += 1
            if p in pix and p != g and v[COL["score"]] >= THR:
                adj[g].add(p)
                adj[p].add(g)
        ninr[g] = n
    return M, ninr, adj, pix


def purge(T, H, adj):
    nb = set()
    for g in H:
        nb |= adj[g]
    return [g for g in T if g not in nb]


def leak_fraction(T, H, adj):
    Ts = set(T)
    return sum(1 for g in H if adj[g] & Ts) / max(1, len(H))


# ----------------------------------------------------------------------------- read-outs
def fit_ridge(X, Y, alphas=RIDGE_ALPHAS):
    """Standardised ridge with intercept; alpha by closed-form leave-one-out on the training genes.
    Identical to task_t17 / run_metric_change / task_t09."""
    Xm = X.mean(0); Xs = X.std(0) + 1e-8
    Xd = np.hstack([(X - Xm) / Xs, np.ones((len(X), 1))])
    G = Xd.T @ Xd
    best = (-np.inf, None, None)
    for alpha in alphas:
        reg = alpha * np.eye(G.shape[0]); reg[-1, -1] = 0.0
        Gi = np.linalg.solve(G + reg, np.eye(G.shape[0]))
        W = Gi @ (Xd.T @ Y)
        hii = np.clip(np.einsum("ij,jk,ik->i", Xd, Gi, Xd), 0, 1 - 1e-9)
        s = -float(np.mean(((Y - Xd @ W) / (1.0 - hii)[:, None]) ** 2))
        if s > best[0]:
            best = (s, alpha, W)
    _, alpha, W = best
    return (lambda Xq: np.hstack([(Xq - Xm) / Xs, np.ones((len(Xq), 1))]) @ W), alpha


def pca_linear_k30(Ptr, Ytr):
    """The published comparator: PCA(<=30) of centred phi, then least squares. Validation gate."""
    Pm = Ptr.mean(0); Pc = Ptr - Pm
    _, _, Vt = np.linalg.svd(Pc, full_matrices=False)
    comp = Vt[:min(30, Vt.shape[0])]
    W, *_ = np.linalg.lstsq(np.hstack([Pc @ comp.T, np.ones((len(Pc), 1))]), Ytr, rcond=None)
    return lambda Pq: np.hstack([(Pq - Pm) @ comp.T, np.ones((len(Pq), 1))]) @ W


def pca_basis_fit(Xraw_train, npc):
    mu = Xraw_train.mean(0)
    _, _, Vt = np.linalg.svd(Xraw_train - mu, full_matrices=False)
    B = Vt[:npc]
    return lambda Xq: ((Xq - mu) @ B.T).astype(np.float64)


def slim_fit(Ytr_delta, Ptr, K=10, lam=0.1):
    """SLIM (Rasmussen lab, bioRxiv 2026.08.07.743481): Y = G W P^T + b, closed-form ridge.
    Ytr_delta: (n_train, n_genes) deltas; b = train mean (SLIM default bias_method='train_mean');
    G = PCA scores of the genes (n_genes x K) computed on the centred (genes x perts) matrix
    exactly as slim.basis.pca_basis; W = (G'G + lam I)^-1 G' Yc P (P'P + lam I)^-1."""
    from sklearn.decomposition import PCA
    b = Ytr_delta.mean(0)                                 # (n_genes,)
    Yc = (Ytr_delta - b).T                                # genes x perts
    n_comp = min(K, Yc.shape[1] - 1)
    G = PCA(n_components=n_comp).fit_transform(Yc)        # genes x K  (sklearn centres rows... see note)
    Kd, D = G.shape[1], Ptr.shape[1]
    Z = np.linalg.solve(G.T @ G + lam * np.eye(Kd), G.T @ Yc)        # K x perts
    W = np.linalg.solve(Ptr.T @ Ptr + lam * np.eye(D), (Z @ Ptr).T).T  # K x D
    return lambda Pq: (G @ W @ Pq.T).T + b                 # (n_query, n_genes)


# ----------------------------------------------------------------------------- GO features
def go_membership(gene2go, pool, min_genes=2):
    terms = defaultdict(int)
    for g in pool:
        for t in gene2go.get(g, ()):
            terms[t] += 1
    tl = sorted(t for t, n in terms.items() if n >= min_genes)
    tix = {t: i for i, t in enumerate(tl)}
    M = np.zeros((len(pool), len(tl)), dtype=np.float32)
    cov = 0
    for i, g in enumerate(pool):
        ts = [tix[t] for t in gene2go.get(g, ()) if t in tix]
        if ts:
            M[i, ts] = 1.0; cov += 1
    return M, tl, cov


def spectral_embedding(M, dim, seed=0):
    """Ahlmann-Eltze style: spectral embedding of the pathway-membership matrix (cosine affinity
    between genes, normalised Laplacian eigenvectors). Transductive over the pool; uses no response."""
    from sklearn.manifold import SpectralEmbedding
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    A = np.clip(Mn @ Mn.T, 0, None)
    np.fill_diagonal(A, 1.0)
    se = SpectralEmbedding(n_components=dim, affinity="precomputed", random_state=seed)
    return se.fit_transform(A).astype(np.float64)


def gears_graph_features(csv_path, pool):
    """Rows of the GO co-annotation similarity graph GEARS consumes (go_essential_all.csv:
    source,target,importance), one row per pool gene over every target gene in the file."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    df = df[df["source"].isin(set(pool))]
    targets = sorted(df["target"].unique())
    tix = {t: i for i, t in enumerate(targets)}
    pix = {g: i for i, g in enumerate(pool)}
    M = np.zeros((len(pool), len(targets)), dtype=np.float32)
    M[df["source"].map(pix).values, df["target"].map(tix).values] = df["importance"].values
    cov = int((M.sum(1) > 0).sum())
    return M, targets, cov


# ----------------------------------------------------------------------------- metrics
def score_block(P, H, delta, shared, gidx, common_idx=None, truth_shift=None):
    """P: (|H|, n_readout) predictions (anchor already applied); delta[g] full-readout targets.
    common_idx: readout column indices into the full delta vectors (None = full readout).
    Returns dict metric -> np.array over H.  Target transcript excluded per gene for the per-gene
    metrics; one shared coordinate system (every held-out gene's own transcript dropped) for the
    retrieval metrics."""
    if common_idx is None:
        common_idx = np.arange(len(next(iter(delta.values()))))
    n = len(H)
    Y = np.array([delta[g][common_idx] for g in H])          # |H| x readout, ctrl_A anchor
    if truth_shift is not None:                              # disjoint anchor: truth on ctrl_B
        Y = Y + truth_shift[common_idx][None, :]
    sh = shared[common_idx]
    pos = {}
    for j, g in enumerate(H):
        if g in gidx:
            w = np.where(common_idx == gidx[g])[0]
            if len(w):
                pos[j] = int(w[0])
    skill = np.full(n, np.nan); raw = np.full(n, np.nan); res = np.full(n, np.nan)
    for j in range(n):
        k = np.ones(Y.shape[1], bool)
        if j in pos:
            k[pos[j]] = False
        p, y = P[j][k], Y[j][k]
        sse_m = float(np.sum((p - y) ** 2)); sse_0 = float(np.sum((sh[k] - y) ** 2))
        skill[j] = 1.0 - sse_m / sse_0 if sse_0 > 0 else np.nan
        raw[j] = safe_pearson(p, y)
        res[j] = safe_pearson(p - sh[k], y - sh[k]) if truth_shift is None else np.nan
    keep = np.ones(Y.shape[1], bool)
    for j in pos.values():
        keep[j] = False
    Pr = P[:, keep]; Yr = Y[:, keep]
    Pn = Pr / (np.linalg.norm(Pr, axis=1, keepdims=True) + 1e-12)
    Yn = Yr / (np.linalg.norm(Yr, axis=1, keepdims=True) + 1e-12)
    D = 1.0 - Pn @ Yn.T
    rk = 1 + (D < D[np.arange(n), np.arange(n)][:, None]).sum(1)
    normrank = 1.0 - (rk - 1) / max(1, n - 1)
    top10 = (rk <= 10).astype(float)
    return {"skill_score": skill, "raw_pearson": raw, "res_pearson": res,
            "normrank_cosine": normrank, "top10_cosine": top10}
