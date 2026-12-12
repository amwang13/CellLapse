# tr_score_lib.py -- TRANSFER track scorer pieces (CPU, no torch).
# skill / safe_pearson / paired / boot_mean / fit_linear are exec'd VERBATIM from mech_pipeline_calib.py (md5
# checked, as parity_lib does); per-gene metrics, lam_fit, out-of-fold lam, the comparator fits and the record
# builders are parity_score_lib's; fit_ridge / pca_basis_fit are unified_common's. Added here: forms2
# (calibration reference and skill reference may differ), the grouped out-of-fold lam for pooled lines, lam2.
import os, sys, json, hashlib, time
BASE = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"
sys.path.insert(0, BASE); sys.path.insert(0, "/u/scratch/a/amwang/parity")
import numpy as np, scipy.sparse as sp          # noqa: F401
from scipy.stats import pearsonr, binomtest
from ko_integration import unified_common as uc
import parity_score_lib as sl

TR = "/u/scratch/a/amwang/transfer"; PAR = "/u/scratch/a/amwang/parity"
OUT_NAME = os.environ.get("TR_OUT", "out"); ROOT = f"{TR}/{OUT_NAME}"; SMOKE = OUT_NAME != "out"   # out_smoke = code-path test only
LINES = ["k562", "rpe1", "jurkat", "hepg2"]
MECH, MECH_MD5 = f"{PAR}/mech_pipeline_calib.py", "d5cb3d5ec617c6c58d5474a4b199e763"
t0 = time.time()
log = lambda *a: print(f"[{time.strftime('%H:%M:%S')} +{time.time()-t0:6.0f}s]", *a, flush=True)


def mech_ns():
    src = open(MECH).read()
    assert hashlib.md5(src.encode()).hexdigest() == MECH_MD5, "mech_pipeline_calib.py drifted"
    ns = {"np": np, "pearsonr": pearsonr, "binomtest": binomtest}
    a, b = src.index("def safe_pearson"), src.index("# ============================================================ 1. data")
    c, d = src.index("def fit_linear"), src.index("def probe(")
    exec(compile(src[a:b], "mech_scorer_helpers", "exec"), ns); exec(compile(src[c:d], "mech_fit_linear", "exec"), ns)
    return ns


class Line:                                     # tr_lib.Line without torch / cells
    def __init__(self, ds):
        z = np.load(f"{TR}/cache/{ds}/meta.npz", allow_pickle=True)
        self.ds = ds
        self.common, self.pool = [str(g) for g in z["common"]], [str(g) for g in z["pool"]]
        self.train0, self.hu0 = [str(g) for g in z["train0"]], [str(g) for g in z["hu0"]]
        self.gidx = {g: i for i, g in enumerate(self.common)}; self.pix = {g: i for i, g in enumerate(self.pool)}
        for k in ("phi32", "phi64_rep0", "ctrl_A_mean", "ctrl_B_mean", "gene_mean", "M", "ninr"):
            setattr(self, k, z[k])

    def delta(self, genes, cols=None, anchor="A"):
        c = self.ctrl_A_mean if anchor == "A" else self.ctrl_B_mean
        D = self.gene_mean[[self.pix[g] for g in genes]] - c
        return D if cols is None else D[:, cols]


def intersection(lines):
    s = set(lines[0].common)
    for L in lines[1:]:
        s &= set(L.common)
    common = sorted(s)
    return common, {L.ds: np.array([L.gidx[g] for g in common]) for L in lines}


def lam2(P, m, Y, s, kidx):
    """least squares of (truth - s) on (pred - m), target transcript excluded (m, s: vectors or row-matrices)."""
    D = P - m; E = Y - s
    r = np.arange(len(D)); k = kidx >= 0
    D[r[k], kidx[k]] = 0.0; E[r[k], kidx[k]] = 0.0
    return float((D * E).sum() / (D * D).sum())


def forms2(ns, preds, lams, m_cal, s_cal, s_ref, YA, YB, kidx):
    """parity_score_lib.forms with the calibration map  s_cal + lam * (P - m_cal)  and the skill / residual
    reference s_ref kept separate. preds: list (one per seed) of (genes, G) deltas on the ctrl_A anchor;
    m_cal: one centre per seed (or a single vector). With m_cal = s_cal = s_ref this is parity's forms()."""
    ms = m_cal if isinstance(m_cal, list) else [m_cal] * len(preds)
    per = {"i": [sl.metrics(ns, P, YA, YB, s_ref, kidx) for P in preds],
           "ii": [sl.metrics(ns, s_cal + l * (P - m), YA, YB, s_ref, kidx) for P, l, m in zip(preds, lams, ms)]}
    out = {f: {k: np.mean([x[k] for x in per[f]], axis=0) for k in sl.KEYS} for f in per}
    lam_e = float(np.mean(lams))
    out["iii"] = sl.metrics(ns, s_cal + lam_e * (np.mean(preds, axis=0) - np.mean(ms, axis=0)), YA, YB, s_ref, kidx)
    out["seeds"] = per; out["lam"] = list(map(float, lams)); out["lam_ens"] = lam_e
    return out


def mask_forms(F, keep):
    """NaN the per-gene scores of genes a method cannot predict (paired() drops non-finite pairs)."""
    for f in ("i", "ii", "iii"):
        for k in sl.KEYS:
            F[f][k] = np.where(keep, F[f][k], np.nan)
    for f in ("i", "ii"):
        for m in F["seeds"][f]:
            for k in sl.KEYS:
                m[k] = np.where(keep, m[k], np.nan)
    return F


def grouped_oof_lam(fit, groups, Y, kidx, nfold=5):
    """Out-of-fold lam, fold-mean variant (amendment v1.3), folds over GROUPS (gene names): a gene perturbed in
    several source lines is never in the fitting and the predicted fold at once."""
    ug = sorted(set(groups)); perm = np.random.RandomState(0).permutation(len(ug))
    fold = {ug[j]: i % nfold for i, j in enumerate(perm)}; f = np.array([fold[g] for g in groups])
    P = np.zeros_like(Y); S = np.zeros_like(Y)
    for i in range(nfold):
        te = np.where(f == i)[0]; trn = np.where(f != i)[0]
        P[te] = fit(trn)(te); S[te] = Y[trn].mean(0)
    return lam2(P, S, Y, S, kidx)


def ridge_fit(X, Y):
    def fit(tr):
        f, _ = uc.fit_ridge(X[tr], Y[tr])
        return lambda q: f(X[q])
    return fit


def recs_for(ns, base, method, F, seeds, extra):
    return [{**r, **extra} for r in sl.score_records(ns, base, method, F, seeds)]


def con_for(ns, base, tag, L, R, FL, FR, extra):
    return [{**r, **extra} for r in sl.contrast_records(ns, base, f"{L} - {R}", tag, FL, FR)]


# ------------------------------------------------------------------ leave-one-line-out helpers
SHOTS = (10, 50)


def grid_of(meta):          # "zs" = no fine-tuning; order = tie-break order (fewer steps / lower lr first)
    return ["zs"] + [f"lr{lr:g}_st{st}" for lr in meta["ft_lr"] for st in meta["ft_steps"]]


class Ctx:
    def __init__(self):
        self.L = {d: Line(d) for d in LINES}
        self.common, self.cols = intersection([self.L[d] for d in LINES]); self.G = len(self.common)
        self.cix = {g: i for i, g in enumerate(self.common)}
        self.H_all = set(g for d in LINES for g in self.L[d].hu0)

    def D(self, d, genes, anchor="A"):
        return self.L[d].delta(genes, self.cols[d], anchor)

    def kid(self, genes):
        return np.array([self.cix.get(g, -1) for g in genes])

    def cA(self, d):
        return self.L[d].ctrl_A_mean[self.cols[d]]


def shot_cal(P_sh, Y_sh, k_sh, keep=None):
    """Few-shot calibration, identical for every method: pred_cal = s_k + lam * (pred - m_k), with m_k the
    method's own mean prediction over the shots and lam by least squares on the shots. -> (lam, m_k)."""
    if keep is not None:
        P_sh, Y_sh, k_sh = P_sh[keep], Y_sh[keep], k_sh[keep]
    m = P_sh.mean(0)
    return lam2(P_sh, m, Y_sh, Y_sh.mean(0), k_sh), m


def fewshot_preds(z, p, k, name, cA):
    """(eval predictions, shot predictions) as deltas on the ctrl_A anchor for one grid point of one model file."""
    if name == "zs":
        return z[f"{p}_PM_eval_zs"].astype(np.float64) - cA, z[f"{p}_PM_shots_zs"][:k].astype(np.float64) - cA
    return z[f"{p}_PM_eval_k{k}_{name}"].astype(np.float64) - cA, z[f"{p}_PM_shots_k{k}_{name}"].astype(np.float64) - cA
