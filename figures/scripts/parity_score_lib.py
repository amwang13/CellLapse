# parity_score_lib.py -- PARITY track scorer pieces (CPU). Uses the mechanism track's skill / safe_pearson /
# paired / boot_mean / fit_linear (exec'd verbatim by parity_lib.mech_context) and unified_common's
# fit_ridge / pca_basis_fit (the archived comparator code).
import json
import numpy as np

KEYS = ["skill_A", "skill_B", "r_A", "r_B", "res"]          # A = shared_ctrlA, B = disjoint_A_B, res = anchor-free
ANCH = {"skill_A": "shared_ctrlA", "r_A": "shared_ctrlA", "skill_B": "disjoint_A_B", "r_B": "disjoint_A_B",
        "res": "anchor_free"}
MET = {"skill_A": "skill_score", "skill_B": "skill_score", "r_A": "raw_pearson", "r_B": "raw_pearson",
       "res": "res_pearson"}


def own_idx(genes, gidx):
    return np.array([gidx.get(g, -1) for g in genes])


def metrics(ns, P, YA, YB, s, kidx):
    """per-gene scores of delta predictions P (ctrl_A anchor) against truth on ctrl_A (YA) and ctrl_B (YB);
    target transcript excluded; skill denominator = SSE of the mean-treatment constant s (mech convention)."""
    sk, sp = ns["skill"], ns["safe_pearson"]
    out = {k: np.full(len(P), np.nan) for k in KEYS}
    for j in range(len(P)):
        k = np.ones(P.shape[1], bool)
        if kidx[j] >= 0:
            k[kidx[j]] = False
        p, sh = P[j][k], s[k]
        for an, Y in (("A", YA), ("B", YB)):
            y = Y[j][k]
            out["skill_" + an][j] = sk(p, y, sh); out["r_" + an][j] = sp(p, y)
        out["res"][j] = sp(p - sh, YA[j][k] - sh)
    return out


def lam_fit(Ppred, Y, s, kidx):
    """S1 scalar: least squares of (truth - s) on (pred - s) over training genes, target transcript excluded."""
    D = Ppred - s; E = Y - s
    r = np.arange(len(D)); m = kidx >= 0
    D[r[m], kidx[m]] = 0.0; E[r[m], kidx[m]] = 0.0
    return float((D * E).sum() / (D * D).sum())


def oof(fit, n, Y):
    """5-fold out-of-fold predictions on the training genes; folds exactly as mech_pipeline_calib.
    Also returns, per training gene, the mean response of the genes its fold model was fitted on."""
    perm = np.random.RandomState(0).permutation(n); out = np.zeros_like(Y); sf = np.zeros_like(Y)
    for f in range(5):
        te = perm[f::5]; trn = np.setdiff1d(perm, te)
        out[te] = fit(trn)(te); sf[te] = Y[trn].mean(0)
    return out, sf


def oof_lams(fit, n, Y, s, kidx):
    """(lam_fullmean, lam_foldmean). fullmean = the Phase-1 / --train-calib convention: deviations taken from
    the mean of ALL training genes (which contains the left-out gene; a predictor with no signal then gets
    lam -> -(k-1) = -4). foldmean = deviations from the mean of the fold's own training genes (no leak)."""
    P, sf = oof(fit, n, Y)
    return lam_fit(P, Y, s, kidx), lam_fit(P, Y, sf, kidx)


class Comparators:
    """Fit functions over a universe U = T + H (rows 0..nT-1 are training genes). Each fit(tr) takes
    training-row indices and returns predict(rows) -> (len(rows), G) deltas on the ctrl_A anchor."""

    def __init__(self, ns, uc, Y, PHI, X64, MS, cov):
        self.ns, self.uc, self.Y, self.PHI, self.X64, self.MS, self.cov = ns, uc, Y, PHI, X64, MS, cov
        self.info = {}

    def lin(self, F):
        def fit(tr):
            f = self.ns["fit_linear"](F[tr], self.Y[tr])
            return lambda q: np.array([f(x) for x in F[q]])
        return fit

    def ridge(self, F, name):
        def fit(tr):
            f, a = self.uc.fit_ridge(F[tr], self.Y[tr])
            if len(tr) == len(self.Y):
                self.info[name + "_alpha"] = a
            return lambda q: f(F[q])
        return fit

    def prior(self, npc, name):
        def fit(tr):
            trc = tr[self.cov[tr]]; k = npc
            if len(tr) == len(self.Y):
                self.info[name + "_n_cov_train"] = int(len(trc))
            else:                                    # inside OOF folds only: keep the fold computable
                k = min(npc, len(trc) - 1)
                if k < npc:
                    self.info[name + "_oof_npc_reduced"] = int(k)
            proj = self.uc.pca_basis_fit(self.MS[trc], k)
            f, a = self.uc.fit_ridge(proj(self.MS[tr]), self.Y[tr])
            if len(tr) == len(self.Y):
                self.info[name + "_alpha"] = a
            return lambda q: f(proj(self.MS[q]))
        return fit

    def computable(self, npc):                        # archived rule (unified_methods_lib.fit_all)
        return int(self.cov[:len(self.Y)].sum()) >= npc + 10


def forms(ns, preds, lams, s, YA, YB, kidx):
    """preds: list (one per seed) of (|H|, G) deltas; lams: matching scalars.
    -> {'i': uncalibrated, 'ii': calibrated per seed, 'iii': calibrated prediction-level ensemble}; forms i/ii
    are seed-averaged at the score level; per-seed values kept under 'seeds'."""
    per = {"i": [metrics(ns, P, YA, YB, s, kidx) for P in preds],
           "ii": [metrics(ns, s + l * (P - s), YA, YB, s, kidx) for P, l in zip(preds, lams)]}
    out = {f: {k: np.mean([m[k] for m in per[f]], axis=0) for k in KEYS} for f in per}
    ens = np.mean(preds, axis=0); lam_e = float(np.mean(lams))
    out["iii"] = metrics(ns, s + lam_e * (ens - s), YA, YB, s, kidx)
    out["seeds"] = per; out["lam"] = list(map(float, lams)); out["lam_ens"] = lam_e
    return out


def score_records(ns, base, method, F, seeds):
    recs = []
    for form in ("i", "ii", "iii"):
        for k in KEYS:
            b = ns["boot_mean"](F[form][k]) if np.isfinite(F[form][k]).any() else None
            if b is None:
                continue
            recs.append({**base, "kind": "score", "method": method, "form": form, "anchor": ANCH[k], "metric": MET[k],
                         "seed": "ensemble" if form == "iii" else "mean", "value": b["mean"], "ci_lo": b["ci95"][0],
                         "ci_hi": b["ci95"][1], "n_genes": b["n"], "n_seeds": len(seeds),
                         "lam": F["lam_ens"] if form == "iii" else (None if form == "i" else F["lam"])})
    for form in ("i", "ii"):
        for sd, m in zip(seeds, F["seeds"][form]):
            for k in KEYS:
                if np.isfinite(m[k]).any():
                    recs.append({**base, "kind": "score_seed", "method": method, "form": form, "anchor": ANCH[k],
                                 "metric": MET[k], "seed": sd, "value": float(np.nanmean(m[k])), "ci_lo": None,
                                 "ci_hi": None, "n_genes": int(np.isfinite(m[k]).sum()), "n_seeds": 1})
    return recs


def contrast_records(ns, base, name, tag, FL, FR, extra=None, which=("i", "ii", "iii")):
    recs = []
    for form in which:
        for k in KEYS:
            x, y = FL[form][k], FR[form][k]
            if not (np.isfinite(x) & np.isfinite(y)).any():
                continue
            p = ns["paired"]([{"x": a, "y": b} for a, b in zip(x, y)], "x", "y")
            recs.append({**base, "kind": "contrast", "contrast": tag, "method": name, "form": form, "anchor": ANCH[k],
                         "metric": MET[k], "seed": "ensemble" if form == "iii" else "mean", "value": p["mean_diff"],
                         "ci_lo": p["ci95"][0], "ci_hi": p["ci95"][1], "n_genes": p["n"], "wins": p["wins"],
                         "sign_p": p["sign_p"], "ci_half_width": (p["ci95"][1] - p["ci95"][0]) / 2,
                         "lam_lhs": None if form == "i" else FL["lam"], "lam_rhs": None if form == "i" else FR["lam"],
                         **(extra or {})})
    return recs


def fstat(A, B):
    """max |A - B| per block and the smallest |column correlation| (sign flips of a PC leave it at 1)."""
    d = np.abs(A - B)
    cc = [abs(float(np.corrcoef(A[:, j], B[:, j])[0, 1])) for j in range(A.shape[1])]
    return {"phi32_max_abs": float(d[:, :32].max()), "string_max_abs": float(d[:, 32:].max()),
            "phi32_min_abs_colcorr": min(cc[:32]), "string_min_abs_colcorr": min(cc[32:])}
