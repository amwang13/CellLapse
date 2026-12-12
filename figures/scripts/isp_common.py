# isp_common.py -- sparse-anchor regime of capability 1 (prereg 27.2; interp_sparse_methods.md). Shared set-up.
# Each generated day h is handled as a "virtual fold": measured-day list = anchors + [h], training days = anchors.
# Cells of generated days enter nothing except the evaluation targets. Counts of generated-day cells are printed by leak().
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import igen_common as g
ic = g.ic
A272 = {"vasc": [0, 6, 14, 21], "ie": [0, 13, 24, 36]}                       # anchors of prereg 27.2 (design E2 of prereg 38.2)
FULL = {"vasc": [0, 3, 4, 5, 6, 7, 14, 21], "ie": [0, 3, 6, 8, 10, 13, 18, 24, 30, 36]}
TMAX = {"vasc": 21.0, "ie": 36.0}
for _k in FULL: assert ic.DATASETS[_k]["days"] == FULL[_k] and ic.DATASETS[_k]["tmax"] == TMAX[_k], ("day list differs from prereg 27.2", _k)
# ---- designs of the shape evaluation (prereg 38.2; interp_shape_methods.md 1). ISP_DESIGN unset = the 27.2 design, exactly as before.
# ---- designs of prereg 49.2 (EX2: by rule, half of the time points) and of the sampling-density series (b3: first, last and the measured day nearest the midpoint; ties -> earlier)
DESIGN = os.environ.get("ISP_DESIGN", ""); assert DESIGN in ("", "e0", "exf", "exb", "ex2f", "ex2b", "b3"), DESIGN
_HALF = {k: -(-len(v) // 2) for k, v in FULL.items()}     # ceil(T / 2)
def _mid(v): m = (v[0] + v[-1]) / 2; return sorted(v[1:-1], key=lambda d: (abs(d - m), d))[0]
ANCHORS = {"": A272, "e0": {k: [v[0], v[-1]] for k, v in FULL.items()}, "exf": {k: v[:-2] for k, v in FULL.items()}, "exb": {k: v[2:] for k, v in FULL.items()},
           "ex2f": {k: v[:_HALF[k]] for k, v in FULL.items()}, "ex2b": {k: v[-_HALF[k]:] for k, v in FULL.items()}, "b3": {k: [v[0], _mid(v), v[-1]] for k, v in FULL.items()}}[DESIGN]
EXTRAP = DESIGN in ("exf", "exb", "ex2f", "ex2b")         # generated days lie outside the training range
WIN = {k: ((ANCHORS[k][0], ANCHORS[k][-1]) if EXTRAP else (FULL[k][0], FULL[k][-1])) for k in FULL}      # end days of the Mode C encoder windows of the embeddings in use
if EXTRAP:                                                # embeddings re-encoded with the TRAINING range's end days (ish_encode.py); own cache directory, counts / labels linked
    ic.cache = lambda ds: f"/u/scratch/a/amwang/interp_shape/cache/{ds}_{DESIGN}"
GEN = {k: [d for d in FULL[k] if d not in ANCHORS[k]] for k in FULL}
def rule_anchors(days):                                   # prereg 27.2: first, last, measured days nearest to 1/3 and 2/3 of the span (ties -> earlier)
    span = days[-1] - days[0]; pick = lambda x: sorted(days, key=lambda d: (abs(d - x), d))[0]
    return sorted({days[0], pick(days[0] + span / 3), pick(days[0] + 2 * span / 3), days[-1]})
assert rule_anchors(FULL["ie"]) == A272["ie"]
FIXED_STEP = 40000                                        # most frequently selected SDE step over the 14 R1 development folds (4 of 14; methods 2.1)
SMOKE = os.environ.get("ISP_SMOKE") == "1"                # smoke test only: tiny budgets, separate root, numbers never read
if SMOKE: FIXED_STEP = 2000
SW = os.environ.get("ISP_ROOT", f"{g.W}/sparse" if not DESIGN else f"{g.W}/shape/{DESIGN}")          # scores, cells, generated populations, logs
SRUN = os.environ.get("ISP_RUNS", "/u/scratch/a/amwang/interp_sparse/runs" if not DESIGN else f"/u/scratch/a/amwang/interp_shape/{DESIGN}/runs")       # R1 checkpoints
SSQ = os.environ.get("ISP_SQ", "/u/scratch/a/amwang/interp_gen_sq/sparse" if not DESIGN else f"/u/scratch/a/amwang/interp_gen_sq/shape_{DESIGN}")        # Squidiff run directories
assert SMOKE == ("smoke" in SW) == ("smoke" in SRUN) == ("smoke" in SSQ), "smoke runs must use the smoke roots, and only they"
def rundir(ds, seed): return f"{SRUN}/{ds}/seed{seed}"
def sqdir(ds): return f"{SSQ}/g{g.SQ_G}/{ds}"
def flank(ds, h):
    """Reference anchors (earlier, later), time fraction along them, nearest anchor. Interior day: the flanking anchors (0 < w < 1).
    Day outside the training range (EX): the two nearest training anchors, extended (w > 1 forwards, w < 0 backwards)."""
    a = ANCHORS[ds]; near = sorted(a, key=lambda d: (abs(d - h), d))
    if a[0] < h < a[-1]: lo = max(d for d in a if d < h); hi = min(d for d in a if d > h)
    else: assert EXTRAP; lo, hi = sorted(near[:2])
    return lo, hi, (h - lo) / (hi - lo), near[0]
def start_day(ds, h):
    """Training day whose cells start the generation: the earlier flanking anchor (interior day, as in 27.2); the nearest training day (EX)."""
    lo, hi, w, near = flank(ds, h); return lo if 0 < w < 1 else near
def sparse_genes(ds):
    """Genes detected in >= 1% of the ANCHOR cells (R1's rule applied to the anchors). One gene set per dataset."""
    st = np.load(f"{ic.cache(ds)}/day_stats.npz"); assert list(st["days"]) == FULL[ds]
    k = [FULL[ds].index(d) for d in ANCHORS[ds]]; n = st["n"][k].astype(float)
    return np.where((st["det"][k] * n[:, None]).sum(0) / n.sum() >= 0.01)[0]
_ORIG = {k: dict(v) for k, v in ic.DATASETS.items()}
def activate(ds, h):
    """Point the R1-round helpers (interp_common) at the virtual fold (anchors + [h])."""
    assert h in GEN[ds], (ds, h)
    ic.DATASETS[ds] = dict(_ORIG[ds], days=sorted(ANCHORS[ds] + [h]))
    ic.fold_genes = lambda ds_, hold: sparse_genes(ds_)
    ic.inner_day = lambda ds_, hold: -1
    ic.run_dir = lambda ds_, hold, inner, seed: rundir(ds_, seed)
def full_perm(ds, day):                                   # the R1 permutation stream over the FULL day list (same measured halves / start cells as leave-one-day-out)
    rs_ = np.random.RandomState(1234); return {d: rs_.permutation(np.where(day == d)[0]) for d in FULL[ds]}
class SFold(g.Fold):
    def __init__(s, DS, HOLD, counts=True):
        activate(DS, HOLD)
        if not EXTRAP: super().__init__(DS, HOLD, counts)
        else:                                             # body of igen_common.Fold.__init__ with the reference anchors of flank(); first / last = ends of the TRAINING range
            D = ic.DATASETS[DS]; s.DS, s.HOLD, s.DAYS, s.TMAX = DS, HOLD, D["days"], D["tmax"]; C_ = ic.cache(DS)
            obs = g.pd.read_csv(f"{C_}/obs.csv", index_col=0); s.day = obs["day"].values.astype(int); s.lab_all = obs[D["cluster_col"]].astype(str).values
            genes_all = json.load(open(f"{C_}/genes.json")); s.gsel = ic.fold_genes(DS, HOLD); s.genes = [genes_all[i] for i in s.gsel]; s.G = len(s.genes)
            s.train_days = [d for d in s.DAYS if d != HOLD]; s.lo, s.hi, s.w, s.near = flank(DS, HOLD); s.first, s.last = s.train_days[0], s.train_days[-1]
            if counts:
                X = g.sp_.load_npz(f"{C_}/counts_csr.npz"); s.Xg = X[:, s.gsel].tocsr().astype(np.float64); del X
        assert s.train_days == ANCHORS[DS] and (s.lo, s.hi, s.w, s.near) == flank(DS, HOLD) and s.first == ANCHORS[DS][0] and s.last == ANCHORS[DS][-1]
        fp = full_perm(DS, s.day); s.perm = {d: fp[d] for d in s.DAYS}; s.train_idx = np.where(np.isin(s.day, ANCHORS[DS]))[0]
        s.gen_days = GEN[DS]
    def start_idx(s, d=None, n=g.NSTART):                 # start cells: the last n cells of the fixed permutation of the start day (start_day(); = s.lo for interior days)
        return np.sort(s.perm[start_day(s.DS, s.HOLD) if d is None else d][-n:])
def leak(what, day, idx, ds):
    """Print (and assert) the number of generated-day cells among the cells `idx` used for `what`."""
    n = int(np.isin(np.asarray(day)[np.asarray(idx)], GEN[ds]).sum())
    print(f"LEAKCHECK {ds} | {what}: cells used {len(idx)} | generated-day cells among them: {n}", flush=True); assert n == 0, (what, n); return n
def leak_windows(what, ds, days_of_cells):
    """Mode C window rule (encode_modeC.py): a cell of day d was encoded in windows of [first-day, last-day, day-d] cells only.
    Derived from that rule (no window list is stored): number of generated days that can occur in the windows of the cells used."""
    win = set(WIN[ds]) | {int(d) for d in days_of_cells}; n = len(win & set(GEN[ds]))
    print(f"LEAKCHECK {ds} | {what}: encoder windows of the cells used can contain days {sorted(win)} (Mode C rule) | generated days among them: {n}", flush=True)
    assert n == 0, (what, n); return n
