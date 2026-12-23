# interp_score.py DS HOLD MODE -- scoring for capability 1 (pre-registration v2.0, section 1). Inference only.
#   MODE = legacy : GATE. Earlier-round settings (clamp 50, analytic mean, log1p of mean raw counts, SDE step 30000) on the runs
#                   given by IS_RUNPAT; compared with the archived score_modeC_hold{HOLD}.json.
#   MODE = inner  : step selection inside the training days (inner day = ic.inner_day); never reads the held-out day.
#   MODE = outer  : held-out-day evaluation at the inner-selected step (+ the whole grid, for the optimism report).
import os, sys, json, time, hashlib, numpy as np, pandas as pd, scipy.sparse as sp_, torch as th
from scipy.stats import pearsonr, spearmanr, binomtest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import interp_common as ic
assert hashlib.md5(open(f"{ic.R}/code/stack_pipeline.py", "rb").read()).hexdigest() == ic.PIPE_MD5
import stack_pipeline as sp
DS, HOLD, MODE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
D = ic.DATASETS[DS]; DAYS = D["days"]; TMAX = D["tmax"]; C_ = ic.cache(DS); SD = ic.score_dir(); os.makedirs(f"{SD}/mom", exist_ok=True)
SEEDS = [int(x) for x in os.environ.get("IS_SEEDS", "42,43,44").split(",")]
GRID = [int(x) for x in os.environ.get("IS_GRID", ",".join(map(str, ic.GRID))).split(",")]
th.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8"))); dev = th.device("cpu"); l1 = np.log1p; t00 = time.time()
obs = pd.read_csv(f"{C_}/obs.csv", index_col=0); day = obs["day"].values.astype(int)
genes_all = json.load(open(f"{C_}/genes.json")); gsel = ic.fold_genes(DS, HOLD); genes = [genes_all[i] for i in gsel]; G = len(genes)
emb = np.load(f"{C_}/{D['emb']}", mmap_mode="r"); cfgz = {"ziln_dir": f"{ic.B}/differentiation/scripts"}
rs_ = np.random.RandomState(1234); perm = {d: rs_.permutation(np.where(day == d)[0]) for d in DAYS}       # same stream as the earlier round
BI = np.random.RandomState(0).randint(0, G, (4000, G)).astype(np.int32)

def boot(fun):
    out = np.empty(4000)
    for i in range(0, 4000, 250): out[i:i + 250] = fun(BI[i:i + 250])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def skill_stats(pb, comp, truth, mask=None, full=True):
    mask = np.ones(G, bool) if mask is None else mask
    em, ec = np.where(mask, (pb - truth) ** 2, 0.0), np.where(mask, (comp - truth) ** 2, 0.0)
    r = {"n_genes": int(mask.sum()), "sse_model": float(em.sum()), "sse_comp": float(ec.sum()), "skill": float(1 - em.sum() / ec.sum())}
    if full:
        wn, nn = int((em[mask] < ec[mask]).sum()), int((em[mask] != ec[mask]).sum())
        r.update(ci95=boot(lambda b: 1 - em[b].sum(1) / ec[b].sum(1)), genes_model_closer=wn, genes_untied=nn,
                 sign_p=float(binomtest(wn, nn, 0.5).pvalue) if nn else None)
    return r

# ------------------------------------------------------------------ GATE (legacy settings)
if MODE == "legacy":
    PAT = os.environ["IS_RUNPAT"]; FINAL = 30000; label = os.environ.get("IS_GATE_LABEL", "gate"); TOL = float(os.environ["IS_TOL"])
    st = np.load(f"{C_}/day_stats.npz"); m = {d: st["mean"][DAYS.index(d)][gsel] for d in DAYS}; truth = m[HOLD]
    tr_days = [d for d in DAYS if d != HOLD]; lo = max(d for d in tr_days if d < HOLD); hi = min(d for d in tr_days if d > HOLD)
    w = (HOLD - lo) / (hi - lo); comp = (1 - w) * m[lo] + w * m[hi]; cells0 = np.sort(perm[lo][-2000:]); PP = {}
    arch = json.load(open(f"{ic.B}/results/timecourse_lodo_v2/scores/score_modeC_hold{HOLD}.json")); out = {"hold": HOLD, "label": label, "tol": TOL, "rows": []}
    for s in SEEDS:
        rd = PAT.format(s=s); meta = json.load(open(f"{rd}/run_meta.json")); assert meta["gene_idx"] == gsel.tolist() and meta["adapter_steps"] == 40000
        P_ = sp.paths({"output_dir": rd}); adapter, decoder, _ = sp._load_adapter(cfgz, P_, dev)
        with th.no_grad():
            z0 = adapter(th.from_numpy(np.asarray(emb[cells0], np.float32)))
            sde = sp._load_sde(f"{P_['sde_dir']}/sde_step{FINAL:06d}.pt", dev); th.manual_seed(1000 + s); np.random.seed(1000 + s)
            z = sp.integrate(sde, z0, lo / TMAX, HOLD / TMAX, 80)
            log_mu, log_sigma, logit_pi = decoder(z); pi = th.sigmoid(logit_pi).clamp(1e-9, 1 - 1e-9); sg = log_sigma.clamp(-3, 3).exp()
            PP[s] = ((1 - pi) * (log_mu + 0.5 * sg.pow(2)).exp().clamp(0, 50)).mean(0).numpy().astype(np.float64)
        new = skill_stats(l1(PP[s]), l1(comp), l1(truth)); old = arch["seed"][str(s)]["final"]["linear_interp"]["all"]
        out["rows"].append({"unit": f"seed{s}", "archived": old["skill"], "new": new["skill"], "diff": new["skill"] - old["skill"], "new_ci95": new["ci95"], "archived_ci95": old["ci95"],
                            "node": meta.get("node"), "job": meta.get("slurm_job")})
    if len(SEEDS) == 3:
        new = skill_stats(l1(np.mean([PP[s] for s in SEEDS], 0)), l1(comp), l1(truth)); old = arch["ensemble"]["final"]["linear_interp"]["all"]
        out["rows"].append({"unit": "ensemble3", "archived": old["skill"], "new": new["skill"], "diff": new["skill"] - old["skill"], "new_ci95": new["ci95"], "archived_ci95": old["ci95"]})
    out["max_abs_diff"] = max(abs(r["diff"]) for r in out["rows"]); out["pass"] = bool(out["max_abs_diff"] <= TOL)
    json.dump(out, open(f"{ic.R}/gate/{label}_hold{HOLD}.json", "w"), indent=1)
    for r in out["rows"]: print(r["unit"], f"archived {r['archived']:+.6f} new {r['new']:+.6f} diff {r['diff']:+.2e}")
    print("GATE", label, "PASS" if out["pass"] else "FAIL", f"max|diff|={out['max_abs_diff']:.2e} tol={TOL}", flush=True); sys.exit(0)

# ------------------------------------------------------------------ recipe scoring
assert sp.DECODE_CLAMP == 200
INNER = ic.inner_day(DS, HOLD); X = sp_.load_npz(f"{C_}/counts_csr.npz"); Xg = X[:, gsel].tocsr().astype(np.float64); del X
print(f"loaded {Xg.shape} nnz {Xg.nnz} {time.time()-t00:.0f}s", flush=True)

def sspace(idx):                                   # measured cells -> scoring space (CP10K over the decoded genes, log1p), sparse
    sub = Xg[idx]; s = np.asarray(sub.sum(1)).ravel(); sub = sp_.diags(np.where(s > 0, 1e4 / np.maximum(s, 1e-12), 0.0)) @ sub
    sub = sub.tocsr(); sub.data = np.log1p(sub.data); return sub

def daymom(d):                                     # per-day moments in the scoring space over ALL cells of the day (cached per fold)
    f = f"{SD}/mom/{DS}_hold{HOLD}_day{d}.npz"
    if not os.path.exists(f):
        sub = sspace(np.where(day == d)[0]); n = sub.shape[0]
        np.savez(f, n=n, mean=np.asarray(sub.mean(0)).ravel(), msq=np.asarray(sub.multiply(sub).mean(0)).ravel(), zf=1 - np.asarray((sub > 0).sum(0)).ravel() / n)
    z = np.load(f); n = int(z["n"]); return {"n": n, "mean": z["mean"], "var": (z["msq"] - z["mean"] ** 2) * n / (n - 1), "zf": z["zf"], "msq": z["msq"]}

COMP = os.environ.get("IS_COMP", "none")            # "none" = registered recipe v1; "interp" = revision R1 (explicit composition component)
lab_all = obs[D["cluster_col"]].astype(str).values; cl_names = sorted(set(lab_all)); cid = {c: i for i, c in enumerate(cl_names)}; K = len(cl_names)
lab_int = np.array([cid[c] for c in lab_all])
class Space:
    """50-PC space of the scoring space fitted on 1000 cells per training day + a 15-NN cluster classifier trained on the same cells."""
    def __init__(self, train_days):
        self.fit = np.concatenate([perm[d][:1000] for d in train_days]); self.Xf = np.asarray(sspace(self.fit).todense()); self.lab_fit = lab_all[self.fit]
        self.mu = self.Xf.mean(0); Xc = self.Xf - self.mu; wv, U = np.linalg.eigh(Xc @ Xc.T)
        self.V = (Xc.T @ U[:, ::-1][:, :50]) / np.sqrt(wv[::-1][:50]); self.pcv = float(wv[::-1][:50].sum() / wv.sum()); self.muV = self.mu @ self.V
        self.Pfit = self.proj(self.Xf); self.yfit = th.from_numpy(lab_int[self.fit]); self.Pf_t = th.from_numpy(self.Pfit)
    def proj(self, Y): return np.asarray(Y @ self.V) - self.muV
    def knn(self, Pq):
        out = []
        for i in range(0, len(Pq), 2000):
            nb = th.cdist(th.from_numpy(Pq[i:i + 2000]), self.Pf_t).topk(15, largest=False).indices
            oh = th.zeros(nb.shape[0], K).scatter_add_(1, self.yfit[nb], th.ones(nb.shape, dtype=th.float32)); out.append(oh.argmax(1).numpy())
        return np.concatenate(out)
def prop(d): return np.bincount(lab_int[day == d], minlength=K) / (day == d).sum()
WHOOK = None                                         # set to f(Y) -> (weights summing to 1, info) when the composition component is on
NSTART = 6000
def generate(rd, seed, start, target, steps, keep_step=None, extra=False):
    """Generated population at `target` from the cells of `start`: adapter -> SDE (pipeline integrate, 80 Euler steps) -> one ZILN draw per
    cell (pipeline ziln_sample, clamp 200) -> scoring space. Returns per-step moments; dense cells for keep_step."""
    P_ = sp.paths({"output_dir": rd}); adapter, decoder, _ = sp._load_adapter(cfgz, P_, dev); idx = np.sort(perm[start][-NSTART:]); res = {}
    step_keep_only = True
    def decode(z, tag, keep):
        th.manual_seed(7000 + seed); n = z.shape[0]; sm = np.zeros(G); sq = np.zeros(G); nz = np.zeros(G); Y = []
        for i in range(0, n, 1000):
            x = sp.ziln_sample(decoder, z[i:i + 1000]).double(); y = th.log1p(1e4 * x / x.sum(1, keepdim=True).clamp_min(1e-12))
            sm += y.sum(0).numpy(); sq += (y * y).sum(0).numpy(); nz += (x > 0).sum(0).numpy()
            if keep: Y.append(y.float().numpy())
        r = {"n": n, "mean": sm / n, "var": (sq / n - (sm / n) ** 2) * n / (n - 1), "zf": 1 - nz / n}
        if keep: r["Y"] = np.vstack(Y)
        if keep and WHOOK is not None and tag not in ("recon", "own"):          # explicit composition component: cluster-proportion weights
            wgt, info = WHOOK(r["Y"]); Yd = r["Y"].astype(np.float64); m_ = wgt @ Yd
            r.update(raw_mean=r["mean"], mean=m_, var=(wgt @ (Yd * Yd) - m_ ** 2) * n / (n - 1), zf=wgt @ (Yd == 0), w=wgt, comp_info=info)
            if step_keep_only and tag != keep_step: del r["Y"]
        return r
    with th.no_grad():
        z0 = adapter(th.from_numpy(np.asarray(emb[idx], np.float32)))
        for step in steps:
            sde = sp._load_sde(f"{P_['sde_dir']}/sde_step{step:06d}.pt", dev); th.manual_seed(1000 + seed); np.random.seed(1000 + seed)
            res[step] = decode(sp.integrate(sde, z0, start / TMAX, target / TMAX, 80), step, step == keep_step or WHOOK is not None)
        if extra:
            res["recon_start"] = decode(z0, "recon", False)                               # decoder reconstruction of the start day (no SDE)
            ih = np.sort(perm[target][-NSTART:])                                           # DIAGNOSTIC ONLY: decode the held-out day's own embeddings
            res["decode_target_own"] = decode(adapter(th.from_numpy(np.asarray(emb[ih], np.float32))), "own", False)
    return res

def make_hook(space, lo, hi, w):
    p_t = (1 - w) * prop(lo) + w * prop(hi)          # time-interpolated cluster proportions of the two flanking training days
    def hook(Y):
        lg = space.knn(space.proj(Y)); pg = np.bincount(lg, minlength=K) / len(lg)
        wgt = np.where(pg[lg] > 0, p_t[lg] / np.maximum(pg[lg], 1e-12), 0.0); wgt = wgt / wgt.sum()
        return wgt, {"p_generated": pg.tolist(), "p_target_interpolated": p_t.tolist(), "unreachable_mass": float(p_t[pg == 0].sum()),
                     "tv_generated_vs_target": float(0.5 * np.abs(pg - p_t).sum()), "effective_n": float(1.0 / (wgt ** 2).sum())}
    return hook
def flank(target, train_days):
    lo = max(d for d in train_days if d < target); hi = min(d for d in train_days if d > target)
    near = sorted(train_days, key=lambda d: (abs(d - target), d))[0]; return lo, hi, (target - lo) / (hi - lo), near

if MODE == "inner":
    train_days = [d for d in DAYS if d not in (HOLD, INNER)]; lo, hi, w, near = flank(INNER, train_days)
    truth = daymom(INNER)["mean"]; comp = (1 - w) * daymom(lo)["mean"] + w * daymom(hi)["mean"]; pbs = {}
    if COMP == "interp": WHOOK = make_hook(Space(train_days), lo, hi, w)
    for s in SEEDS:
        g = generate(ic.run_dir(DS, HOLD, INNER, s), s, lo, INNER, GRID); pbs[s] = {k: g[k]["mean"] for k in GRID}; print("inner seed", s, f"{time.time()-t00:.0f}s", flush=True)
    curve = {k: {"ensemble": skill_stats(np.mean([pbs[s][k] for s in SEEDS], 0), comp, truth, full=False)["skill"],
                 **{f"seed{s}": skill_stats(pbs[s][k], comp, truth, full=False)["skill"] for s in SEEDS}} for k in GRID}
    sel = max(GRID, key=lambda k: (curve[k]["ensemble"], -k))
    out = {"ds": DS, "hold": HOLD, "inner_day": INNER, "inner_train_days": train_days, "inner_flank": [lo, hi], "inner_start": lo, "n_genes": G, "seeds": SEEDS,
           "grid": GRID, "curve": {str(k): v for k, v in curve.items()}, "selected_step": int(sel), "composition_component": COMP, "sse_comp": skill_stats(comp, comp, truth, full=False)["sse_comp"],
           "rule": "argmax over the grid of the 3-seed-ensemble skill against linear interpolation on the inner day (scoring space); ties -> fewer steps"}
    json.dump(out, open(f"{SD}/inner_{DS}_hold{HOLD}.json", "w"), indent=1)
    print("INNER_DONE", DS, HOLD, "inner day", INNER, "selected", sel, {k: round(v["ensemble"], 4) for k, v in curve.items()}, flush=True); sys.exit(0)

assert MODE == "outer"
SEL = json.load(open(f"{SD}/inner_{DS}_hold{HOLD}.json"))["selected_step"]; assert SEL in GRID
train_days = [d for d in DAYS if d != HOLD]; lo, hi, w, near = flank(HOLD, train_days); M = {d: daymom(d) for d in DAYS}
truth = M[HOLD]["mean"]; comps = {"linear_interp": (1 - w) * M[lo]["mean"] + w * M[hi]["mean"], "nearest_copy": M[near]["mean"]}
SPACE = Space(train_days)
if COMP == "interp": WHOOK = make_hook(SPACE, lo, hi, w)
gen = {}
for s in SEEDS:
    gen[s] = generate(ic.run_dir(DS, HOLD, -1, s), s, lo, HOLD, GRID, keep_step=SEL, extra=True); print("outer seed", s, f"{time.time()-t00:.0f}s", flush=True)
ens = lambda key, f="mean": np.mean([gen[s][key][f] for s in SEEDS], 0)
# ---- gene subsets (training days only)
mt = np.vstack([M[d]["mean"] for d in train_days]); span = mt.max(0) - mt.min(0); dyn = span >= max(0.25, float(np.percentile(span, 90)) * 0.1)
fit, Xf, lab_fit = SPACE.fit, SPACE.Xf, SPACE.lab_fit; mk = set()
for c in cl_names:
    mc = lab_fit == c
    if mc.sum() >= 50 and (~mc).sum() >= 50: mk |= set(np.argsort(-(Xf[mc].mean(0) - Xf[~mc].mean(0)))[:10].tolist())
SUB = {"all": np.ones(G, bool), "dynamic": dyn, "cluster_markers": np.isin(np.arange(G), sorted(mk))}
try:
    sys.path.insert(0, ic.B); from stack_protocol_model.scripts.induction_window.panels import PANELS
    pm = sorted({{"T": "TBXT"}.get(g, g) for p in PANELS.values() for g in p.get("core", []) + p.get("aux", [])})
    if DS == "vasc": SUB["panel_markers"] = np.isin(genes, pm)
except Exception as ex: print("panel markers unavailable:", repr(ex))
def full_stats(pb):
    o = {c: {sn: skill_stats(pb, comps[c], truth, mk_) for sn, mk_ in SUB.items() if mk_.sum() >= 5} for c in comps}
    ref = M[lo]["mean"]; dP, dC, dT = pb - ref, comps["linear_interp"] - ref, truth - ref
    o["secondary_pearson_delta_dynamic"] = {"model": float(pearsonr(dP[dyn], dT[dyn])[0]), "linear_interp": float(pearsonr(dC[dyn], dT[dyn])[0]), "reference_day": int(lo)}
    return o
res = {"ds": DS, "hold": HOLD, "inner_day": INNER, "selected_step": int(SEL), "grid": GRID, "seeds": SEEDS, "flank": [int(lo), int(hi)], "gap_days": float(hi - lo),
       "start_day": int(lo), "dist_from_start_days": float(HOLD - lo), "weight_hi": float(w), "nearest_day": int(near), "n_genes": G, "n_dynamic": int(dyn.sum()),
       "n_cluster_markers": int(SUB["cluster_markers"].sum()), "n_truth_cells": M[HOLD]["n"], "n_generated_per_seed": int(gen[SEEDS[0]][SEL]["n"]),
       "n_cells_by_day": {str(d): M[d]["n"] for d in DAYS}}
res["curve"] = {str(k): {"ensemble": skill_stats(ens(k), comps["linear_interp"], truth, full=False)["skill"],
                         "ensemble_vs_nearest": skill_stats(ens(k), comps["nearest_copy"], truth, full=False)["skill"],
                         **{f"seed{s}": skill_stats(gen[s][k]["mean"], comps["linear_interp"], truth, full=False)["skill"] for s in SEEDS}} for k in GRID}
best = max(GRID, key=lambda k: (res["curve"][str(k)]["ensemble"], -k))
res["primary"] = {"ensemble3": full_stats(ens(SEL)), **{f"seed{s}": full_stats(gen[s][SEL]["mean"]) for s in SEEDS}}
res["optimistic_selected_on_heldout_day"] = {"step": int(best), "ensemble3": {c: {"all": skill_stats(ens(best), comps[c], truth)} for c in comps},
                                             "per_seed_best_step": {f"seed{s}": int(max(GRID, key=lambda k: (res["curve"][str(k)][f"seed{s}"], -k))) for s in SEEDS}}
res["comparator_vs_comparator"] = {"nearest_copy_vs_linear_interp": skill_stats(comps["nearest_copy"], comps["linear_interp"], truth)}
res["diagnostics"] = {"decoder_recon_start_day": {"sse": float(((ens("recon_start") - M[lo]["mean"]) ** 2).sum()), "as_fraction_of_interp_sse": float(((ens("recon_start") - M[lo]["mean"]) ** 2).sum() / ((comps["linear_interp"] - truth) ** 2).sum())},
                      "DIAGNOSTIC_decode_heldout_own_embeddings": {c: skill_stats(ens("decode_target_own"), comps[c], truth)["skill"] for c in comps}}
print("primary done", f"{time.time()-t00:.0f}s", flush=True)

# ---- population level: 50-PC space of the scoring space fitted on 1000 cells per training day
proj, pcv, Pfit = SPACE.proj, SPACE.pcv, SPACE.Pfit
hp = perm[HOLD]; nh = len(hp); Ph = proj(sspace(hp)); A, Bf = np.arange(nh // 2), np.arange(nh // 2, nh)
pool = {d: proj(sspace(perm[d][1000:7000])) for d in {lo, hi, near}}
Pg = {s: proj(gen[s][SEL]["Y"]) for s in SEEDS}; Pg["ensemble3"] = np.vstack([Pg[s] for s in SEEDS])
Wg = {s: gen[s][SEL].get("w") for s in SEEDS}; Wg["ensemble3"] = None if Wg[SEEDS[0]] is None else np.concatenate([Wg[s] for s in SEEDS]) / len(SEEDS)
draw = lambda k, n_: rr.choice(len(Pg[k]), n_, replace=False, p=Wg[k])        # weighted draw when the composition component is on
def edist(P, Q):
    P, Q = th.from_numpy(P), th.from_numpy(Q); n, k = len(P), len(Q)
    return float(2 * th.cdist(P, Q).mean() - th.cdist(P, P).sum() / (n * (n - 1)) - th.cdist(Q, Q).sum() / (k * (k - 1)))
nrep, n = 200, int(min(1000, len(A), len(Bf), len(pool[near]), len(pool[lo]), len(pool[hi]))); rr = np.random.RandomState(2024); E = {k: [] for k in ["floor", "mixture", "nearest", "ensemble3"] + [f"seed{s}" for s in SEEDS]}
k_hi = int(round(w * n))
for _ in range(nrep):
    Ra = Ph[rr.choice(A, n, replace=False)]
    E["floor"].append(edist(Ph[rr.choice(Bf, n, replace=False)], Ra))
    E["mixture"].append(edist(np.vstack([pool[lo][rr.choice(len(pool[lo]), n - k_hi, replace=False)], pool[hi][rr.choice(len(pool[hi]), k_hi, replace=False)]]), Ra))
    E["nearest"].append(edist(pool[near][rr.choice(len(pool[near]), n, replace=False)], Ra))
    E["ensemble3"].append(edist(Pg["ensemble3"][draw("ensemble3", n)], Ra))
    for s in SEEDS: E[f"seed{s}"].append(edist(Pg[s][draw(s, n)], Ra))
E = {k: np.array(v) for k, v in E.items()}; q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
popn = {"space": "scoring space (CP10K over decoded genes, log1p); 50 PCs fitted on 1000 cells per training day", "pc50_variance_fraction": pcv, "n_per_population": n, "n_replicates": nrep,
        "interval": "2.5-97.5 percentile over 200 size-matched resamplings of cells (finite pools); paired on the same measured reference subsample",
        "energy": {k: {"mean": float(v.mean()), "ci95": q(v)} for k, v in E.items()},
        "energy_minus_mixture": {k: {"mean": float((E[k] - E["mixture"]).mean()), "ci95": q(E[k] - E["mixture"])} for k in E if k not in ("mixture",)},
        "positive_control_floor_below_nearest": bool(np.percentile(E["floor"] - E["nearest"], 97.5) < 0)}
# per-gene quantities: zero fraction, variance (mixture moments are exact from the two days' moments)
mixm = (1 - w) * M[lo]["mean"] + w * M[hi]["mean"]; mixv = (1 - w) * M[lo]["msq"] + w * M[hi]["msq"] - mixm ** 2; mixz = (1 - w) * M[lo]["zf"] + w * M[hi]["zf"]
tv, tz = M[HOLD]["var"], M[HOLD]["zf"]
def pergene(gv, gz):
    a, b = np.abs(gz - tz), np.abs(mixz - tz)
    tvr = lambda v, bidx=None: (v.sum() / tv.sum()) if bidx is None else v[bidx].sum(1) / tv[bidx].sum(1)
    ok = (tv > 0)
    return {"zero_frac_mae": float(a.mean()), "zero_frac_mae_mixture": float(b.mean()), "zero_frac_mae_minus_mixture": {"mean": float((a - b).mean()), "ci95": boot(lambda bi: (a - b)[bi].mean(1))},
            "total_variance_ratio": float(tvr(gv)), "total_variance_ratio_mixture": float(tvr(mixv)),
            "abs_log_tvr_minus_mixture": {"mean": float(abs(np.log(tvr(gv))) - abs(np.log(tvr(mixv)))), "ci95": boot(lambda bi: np.abs(np.log(tvr(gv, bi))) - np.abs(np.log(tvr(mixv, bi))))},
            "gene_variance_pearson": float(pearsonr(gv[ok], tv[ok])[0]), "gene_variance_pearson_mixture": float(pearsonr(mixv[ok], tv[ok])[0]),
            "gene_variance_spearman": float(spearmanr(gv[ok], tv[ok])[0]), "gene_variance_spearman_mixture": float(spearmanr(mixv[ok], tv[ok])[0])}
# ensemble population = pooled cells of the three seeds (equal sizes): pooled mean/variance from per-seed moments
em_ = ens(SEL); ev_ = np.mean([gen[s][SEL]["var"] + gen[s][SEL]["mean"] ** 2 for s in SEEDS], 0) - em_ ** 2
popn["per_gene"] = {"ensemble3": pergene(ev_, ens(SEL, "zf")), **{f"seed{s}": pergene(gen[s][SEL]["var"], gen[s][SEL]["zf"]) for s in SEEDS}}
for k in ["ensemble3"] + [f"seed{s}" for s in SEEDS]:
    pg = popn["per_gene"][k]; worse = {"energy": popn["energy_minus_mixture"][k]["ci95"][0] > 0, "zero_fraction": pg["zero_frac_mae_minus_mixture"]["ci95"][0] > 0,
                                        "total_variance": pg["abs_log_tvr_minus_mixture"]["ci95"][0] > 0}
    popn.setdefault("worse_than_mixture", {})[k] = {**{a: bool(b) for a, b in worse.items()}, "not_worse_on_all_three": bool(not any(worse.values()))}
res["population"] = popn; print("population done", f"{time.time()-t00:.0f}s", flush=True)

# ---- composition diagnostic (uses held-out-day labels: DIAGNOSTIC, never a result)
knn = SPACE.knn
true_h = np.array([cid[c] for c in lab_all[hp]]); knn_h = knn(Ph); p_true = np.bincount(true_h, minlength=K) / nh; p_knn = np.bincount(knn_h, minlength=K) / nh
comp_res = {"labels": D["cluster_col"], "clusters": cl_names, "classifier": "15-NN majority vote in the 50-PC scoring space, trained on 1000 annotated cells per training day",
            "classifier_accuracy_on_heldout_measured_cells": float((true_h == knn_h).mean()), "p_measured_annotated": p_true.tolist(), "p_measured_knn": p_knn.tolist(), "seeds": {}}
rw = {"annotated": [], "knn": []}; pgs = []
for s in SEEDS:
    lg = knn(Pg[s]); pg_ = np.bincount(lg, minlength=K) / len(lg); pgs.append(pg_); Y = gen[s][SEL]["Y"]; comp_res["seeds"][f"seed{s}"] = {"p_generated": pg_.tolist()}
    for nm, pt in (("annotated", p_true), ("knn", p_knn)):
        wgt = np.where(pg_[lg] > 0, pt[lg] / np.maximum(pg_[lg], 1e-12), 0.0); wgt = wgt / wgt.sum(); rw[nm].append(np.asarray(wgt @ Y, np.float64))
        comp_res["seeds"][f"seed{s}"][f"unreachable_mass_{nm}"] = float(pt[pg_ == 0].sum()); comp_res["seeds"][f"seed{s}"][f"tv_distance_{nm}"] = float(0.5 * np.abs(pg_ - pt).sum())
pg_mean = np.mean(pgs, 0); base = res["primary"]["ensemble3"]["linear_interp"]["all"]
for nm, pt in (("annotated", p_true), ("knn", p_knn)):
    st_ = skill_stats(np.mean(rw[nm], 0), comps["linear_interp"], truth)
    comp_res[f"reweighted_to_{nm}"] = {"skill_vs_linear_interp": st_, "skill_change": st_["skill"] - base["skill"], "sse_removed": base["sse_model"] - st_["sse_model"],
                                       "fraction_of_model_sse_removed": (base["sse_model"] - st_["sse_model"]) / base["sse_model"],
                                       "fraction_of_gap_to_interp_closed": ((base["sse_model"] - st_["sse_model"]) / (base["sse_model"] - base["sse_comp"])) if base["sse_model"] > base["sse_comp"] else None,
                                       "tv_distance_generated_vs_target": float(0.5 * np.abs(pg_mean - pt).sum())}
mixp = (1 - w) * np.bincount(np.array([cid[c] for c in lab_all[day == lo]]), minlength=K) / (day == lo).sum() + w * np.bincount(np.array([cid[c] for c in lab_all[day == hi]]), minlength=K) / (day == hi).sum()
comp_res["p_mixture_annotated"] = mixp.tolist(); comp_res["tv_distance_mixture_vs_measured_annotated"] = float(0.5 * np.abs(mixp - p_true).sum()); comp_res["p_generated_mean"] = pg_mean.tolist()
res["composition_diagnostic"] = comp_res
res["composition_component"] = {"mode": COMP, **({"seeds": {f"seed{s}": gen[s][SEL]["comp_info"] for s in SEEDS},
                                                  "raw_unweighted_ensemble_skill_vs_linear_interp": skill_stats(np.mean([gen[s][SEL]["raw_mean"] for s in SEEDS], 0), comps["linear_interp"], truth)} if COMP == "interp" else {})}
json.dump(res, open(f"{SD}/outer_{DS}_hold{HOLD}.json", "w"))
np.savez_compressed(f"{SD}/profiles_{DS}_hold{HOLD}.npz", genes=np.array(genes), truth=truth.astype(np.float32), **{f"comp_{k}": v.astype(np.float32) for k, v in comps.items()},
                    pred_ensemble=ens(SEL).astype(np.float32), **{f"pred_seed{s}": gen[s][SEL]["mean"].astype(np.float32) for s in SEEDS},
                    pred_reweighted_annotated=np.mean(rw["annotated"], 0).astype(np.float32), var_truth=tv.astype(np.float32), var_model=ev_.astype(np.float32), var_mixture=mixv.astype(np.float32),
                    zf_truth=tz.astype(np.float32), zf_model=ens(SEL, "zf").astype(np.float32), zf_mixture=mixz.astype(np.float32),
                    is_dynamic=dyn, is_cluster_marker=SUB["cluster_markers"], selected_step=SEL)
print("OUTER_DONE", DS, HOLD, f"{time.time()-t00:.0f}s", flush=True)
