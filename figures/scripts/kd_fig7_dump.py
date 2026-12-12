# kd_cpa_score.py (prereg 95; prefix of kd_head0.py) -- kd_nochange_dev.py (rule 57.2 scorer, unchanged up to the scores) with one added output: per-gene response magnitude and
# per-gene skill / raw Pearson of every method, K = 0, four held-out lines. No training, no generation, no new score; the gate of the original stays.
# kd_nochange_dev.py -- rule section 57.2 (prereg v89dbd4c8): "no change" (all-zero predicted response) scored on the four development
# lines, K = 0, the evaluation genes of section 29, with the archived truths (Transfer caches) and the archived scorer
# (tr_score_lib.forms2 / lam2, parity_score_lib.metrics, mech skill / paired / boot_mean). CPU only: no training, no generation, no new data.
#   scores    : no_change (uncalibrated), constant (uncalibrated; skill 0 by construction), model rev@anchor|r5, look-up, ridge R1 (form iii)
#   contrasts : model - no_change (form iii; each seed in form ii), look-up - no_change, R1 - no_change   | shared and disjoint anchors
#   gate      : per-gene scores of the constant and of the model (forms i-iii; skill and Pearson keys) == archive, tolerance 1e-6;
#               look-up (1e-6) and R1 (1e-4, its archived tolerance) reported beside. A line that fails the gate writes no score rows.
# The model predictions are the archived kd_rev_eval.py outputs (ev_<line>_K0.npz); the comparator code is that of kd_rev_score.py /
# kd_zs_ridge_v2.py (the latter's functions exec'd verbatim, as in sa_score.py).
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/u/scratch/a/amwang/transfer/code")
import tr_score_lib as ts
from tr_score_lib import sl, uc, log, LINES
B = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2"; PR = f"{B}/results/ko_integration/kd2_rev"
OD = "/u/scratch/a/amwang/kd_dir"; os.makedirs(OD, exist_ok=True)   # kd_mag_dump.py: writes ONLY here
SEEDS = [0, 1, 2]; FORMS = ("i", "ii", "iii"); M = "rev@anchor|r5"; ANCH = {"skill_A": "shared_ctrlA", "skill_B": "disjoint_A_B"}
zs_src = open(f"{PR}/code/kd_zs_ridge_v2.py").read()
gz = {"__name__": "zs"}; exec(compile(zs_src[:zs_src.index("res_all = {}")], "kd_zs_ridge_prefix", "exec"), gz)
gz["VARS"] = {"R1": gz["VARS"]["R1"]}
ns, C, allL, D, kid, lookup, fit_predict = gz["ns"], gz["C"], gz["allL"], gz["D"], gz["kid"], gz["lookup"], gz["fit_predict"]; G = C.G
rows, summ = [], {}; DUMP = []
for T in (sys.argv[1:] or LINES):
    src = [d for d in LINES if d != T]
    elig = sorted(g for g in C.L[T].pool if sum(g in C.L[d].pix for d in src) >= 2)
    perm = np.random.RandomState(0).permutation(len(elig)); ev = [elig[i] for i in perm[200:]]; nE = len(ev)
    arch = np.load(f"{PR}/out/score/pergene_rev_{T}.npz", allow_pickle=True); assert [str(g) for g in arch["genes"]] == ev
    az = np.load(f"{PR}/out/zs/zs_pergene_{T}.npz", allow_pickle=True); assert [str(g) for g in az["genes"]] == ev
    YA, YB, kE = C.D(T, ev), C.D(T, ev, "B"), C.kid(ev); s_ref = np.vstack([D[d] for d in src]).mean(0)
    def forms(P, lam): return ts.forms2(ns, P, lam, s_ref, s_ref, s_ref, YA, YB, kE)
    # look-up and ridge with their leave-one-source-line-out calibration (kd_rev_score.py / kd_zs_ridge_v2.py)
    Pl, Sl, Yl, gl, Pn = [], [], [], [], []
    for d in src:
        oth = [e for e in src if e != d]; so = np.mean([D[e].mean(0) for e in oth], axis=0)
        gs = [g for g in allL[d].pool if any(g in allL[e].pix for e in oth)]
        Pl.append(np.array([lookup(d, g, src)[0] for g in gs])); Yl.append(D[d][[allL[d].pix[g] for g in gs]]); Sl.append(np.tile(so, (len(gs), 1))); gl += gs
        Pn.append(fit_predict(oth, d, gs)[0]["R1"])
    Pl, Sl, Yl, Pn, kcal = np.vstack(Pl), np.vstack(Sl), np.vstack(Yl), np.vstack(Pn), kid(gl)
    lam_c1 = ts.lam2(Pl.copy(), Sl.copy(), Yl.copy(), Sl.copy(), kcal); lam_r1 = ts.lam2(Pn.copy(), Sl.copy(), Yl.copy(), Sl.copy(), kcal)
    C1 = np.array([lookup(None, g, src)[0] for g in ev]); P_R1 = fit_predict(src, T, ev)[0]["R1"]
    EV = np.load(f"{PR}/out/eval/ev_{T}_K0.npz", allow_pickle=True); assert [str(g) for g in EV["genes"]] == ev and [str(g) for g in EV["readout"]] == C.common
    f = lambda k: EV[k].astype(np.float64).mean(0); cA = EV["cA"].astype(np.float64)
    kk = np.array([(-1 if x_ is None else int(x_)) for x_ in kE])
    def rB(P):
        out = []
        for j in range(nE):
            m = np.ones(G, bool)
            if kk[j] >= 0: m[kk[j]] = False
            out.append(np.corrcoef(P[j][m], YB[j][m])[0, 1])
        return np.array(out)
    lams = [x[0] / x[1] for x in EV["lam|REV|anchor|ref"]]; lam_ref = float(np.mean(lams))
    R5 = f("REV|anchor|P_r5"); S = np.tile(s_ref, (nE, 1))
    # ---- prereg 95 / 95.5: CPA's response with the archived scorer. CPA rows are RAW in the form s_ref-free delta; oracle scale only as an unranked diagnostic.
    fz = f"{B}/results/ko_integration/kd_cpa/out/ev_{T}_s0.npz"
    if not os.path.exists(fz): print(f"== {T}: no CPA output yet"); continue
    Z = np.load(fz, allow_pickle=True); assert [str(g) for g in Z["genes"]] == ev and [str(g) for g in Z["readout"]] == C.common; info = json.loads(str(Z["info"]))
    MSK = np.ones((nE, G), bool)
    for j in range(nE):
        if kk[j] >= 0: MSK[j, kk[j]] = False
    def sse(P): return (((P - YB) ** 2) * MSK).sum(1)
    nr = lambda A: np.sqrt(((A * MSK) ** 2).sum(1, keepdims=True)) + 1e-12
    a_, b_ = (R5 - s_ref) * MSK, (C1 - s_ref) * MSK; u = a_ / nr(a_) + b_ / nr(b_); den = sse(np.tile(s_ref, (nE, 1))); LKc = s_ref + lam_c1 * (C1 - s_ref); base = rB(LKc); el = sse(LKc)
    ixb = np.random.RandomState(0).randint(0, nE, (2000, nE)); Pc, Po = Z["P_recon"].astype(np.float64), Z["P_obs"].astype(np.float64); res = {"info": info, "rows": {}}
    print(f"== {T} n={nE} | CPA epochs {info.get('epochs_run')}; control reconstruction: mean abs err {info['ctrl_recon_mean_abs_err']:.4f}, pearson {info['ctrl_recon_pearson']:.4f}; cells {info['n_cells']}; controls per line {info['ctrl_by_line']}", flush=True)
    rows = (("constant (source mean)", np.tile(s_ref, (nE, 1))), ("look-up (calibrated)", LKc), ("ridge R1 (calibrated)", s_ref + lam_r1 * (P_R1 - s_ref)), ("our generator (archived, calibrated)", s_ref + lam_ref * (R5 - s_ref)),
            ("NMX (94.8)", s_ref + lam_c1 * nr(b_) * u / nr(u)), ("CPA raw, minus reconstructed controls [primary]", Pc), ("CPA raw, minus observed controls", Po))
    q = lambda b: f"[{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}]"; keep = {}
    for nm, Q in rows:
        r = rB(Q) if nm != "constant (source mean)" else np.array([np.corrcoef(Q[j][MSK[j]], YB[j][MSK[j]])[0, 1] for j in range(nE)]); e = sse(Q); keep[nm] = (r, e); d = r - base; sk = (el - e) / den
        res["rows"][nm] = dict(pearson=float(np.nanmean(r)), skill_equal=float(np.mean(1 - e / den)), skill_pooled=float(1 - e.sum() / den.sum()), minus_lookup_pearson=float(np.nanmean(d)))
        print(f"   {nm:48s} pearson {np.nanmean(r):.3f} skill equal {np.mean(1 - e / den):+.3f} pooled {1 - e.sum() / den.sum():+.3f} | minus look-up: pearson {np.nanmean(d):+.3f} {q(np.nanmean(d[ixb],1))} skill equal {sk.mean():+.3f} {q(sk[ixb].mean(1))}", flush=True)
    rC, eC = keep["CPA raw, minus reconstructed controls [primary]"]
    for nm in ("our generator (archived, calibrated)", "NMX (94.8)", "look-up (calibrated)"):
        r, e = keep[nm]; d = r - rC; sk = (eC - e) / den; res[f"{nm} minus CPA"] = dict(pearson=float(np.nanmean(d)), skill_equal=float(sk.mean()), skill_pooled=float((eC - e).sum() / den.sum()))
        print(f"   {nm} minus CPA(primary): pearson {np.nanmean(d):+.3f} {q(np.nanmean(d[ixb],1))} skill equal {sk.mean():+.3f} {q(sk[ixb].mean(1))} pooled {(eC-e).sum()/den.sum():+.3f} {q((eC[ixb]-e[ixb]).sum(1)/den[ixb].sum(1))}", flush=True)
    lo = float(((Pc - s_ref) * MSK * (YB - s_ref)).sum() / (((Pc - s_ref) * MSK) ** 2).sum()); e = sse(s_ref + lo * (Pc - s_ref)); print(f"   [diagnostic, not ranked] CPA shrunk to the source mean with oracle scale {lo:.3f} fitted on the target truth: skill equal {np.mean(1 - e / den):+.3f} pooled {1 - e.sum() / den.sum():+.3f}")
    for nm_ in ("constant (source mean)", "look-up (calibrated)", "ridge R1 (calibrated)", "our generator (archived, calibrated)", "NMX (94.8)", "CPA raw, minus reconstructed controls [primary]"):
        r_, e_ = keep[nm_]; DUMP.append(pd.DataFrame(dict(line=T, method=nm_, gene=ev, pearson=r_, skill=1 - e_ / den)))
    json.dump(res, open(f"{OD}/fig7dump_score_{T}.json", "w"), indent=1)


pd.concat(DUMP).to_csv("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/kd_fig7_pergene.csv", index=False); print("DUMP_DONE")
