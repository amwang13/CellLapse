# module_scores_bypop.py -- the developmental-programme read-out WITHIN each annotated population, which the
# frozen protocol asks for and the pseudobulk cannot give. Leave-one-day-out design, blood-vessel course.
#
# Cells: the ARCHIVED generated cells of this design. Nothing is retrained and nothing is regenerated.
# Population assignment: copied from the project's own archived rule (igen_ct.py, prereg 97) and not invented
# here -- 50 principal components fit on the training-day cells, then a 15-nearest-neighbour majority vote
# against a reference of those training cells plus half A of the withheld day. Half A carries its true
# labels; half B of the withheld day and every generated arm are assigned by the same vote, so the measured
# target and the arms are labelled the same way.
# Standardization: identical to module_scores.py -- each gene by the mean and sd of its measured per-day mean
# over that fold's training days. The error is a difference, so the common offset cancels.
import os, sys, json, time, numpy as np, scipy.sparse as sp_, torch as th, pandas as pd
sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/code")
import igen_common as g
R = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/REVISION_20261208/RESULTS"
DS = "vasc"; HOLDS = [3, 4, 5, 6, 7, 14]; MINCELL = 30
th.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
sel = pd.read_csv(f"{R}/module_selection_perfold.csv"); MODULES = sorted(sel.module.unique())
rows, notes = [], []
for HOLD in HOLDS:
    t0 = time.time(); F = g.Fold(DS, HOLD); G = F.G; SEEDS = g.SEEDS
    dense = lambda idx: np.asarray(F.sspace(idx).todense(), dtype=np.float32)
    gnames = list(F.genes); gpos = {n: i for i, n in enumerate(gnames)}
    cl = sorted(set(F.lab_all)); cid = {c: i for i, c in enumerate(cl)}; K = len(cl)
    lab = np.array([cid[c] for c in F.lab_all])
    hp = F.perm[HOLD]; nA = len(hp) // 2; hA, hB = hp[:nA], hp[nA:]
    fit = np.concatenate([F.perm[d][:1000] for d in F.train_days]); ref = np.concatenate([fit, hA[:1000]])
    Xfit = dense(fit); XhA = dense(hA[:1000]); XhB = dense(hB)
    il, ih = np.where(F.day == F.lo)[0], np.where(F.day == F.hi)[0]; rs = np.random.RandomState(97); nm = 4000
    mixi = np.concatenate([rs.choice(il, int(round(nm * (1 - F.w))), replace=len(il) < nm),
                           rs.choice(ih, int(round(nm * F.w)), replace=len(ih) < nm)])
    Xmix = dense(mixi); Xnear = dense(F.perm[F.lo if abs(F.lo - HOLD) <= abs(F.hi - HOLD) else F.hi][:4000])
    # per-gene standardization from the measured training days of THIS fold
    tr = np.vstack([np.asarray(F.sspace(F.perm[d]).mean(axis=0)).ravel() for d in F.train_days])
    mu_g, sd_g = tr.mean(0), tr.std(0)
    ours = [np.asarray(sp_.load_npz(f"{g.W}/stack_cells/stack_{DS}_hold{HOLD}_seed{sd}.npz").todense(),
                       dtype=np.float32) for sd in SEEDS]
    ARMS = {"CellLapse": ours, "REF_half_A_measured": [XhA], "REF_mixture_flanking_days": [Xmix],
            "REF_nearest_day_cells": [Xnear]}
    for nm_, path, key in (("OT_CFM", f"{g.W}/gen/cfm/cfm_{DS}_hold{HOLD}.npz", "pca"),
                           ("scNODE", f"{g.W}/gen/scnode/scnode_{DS}_hold{HOLD}.npz", "hvg")):
        if not os.path.exists(path): notes.append(f"{nm_}: {path} not on disk, hold {HOLD}"); continue
        z = np.load(path)
        if key == "pca" and "components" in z.files:
            ARMS[nm_] = [(z[f"seed{sd}"] @ z["components"] + z["mean"]).astype(np.float32) for sd in SEEDS]
        elif key == "hvg" and "hvg" in z.files:
            ARMS[nm_] = [("hvg", z["hvg"], z[f"seed{sd}"]) for sd in SEEDS]
        else: notes.append(f"{nm_}: unexpected layout in {path}, keys {list(z.files)[:6]}")
    # PRESCIENT keeps ONE FILE PER SEED, per gene-set prior, and each file holds two arms:
    #   Y          the authors' held-out-time protocol, started from the first day
    #   Y_from_lo  the official simulate() started from the previous training day
    # Layout and arm names taken from the archived scorer, igen_score.py lines 150-158. Its gene space is
    # the fold's scNODE HVGs, so the hvg vector is asserted against scNODE's rather than assumed.
    # (An earlier version of this script looked for prescient_{DS}_hold{H}.npz, which does not exist; all
    #  six folds were silently dropped from the comparison. Fixed 2026-12-08.)
    z0p = f"{g.W}/gen/scnode/scnode_{DS}_hold{HOLD}.npz"
    hvg0 = np.load(z0p)["hvg"] if os.path.exists(z0p) else None
    for gr in ("uniform", "kegg"):
        fs = [f"{g.W}/gen/prescient/prescient_{gr}_{DS}_hold{HOLD}_seed{sd}.npz" for sd in SEEDS]
        if not all(os.path.exists(x) for x in fs):
            notes.append(f"PRESCIENT_{gr}: files missing for hold {HOLD}"); continue
        zs = [np.load(x) for x in fs]
        if hvg0 is None or not all(np.array_equal(z["hvg"], hvg0) for z in zs):
            notes.append(f"PRESCIENT_{gr}: gene space does not match scNODE's for hold {HOLD}"); continue
        ARMS[f"PRESCIENT_{gr}"] = [("hvg", hvg0, z["Y"]) for z in zs]
        ARMS[f"PRESCIENT_{gr}_from_previous_day"] = [("hvg", hvg0, z["Y_from_lo"]) for z in zs]
    # K1 keeps one sparse file per seed
    k1 = [f"{g.W}/gen/k1/k1_{DS}_hold{HOLD}_seed{sd}.npz" for sd in SEEDS]
    if all(os.path.exists(x) for x in k1):
        ARMS["K1_scVI_latent_OTCFM_count_decoder"] = [
            np.asarray(sp_.load_npz(x).todense(), dtype=np.float32) for x in k1]
    else: notes.append(f"K1: files missing for hold {HOLD}")
    # A comparison is only possible inside a gene space both arms occupy. CellLapse, OT-CFM, K1 and the
    # measured references output the full gene set; scNODE and PRESCIENT output this fold's 2,000 genes.
    # Without this block the summary silently drops every scNODE and PRESCIENT comparison, because it pairs
    # within gene space and CellLapse has no row in the 2,000-gene one. So each full-gene arm is also
    # entered restricted to those 2,000 genes, assigned and scored there by exactly the same rule as the
    # methods that live there natively. The full-gene rows are kept as well, so nothing is lost.
    ARMS_HVG = {}
    if hvg0 is not None:
        for nm_, Ys in ARMS.items():
            if any(isinstance(y, tuple) for y in Ys): continue
            ARMS_HVG[nm_] = [("hvg", hvg0, y[:, hvg0]) for y in Ys]
    # --- the archived assignment rule ---
    # The assignment rule is the archived one, but it has to be fitted IN THE GENE SPACE THE ARM LIVES IN.
    # scNODE and PRESCIENT output 2,000 genes. The first version of this script padded those outputs back to
    # the full gene list with zeros and voted in the full-gene principal components. A vector that is zero on
    # 87% of its genes sits far from every real cell in that space, and the vote collapsed: every seed, every
    # fold, both methods landed entirely in one population (Endo), and at fold 3, where the measured half B
    # contains no Endo cells at all, they produced no rows whatsoever. Fixed 2026-12-08 by fitting a second
    # 50-component basis on the same training cells restricted to that fold's 2,000 genes, and voting there.
    # The measured half B is relabelled with the same restricted rule, so an arm and its target are always
    # labelled the same way, which is the principle stated at the top of this file.
    yl = th.from_numpy(lab[ref])
    def build(cols):
        Xf = Xfit if cols is None else Xfit[:, cols]
        XA = XhA if cols is None else XhA[:, cols]
        mu = Xf.mean(0); Xc = Xf - mu; wv, U = np.linalg.eigh(Xc @ Xc.T)
        V = (Xc.T @ U[:, ::-1][:, :50]) / np.sqrt(wv[::-1][:50]); del Xc
        proj = lambda Y: np.vstack([(np.asarray(Y[i:i+4000], np.float64) - mu) @ V
                                    for i in range(0, len(Y), 4000)]).astype(np.float32)
        Pref = th.from_numpy(np.vstack([proj(Xf), proj(XA)]))
        def assign(Y):
            out = []; P = proj(Y)
            for i in range(0, len(P), 2000):
                nb = th.cdist(th.from_numpy(P[i:i+2000]), Pref).topk(15, largest=False).indices
                oh = th.zeros(nb.shape[0], K).scatter_add_(1, yl[nb], th.ones(nb.shape, dtype=th.float32))
                out.append(oh.argmax(1).numpy())
            return np.concatenate(out)
        return assign
    assign = build(None)
    lB = assign(XhB)
    def pop_means(Y, lv):
        return {k: Y[lv == k].mean(0) for k in range(K) if (lv == k).sum() >= MINCELL}
    truthM = pop_means(XhB, lB)
    HVG_ASSIGN, HVG_TRUTH, HVG_LAB = {}, {}, {}   # one per distinct 2,000-gene list in this fold (there is one)
    keep_fold = sel[(sel.fold_withheld_day == HOLD) & (sel.kept)]
    for arm, Ys in list(ARMS.items()) + list(ARMS_HVG.items()):
        for si, Y in enumerate(Ys):
            if isinstance(Y, tuple):                       # scNODE and PRESCIENT live in a 2,000-gene space
                _, hv, Yv = Y; full = np.zeros((len(Yv), G), np.float32); full[:, hv] = Yv
                Y = full; space = "scnode2000"; allowed = set(np.array(gnames)[hv])
                key = hv.tobytes()
                if key not in HVG_ASSIGN:
                    HVG_ASSIGN[key] = build(hv)
                    HVG_LAB[key] = HVG_ASSIGN[key](XhB[:, hv])
                    HVG_TRUTH[key] = pop_means(XhB, HVG_LAB[key])
                lv = HVG_ASSIGN[key](Yv); tM = HVG_TRUTH[key]; lmeas = HVG_LAB[key]
            else:
                space = "all"; allowed = None; lv = assign(Y); tM = truthM; lmeas = lB
            M = pop_means(Y, lv)
            for mod in MODULES:
                gl = keep_fold[keep_fold.module == mod].gene.tolist()
                have = [x for x in gl if x in gpos and sd_g[gpos[x]] > 1e-8 and (allowed is None or x in allowed)]
                if not have: continue
                gix = [gpos[x] for x in have]
                for k in sorted(set(M) & set(tM)):
                    sc = float(np.mean((M[k][gix] - mu_g[gix]) / sd_g[gix]))
                    tsc = float(np.mean((tM[k][gix] - mu_g[gix]) / sd_g[gix]))
                    rows.append({"hold": HOLD, "gene_space": space, "population": cl[k],
                                 "n_cells_arm": int((lv == k).sum()), "n_cells_measured": int((lmeas == k).sum()),
                                 "module": mod, "n_genes": len(have), "arm": arm,
                                 "seed": SEEDS[si] if arm == "CellLapse" or len(Ys) > 1 else -1,
                                 "score": round(sc, 4), "truth": round(tsc, 4), "diff": round(sc - tsc, 4)})
    print(f"hold {HOLD} done, {len(rows)} rows so far, {round(time.time()-t0)} s", flush=True)
    del Xfit, XhA, XhB, Xmix, Xnear, ours, ARMS, ARMS_HVG
T = pd.DataFrame(rows); T.to_csv(f"{R}/module_scores_bypop_rows.csv", index=False)
print(f"\n{len(T)} rows -> {R}/module_scores_bypop_rows.csv")
print("populations reached:", ", ".join(sorted(T.population.unique())))
print("\nevery population is reported; cells per population, measured half B:")
# the measured half B is labelled once per gene space, so the counts are reported per space rather than
# collapsed into one table that would silently mix the two labellings
for sp_name in sorted(T.gene_space.unique()):
    print(f"  gene space {sp_name}:")
    print(T[T.gene_space == sp_name].groupby(["hold", "population"]).n_cells_measured.first()
          .unstack().fillna(0).astype(int).to_string())
if notes:
    print("\nNOT INCLUDED, and why:")
    for n in sorted(set(notes)): print("  -", n)
