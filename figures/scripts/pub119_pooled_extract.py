# pub119_pooled_extract.py -- registry 119: fig4_pooled_extract.py unchanged except (1) PRESCIENT (KEGG growth, primary, seed 42; its 2,000 genes = the scNODE list)
# added as a population, (2) per-gene exact-zero share stored next to the detection share (zero0). Output vasc_pooled6_pub119.npz; archived npz untouched.
# fig4_pooled_extract.py -- figure data only (no training, no generation). User 11/29: Fig 4 and Fig 1d pool ALL SIX withheld days (3, 4, 5, 6, 7, 14) instead of
# showing day 5 alone. Blood-vessel organoid, seed 42, archived cells of StackOT, Squidiff (official, path_flank_nonoise), OT-CFM, scNODE (official code).
# Per withheld day (as usable_cells_extract.py / fig4b_500_extract.py):
#   measured = half B of the withheld day; tau_g = smallest non-zero value of gene g among training-day cells (all genes)
#   per-gene detection share of every population in its own genes (StackOT, OT-CFM all genes; scNODE its 2,000; Squidiff its 500) -> Fig 1d
#   cell type = one 15-NN classifier on 50 PCs of Squidiff's 500 genes of that fold, trained on measured training-day cells (<= 1,000 per day) + 1,000 cells of half A
#   per cell: label, the 14 dot-plot genes (value; NaN when the method does not output the gene), genes detected of the fold's 500 genes, day
# Output RESULTS/usable_cells/vasc_pooled6.npz
import sys, numpy as np, scipy.sparse as sp_
sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/code"); import igen_common as g
from sklearn.neighbors import KNeighborsClassifier
DS, SD = "vasc", 42; R = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/usable_cells/"
DOT = ["KDR", "CDH5", "PECAM1", "TIE1", "FLT1", "MEF2C", "SOX17", "KRT19", "KRT8", "PDGFRB", "PAX3", "SOX2", "POU5F1", "LIN28A"]
M = ["Measured", "StackOT", "Squidiff", "OT-CFM", "scNODE", "PRESCIENT"]; cells = {m: {k: [] for k in ("day", "label", "dot", "ndet")} for m in M}; det = {}
for HOLD in [3, 4, 5, 6, 7, 14]:
    F = g.Fold(DS, HOLD); G = F.G; genes = list(F.genes); SQB = f"{g.W}/scratch_backup_20261128/interp_gen_sq/g500/{DS}_hold{HOLD}/"; G5 = np.load(SQB + "aux.npz", allow_pickle=True)["hvg"]
    tau = np.full(G, np.inf)
    for d in F.DAYS:
        if d == HOLD: continue
        cs = F.sspace(np.where(F.day == d)[0]).tocsc(); nz = np.diff(cs.indptr) > 0; mn = np.full(G, np.inf); mn[nz] = np.minimum.reduceat(cs.data, cs.indptr[:-1][nz]); tau = np.minimum(tau, mn)
    assert np.isfinite(tau).all(); tau = tau.astype(np.float32)
    dense = lambda idx: np.asarray(F.sspace(idx).todense(), dtype=np.float32)
    hp = F.perm[HOLD]; nA = len(hp) // 2; hA, hB = hp[:nA], hp[nA:]
    zs = np.load(f"{g.W}/gen/scnode/scnode_{DS}_hold{HOLD}.npz"); hv = np.asarray(zs["hvg"]).astype(int); z = np.load(f"{g.W}/gen/cfm/cfm_{DS}_hold{HOLD}.npz")
    zp = np.load(f"{g.W}/gen/prescient/prescient_kegg_{DS}_hold{HOLD}_seed{SD}.npz"); assert np.array_equal(np.asarray(zp["hvg"]).astype(int), hv)
    pop = {"Measured": (dense(hB), np.arange(G)), "StackOT": (np.asarray(sp_.load_npz(f"{g.W}/stack_cells/stack_{DS}_hold{HOLD}_seed{SD}.npz").todense(), dtype=np.float32), np.arange(G)),
           "Squidiff": (np.load(SQB + f"seed{SD}/gen2.npz")["path_flank_nonoise"].astype(np.float32), np.asarray(G5).astype(int)),
           "OT-CFM": ((z[f"seed{SD}"] @ z["components"] + z["mean"]).astype(np.float32), np.arange(G)), "scNODE": (zs[f"seed{SD}"].astype(np.float32), hv),
           "PRESCIENT": (zp["Y"].astype(np.float32), hv)}
    lab = np.array(F.lab_all); tr = np.concatenate([F.perm[d][:1000] for d in F.train_days]); Xtr = dense(tr)[:, G5]; XA = dense(hA[:1000])[:, G5]; mu = Xtr.mean(0)
    V = np.linalg.svd(Xtr - mu, full_matrices=False)[2][:50].T; P = lambda X: (X - mu) @ V
    knn = KNeighborsClassifier(15).fit(np.vstack([P(Xtr), P(XA)]), np.r_[lab[tr], lab[hA[:1000]]])
    for m, (Y, gi) in pop.items():
        pos = {int(j): i for i, j in enumerate(gi)}; assert all(int(j) in pos for j in G5), m
        Y5 = Y[:, [pos[int(j)] for j in G5]]; t = tau[gi]
        det[f"{m}|{HOLD}|gidx"] = gi; det[f"{m}|{HOLD}|det"] = (Y >= t).mean(0).astype(np.float32); det[f"{m}|{HOLD}|zero0"] = (Y == 0).mean(0).astype(np.float32); det[f"{m}|{HOLD}|n"] = len(Y)
        D = np.full((len(Y), len(DOT)), np.nan, np.float32)
        for k, x in enumerate(DOT):
            j = genes.index(x)
            if j in pos: D[:, k] = Y[:, pos[j]]
        cells[m]["day"].append(np.full(len(Y), HOLD, np.int16)); cells[m]["label"].append(knn.predict(P(Y5))); cells[m]["dot"].append(D); cells[m]["ndet"].append((Y5 >= tau[G5]).sum(1).astype(np.int16))
        print(HOLD, m, Y.shape, "median genes detected of 500:", int(np.median(cells[m]["ndet"][-1])), flush=True)
    det[f"tau|{HOLD}"] = tau; det[f"G5|{HOLD}"] = np.asarray(G5)
    del F, pop
out = {"dot_genes": np.array(DOT), "genes": np.array(genes), **det}
for m in M:
    for k, v in cells[m].items(): out[f"{m}|{k}"] = np.concatenate(v)
np.savez_compressed(R + "vasc_pooled6_pub119.npz", **out); print("saved", R + "vasc_pooled6_pub119.npz", flush=True)
