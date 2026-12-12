# ds133_extract_seeds.py -- registry 133: per-cell values of the 14 lineage genes of Fig. 2d for every method, withheld day and seed (42, 43, 44); figure data only,
# no training, no generation. Same sources, same tau and same measured half B as pub119_pooled_extract.py (seed 42 of this file must reproduce vasc_pooled6_pub119.npz).
import sys, numpy as np, scipy.sparse as sp_
sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/code"); import igen_common as g
DS = "vasc"; R = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/downstream133/"
DOT = ["KDR", "CDH5", "PECAM1", "TIE1", "FLT1", "MEF2C", "SOX17", "KRT19", "KRT8", "PDGFRB", "PAX3", "SOX2", "POU5F1", "LIN28A"]; out = {"dot_genes": np.array(DOT)}
for HOLD in [3, 4, 5, 6, 7, 14]:
    F = g.Fold(DS, HOLD); G = F.G; genes = list(F.genes); SQB = f"{g.W}/scratch_backup_20261128/interp_gen_sq/g500/{DS}_hold{HOLD}/"; G5 = np.asarray(np.load(SQB + "aux.npz", allow_pickle=True)["hvg"]).astype(int)
    meta = list(np.load(f"{g.W}/stack_cells/stack_{DS}_hold{HOLD}_seed42_meta.npz", allow_pickle=True)["genes"]); assert meta == genes, "gene order of the cell file differs from the fold"
    J = np.array([genes.index(x) for x in DOT]); tau = np.full(G, np.inf)
    for d in F.DAYS:
        if d == HOLD: continue
        cs = F.sspace(np.where(F.day == d)[0]).tocsc(); nz = np.diff(cs.indptr) > 0; mn = np.full(G, np.inf); mn[nz] = np.minimum.reduceat(cs.data, cs.indptr[:-1][nz]); tau = np.minimum(tau, mn)
    out[f"tau|{HOLD}"] = tau[J].astype(np.float32)
    hp = F.perm[HOLD]; nA = len(hp) // 2; hA, hB = hp[:nA], hp[nA:]
    out[f"Measured|{HOLD}|B"] = np.asarray(F.sspace(hB)[:, J].todense(), dtype=np.float32); out[f"Measured|{HOLD}|A"] = np.asarray(F.sspace(hA)[:, J].todense(), dtype=np.float32)
    zs = np.load(f"{g.W}/gen/scnode/scnode_{DS}_hold{HOLD}.npz"); hv = np.asarray(zs["hvg"]).astype(int); z = np.load(f"{g.W}/gen/cfm/cfm_{DS}_hold{HOLD}.npz")
    def take(Y, gi):
        pos = {int(j): i for i, j in enumerate(gi)}; D = np.full((len(Y), len(DOT)), np.nan, np.float32)
        for k, j in enumerate(J):
            if int(j) in pos: D[:, k] = Y[:, pos[int(j)]]
        return D
    for SD in (42, 43, 44):
        out[f"StackOT|{HOLD}|{SD}"] = np.asarray(sp_.load_npz(f"{g.W}/stack_cells/stack_{DS}_hold{HOLD}_seed{SD}.npz")[:, J].todense(), dtype=np.float32)
        out[f"Squidiff|{HOLD}|{SD}"] = take(np.load(SQB + f"seed{SD}/gen2.npz")["path_flank_nonoise"].astype(np.float32), G5)
        C = z["components"][:, J]; out[f"OT-CFM|{HOLD}|{SD}"] = (z[f"seed{SD}"] @ C + z["mean"][J]).astype(np.float32)
        out[f"scNODE|{HOLD}|{SD}"] = take(zs[f"seed{SD}"].astype(np.float32), hv)
        zp = np.load(f"{g.W}/gen/prescient/prescient_kegg_{DS}_hold{HOLD}_seed{SD}.npz"); assert np.array_equal(np.asarray(zp["hvg"]).astype(int), hv); out[f"PRESCIENT|{HOLD}|{SD}"] = take(zp["Y"].astype(np.float32), hv)
        print(HOLD, SD, {m: out[f"{m}|{HOLD}|{SD}"].shape for m in ("StackOT", "Squidiff", "OT-CFM", "scNODE", "PRESCIENT")}, flush=True)
    del F
np.savez_compressed(R + "vasc_dot14_seeds.npz", **out)
Z = np.load("/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/usable_cells/vasc_pooled6_pub119.npz", allow_pickle=True); assert list(Z["dot_genes"]) == DOT
for m in ("StackOT", "Squidiff", "OT-CFM", "scNODE", "PRESCIENT"):
    for d in (3, 14):
        a = Z[f"{m}|dot"][Z[f"{m}|day"] == d]; b = out[f"{m}|{d}|42"]; assert a.shape == b.shape and np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-4), (m, d)
a = Z["Measured|dot"][Z["Measured|day"] == 5]; assert np.allclose(a, out["Measured|5|B"]); print("seed 42 reproduces the archived file; saved", flush=True)
