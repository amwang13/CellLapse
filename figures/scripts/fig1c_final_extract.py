# fig1c_final_extract.py -- the data behind the new Fig. 1c, computed once so every number in the panel
# comes from the same cells.
#
# For each withheld day of the blood-vessel course the measured cells of the day are split in half; half B
# is drawn ONCE (1,500 cells) and that one draw is reused for every population of that day. The published
# extractor redrew the measured cells inside its per-method loop, so its panels did not even share their
# measured cells; that is fixed here.
# Each population is compared with those measured cells in its own pairwise space: Squidiff's 500 genes,
# per-gene z-score over the pair clipped at 10, 50 principal components. A pairwise space resolves the
# generators better than one space shared by all of them, which spends its axes separating the most
# distant population from the rest.
#   reach  = share of the measured cells with a cell of that population within the 95th percentile of the
#            distances between measured cells themselves
#   mixing = share of a cell's 15 nearest cells that come from the other population; 0.5 when the two are
#            indistinguishable, 0 when they are fully separate
# For the day shown in the figure, each pair is also embedded by UMAP and the four embeddings are brought
# onto the first panel's measured cells by a similarity alignment (rotation, reflection, scale,
# translation) fitted ONLY on the measured cells, which all panels share. A similarity transform leaves
# every distance ratio inside a panel unchanged, so no comparison is altered; it removes only the
# arbitrary orientation each UMAP run produces, so the measured cells look alike across panels. The
# residual disparity is recorded per panel: alignment cannot undo non-linear differences between runs,
# and the panels are not claimed to be identical.
import sys, numpy as np, scipy.sparse as sp_, pandas as pd, umap
sys.path.insert(0, "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/code"); import igen_common as g
from sklearn.neighbors import NearestNeighbors
DS, SD, N, K = "vasc", 42, 1500, 15
SHOW = 5; DAYS = [3, 4, 5, 6, 7, 14]
RV = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/REVISION_20261208/"
CEIL = "Measured, other half"
ORDER = [CEIL, "CellLapse", "OT-CFM", "scNODE"]

def align(A, B, R):
    """Similarity transform taking A onto R, applied to A and B. Fitted on the measured cells only."""
    a0, r0 = A.mean(0), R.mean(0); Ac, Rc = A - a0, R - r0
    U_, s_, Vt = np.linalg.svd(Ac.T @ Rc); Q = U_ @ Vt
    sc = s_.sum() / (Ac ** 2).sum()
    disp = 1 - (s_.sum() / (np.sqrt((Ac ** 2).sum()) * np.sqrt((Rc ** 2).sum()))) ** 2
    return (Ac @ Q) * sc + r0, (B - a0) @ Q * sc + r0, float(disp)

rows = []; out = {}; REF_SHOW = None
for HOLD in DAYS:
    F = g.Fold(DS, HOLD); rs = np.random.RandomState(0)
    SQB = f"{g.W}/scratch_backup_20261128/interp_gen_sq/g500/{DS}_hold{HOLD}/"
    G5 = np.load(SQB + "aux.npz", allow_pickle=True)["hvg"]
    dense = lambda i: np.asarray(F.sspace(i).todense(), dtype=np.float32)[:, G5]
    zs = np.load(f"{g.W}/gen/scnode/scnode_{DS}_hold{HOLD}.npz")
    pos = {int(x): i for i, x in enumerate(zs["hvg"])}; col = [pos[int(x)] for x in G5]
    zc = np.load(f"{g.W}/gen/cfm/cfm_{DS}_hold{HOLD}.npz")
    hp = F.perm[HOLD]; nA = len(hp) // 2; XA = dense(hp[:nA]); XB = dense(hp[nA:])
    sub = lambda X: X[rs.choice(len(X), min(N, len(X)), replace=False)]
    MEAS = sub(XB)                                   # ONE draw, reused by every population of this day
    POP = {CEIL: sub(XA),
           "CellLapse": sub(np.asarray(sp_.load_npz(f"{g.W}/stack_cells/stack_{DS}_hold{HOLD}_seed{SD}.npz")
                                       .todense(), dtype=np.float32)[:, G5]),
           "OT-CFM": sub((zc[f"seed{SD}"] @ zc["components"] + zc["mean"]).astype(np.float32)[:, G5]),
           "scNODE": sub(zs[f"seed{SD}"].astype(np.float32)[:, col])}
    REF = None
    for k in ORDER:
        Y = POP[k]
        P = np.vstack([MEAS, Y]); mu = P.mean(0); sd = P.std(0); sd[sd == 0] = 1
        S = np.clip((P - mu) / sd, -10, 10); S = S - S.mean(0)
        PC = S @ np.linalg.svd(S, full_matrices=False)[2][:50].T
        A, B = PC[:len(MEAS)], PC[len(MEAS):]
        r = float(np.percentile(NearestNeighbors(n_neighbors=2).fit(A)
                                .kneighbors(A, return_distance=True)[0][:, 1], 95))
        reach = float((NearestNeighbors(n_neighbors=1).fit(B)
                       .kneighbors(A, return_distance=True)[0][:, 0] <= r).mean())
        Zc = np.vstack([A, B]); lab = np.r_[np.zeros(len(A)), np.ones(len(B))]
        nb = NearestNeighbors(n_neighbors=K + 1).fit(Zc).kneighbors(Zc, return_distance=False)[:, 1:]
        mix = float((lab[nb] != lab[:, None]).mean())
        disp = np.nan
        if HOLD == SHOW:
            E = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(PC)
            Em, Eg = E[:len(MEAS)], E[len(MEAS):]
            if REF is None: REF = Em; disp = 0.0
            else: Em, Eg, disp = align(Em, Eg, REF)
            out[f"{k}|meas"] = Em.astype(np.float32); out[f"{k}|gen"] = Eg.astype(np.float32)
        rows.append(dict(day=HOLD, panel=k, reach=round(reach, 4), mixing=round(mix, 4),
                         alignment_disparity=round(disp, 3) if disp == disp else ""))
    if HOLD == SHOW: REF_SHOW = REF          # REF is per-day; keep the shown day's reference
    print("day", HOLD, "done", flush=True)
out["reference_measured"] = REF_SHOW.astype(np.float32)
np.savez_compressed(RV + "RESULTS/fig1c_final.npz", **out)
T = pd.DataFrame(rows); T.to_csv(RV + "RESULTS/fig1c_final.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== reach"); print(T.pivot_table(index="day", columns="panel", values="reach").round(3).to_string())
print("\n=== mixing"); print(T.pivot_table(index="day", columns="panel", values="mixing").round(3).to_string())
print("\n=== day", SHOW); print(T[T.day == SHOW].to_string(index=False))
