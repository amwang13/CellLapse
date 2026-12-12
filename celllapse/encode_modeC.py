# encode_modeC.py DS -- Stack-Large embeddings with end-day-only context ("Mode C", script 25_modeC_full_reencode.py):
#   end days (first, last): pure sets of [128 first, 128 last];  every interior day d: sets of [64 first, 64 last, 128 query_d];
#   embeddings of cells that appear more than once are averaged. Input = raw integer counts (Stack takes log1p internally).
# Interior-day cells therefore never share an encoder context with cells of any other interior day -> strict for every
# interior leave-one-day-out fold (outer and inner). The model is loaded once (as in encode_strict.py of the earlier round,
# whose gate reproduced the cached vascular Mode C embedding to 6e-5).
import os, sys, time, numpy as np, pandas as pd, scanpy as sc, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import interp_common as ic
DS = sys.argv[1]; assert DS == "ie"; C = ic.cache(DS); B = ic.B
CK = f"{B}/stack_model/bc_large.ckpt"; GL = f"{B}/stack_model/basecount_1000per_15000max.pkl"
from stack.cli.embedding import _load_model, _resolve_device
dev = "cuda" if torch.cuda.is_available() else "cpu"; model = _load_model(CK, _resolve_device(dev))
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "n_cells per set", model.n_cells, flush=True)
adata = sc.read_h5ad(f"{C}/inner_ear_full_counts.h5ad"); days = adata.obs["day"].astype(int).values
DAYS = ic.DATASETS[DS]["days"]; FIRST, LAST = DAYS[0], DAYS[-1]; tmp = f"{C}/_tmp_enc_{os.getpid()}.h5ad"; SEED = 42
def enc(rows):
    adata[rows].copy().write_h5ad(tmp)
    e, _ = model.get_latent_representation(adata_path=tmp, genelist_path=GL, gene_name_col=None, batch_size=1,
                                           show_progress=False, num_workers=2, random_state=0)
    os.remove(tmp); return np.asarray(e, np.float32)
out = np.full((adata.n_obs, 1600), np.nan, np.float32); t0 = time.time()
f_idx, l_idx = np.where(days == FIRST)[0], np.where(days == LAST)[0]; nf, nl = len(f_idx), len(l_idx)
rng = np.random.default_rng(SEED); fo, lo = rng.permutation(nf), rng.permutation(nl)
ef, el = np.zeros((nf, 1600), np.float32), np.zeros((nl, 1600), np.float32); cf, cl = np.zeros(nf, np.int32), np.zeros(nl, np.int32)
def take(order, start, k):
    n = len(order); s = order[start % n: start % n + k]
    return s if len(s) == k else np.concatenate([s, order[:k - len(s)]])
for bi in range((max(nf, nl) + 127) // 128):
    fb, lb = take(fo, bi * 128, 128), take(lo, bi * 128, 128)
    e = enc(np.concatenate([f_idx[fb], l_idx[lb]])); np.add.at(ef, fb, e[:128]); np.add.at(cf, fb, 1); np.add.at(el, lb, e[128:]); np.add.at(cl, lb, 1)
assert cf.min() >= 1 and cl.min() >= 1; out[f_idx] = ef / cf[:, None]; out[l_idx] = el / cl[:, None]
print(f"end days D{FIRST} ({nf}) + D{LAST} ({nl}): {time.time()-t0:.0f}s", flush=True)
for d in DAYS[1:-1]:
    q_idx = np.where(days == d)[0]; nq = len(q_idx); rng = np.random.default_rng(SEED + d)
    qo = rng.permutation(nq); fo, lo = rng.permutation(nf), rng.permutation(nl)
    acc = np.zeros((nq, 1600), np.float32); cnt = np.zeros(nq, np.int32)
    for bi in range((nq + 127) // 128):
        sl = qo[bi * 128: bi * 128 + 128]
        if len(sl) < 128: sl = np.concatenate([sl, qo[:128 - len(sl)]])
        e = enc(np.concatenate([f_idx[take(fo, bi * 64, 64)], l_idx[take(lo, bi * 64, 64)], q_idx[sl]]))
        np.add.at(acc, sl, e[128:]); np.add.at(cnt, sl, 1)
    assert cnt.min() >= 1; out[q_idx] = acc / cnt[:, None]
    print(f"day {d}: {nq} cells, {time.time()-t0:.0f}s", flush=True)
assert np.isfinite(out).all(); np.save(f"{C}/emb_modeC_{dev}.npy", out)
# sanity (not a gate: the 3k embedding used randomly drawn anchors per set): cosine to the archived 3,000-cell Mode C embedding
try:
    a3 = sc.read_h5ad(f"{B}/data/inner_ear_organoid/inner_ear_3k.h5ad", backed="r"); e3 = np.load(f"{B}/data/inner_ear_organoid/inner_ear_3k_stack_emb_modeC.npy")
    pos = pd.Series(np.arange(adata.n_obs), index=adata.obs_names); ii = pos.reindex(a3.obs_names).values; ok = ~np.isnan(ii)
    x, y = out[ii[ok].astype(int)], e3[ok]; nz = np.abs(y).sum(1) > 0; x, y = x[nz], y[nz]
    c_ = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
    print(f"cosine to archived 3k Mode C embedding: n={len(c_)} median {np.median(c_):.4f} p05 {np.percentile(c_,5):.4f}", flush=True)
except Exception as ex:
    print("3k sanity skipped:", repr(ex))
print("ENC_DONE", flush=True)
