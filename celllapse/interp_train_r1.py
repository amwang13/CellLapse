# interp_train_r1.py DS HOLD INNER SEED [S_STEPS] -- revision R1 (interp_recipe.md section 6.2, item 1): the SDE is trained on
# temporally ADJACENT training-day pairs only. The adapter + ZILN decoder of the corresponding v1 run are reused unchanged
# (same seed, same training days); only the SDE is retrained. stage_sde of the delivered, md5-pinned pipeline is still CALLED;
# the single change is that the random index it uses to pick a day pair is restricted to adjacent pairs.
import os, sys, json, time, hashlib, numpy as np, pandas as pd, torch as th
os.environ.setdefault("I2_TAG", "_r1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import interp_common as ic
DS, HOLD, INNER, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); S_STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else ic.S_STEPS
assert hashlib.md5(open(f"{ic.R}/code/stack_pipeline.py", "rb").read()).hexdigest() == ic.PIPE_MD5, "pipeline changed"
import stack_pipeline as sp
D = ic.DATASETS[DS]; DAYS = D["days"]; assert HOLD in ic.interior(DS) and (INNER < 0 or INNER == ic.inner_day(DS, HOLD))
excl = [HOLD] + ([INNER] if INNER >= 0 else []); train_days = [d for d in DAYS if d not in excl]; lab = lambda d: f"D{d}"
run = ic.run_dir(DS, HOLD, INNER, SEED); os.makedirs(f"{run}/runs", exist_ok=True); C_ = ic.cache(DS)
v1 = f"{ic.R}/runs/{DS}/hold{HOLD}_{'outer' if INNER < 0 else 'in' + str(INNER)}_seed{SEED}"; assert v1 != run
try: os.mkdir(f"{run}/LOCK")
except FileExistsError: print("CLAIMED_ELSEWHERE", run, flush=True); sys.exit(0)
src = f"{v1}/runs/adapter_decoder.pt"; assert os.path.exists(src), "v1 adapter missing: " + src
th.load(src, map_location="cpu", weights_only=False)                       # integrity check before use
if not os.path.exists(f"{run}/runs/adapter_decoder.pt"): os.symlink(src, f"{run}/runs/adapter_decoder.pt")
m1 = json.load(open(f"{v1}/run_meta.json")); assert m1["train_days"] == train_days and m1["seed"] == SEED
obs = pd.read_csv(f"{C_}/obs.csv", index_col=0); day = obs["day"].values.astype(int); tr = np.where(~np.isin(day, excl))[0]
emb = np.ascontiguousarray(np.load(f"{C_}/{D['emb']}", mmap_mode="r")[tr], dtype=np.float32); tp = np.array([lab(d) for d in day[tr]])
info = {"genes": m1["genes"], "emb_dim": int(emb.shape[1])}
cfg = {"seed": SEED, "anchor_days": [lab(d) for d in train_days], "_t": {lab(d): d / D["tmax"] for d in DAYS}, "_order": [lab(d) for d in train_days],
       "validate_on": [], "lr": 1e-3, "sde_steps": S_STEPS, "sde_batch": 128, "sde_int_steps": 80, "sde_save_every": 2000,
       "ziln_dir": f"{ic.B}/differentiation/scripts", "output_dir": run}
P = sp.paths(cfg); sp._load_cache = lambda P_: (emb, None, tp, info)
anc = cfg["anchor_days"]; pairs = [(i, j) for i in anc for j in anc if cfg["_t"][j] > cfg["_t"][i]]          # the pipeline's own pair list, same order
adj = [k for k, (i, j) in enumerate(pairs) if anc.index(j) == anc.index(i) + 1]; assert len(adj) == len(anc) - 1
class _Rand:
    def randint(self, *a, **k):
        if len(a) == 1 and not k and a[0] == len(pairs): return adj[np.random.randint(len(adj))]
        return np.random.randint(*a, **k)
    def __getattr__(self, n): return getattr(np.random, n)
class _NP:
    random = _Rand()
    def __getattr__(self, n): return getattr(np, n)
sp.np = _NP()
json.dump({"ds": DS, "hold": HOLD, "inner": INNER, "seed": SEED, "recipe": "R1", "adapter_from": src, "genes": m1["genes"], "gene_idx": m1["gene_idx"], "train_days": train_days,
           "adjacent_pairs": [pairs[k] for k in adj], "n_all_pairs": len(pairs), "sde_steps": S_STEPS, "adapter_steps": m1["adapter_steps"], "node": os.uname().nodename,
           "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": th.__version__}, open(f"{run}/run_meta.json", "w"))
lf = open(os.path.join(run, "pipeline.log"), "a")
sp.log(f"INTERP-R1 ds={DS} hold=D{HOLD} inner={INNER} seed={SEED} cells={len(tr)} sde={S_STEPS} node={os.uname().nodename} adjacent pairs only: {[pairs[k] for k in adj]}", lf)
th.set_num_threads(int(os.environ.get("SDE_THREADS", "4")))
if os.environ.get("SDE_DEVICE", "cpu") == "cpu": sp._dev = lambda: th.device("cpu")
t1 = time.time(); sp.stage_sde(cfg, P, lf)
sp.log(f"  sde stage wall {(time.time()-t1)/60:.1f} min\nTRAIN_DONE", lf)
