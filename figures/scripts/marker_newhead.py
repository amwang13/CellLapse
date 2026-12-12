# marker_newhead.py -- replace the earlier-recipe marker tables (OrganoDynaSim_v2/figure_package/data/marker_gene_*.csv, used by
# Fig. 3c,e,f and Extended Data Fig. 3) with the CURRENT recipe R1, same design (blood-vessel organoid, days 0, 6, 14, 21 sequenced,
# days 3, 4, 5, 7 generated; prereg 27.2), seeds 42-44. No training: generated cells are the archived R1 cells
# (interp_gen/sparse/cells/sde/stack_vasc_hold{d}_seed{s}.npz, log1p CP10K over the decoded genes). Measured cells are put in the same
# space with Fold.sspace. Sequenced (anchor) days: the R1 adapter + decoder of each seed reconstruct 6,000 training cells of that day
# (one ZILN draw per cell, the generation code path without the SDE), as the earlier recipe's anchor table did.
# Output: HANDOFF_20261126/RESULTS/marker_newhead/ (same schema as the old tables, plus *_perseed.csv). Scale: log1p CP10K (old: counts).
import os, sys, json, numpy as np, pandas as pd, scipy.sparse as sps, torch as th
os.environ.pop("ISP_DESIGN", None)
K = "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/code"; sys.path.insert(0, K); import isp_common as S
ic, g = S.ic, S.g; sys.path.insert(0, f"{ic.R}/code"); import stack_pipeline as sp
OLD = "/u/project/xyang123/amwang/project/BarbaraCell/OrganoDynaSim_v2/figure_package/data"
OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/marker_newhead"; os.makedirs(OUT, exist_ok=True)
CELLS = f"{g.W}/sparse/cells/sde"; DS = "vasc"; CFG = "R1_D0_6_14_21"; SEEDS = g.SEEDS
th.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8"))); dev = th.device("cpu")
old = pd.read_csv(f"{OLD}/marker_gene_trajectories.csv"); mk = old.drop_duplicates("gene")[["gene_set", "gene"]]
mk2 = pd.read_csv(f"{OLD}/marker_gene_real_by_day.csv").drop_duplicates(["gene_set", "gene"])[["gene_set", "gene"]]   # gene_set x gene pairs (a gene can sit in two sets)
assert S.ANCHORS[DS] == [0, 6, 14, 21]
F = S.SFold(DS, 3); genes = list(F.genes); gi = {x: i for i, x in enumerate(genes)}
miss = sorted(set(mk2.gene) - set(gi)); print("marker genes missing from the decoded genes:", miss, flush=True)
mk2 = mk2[mk2.gene.isin(gi)]; col = np.array([gi[x] for x in mk2.gene])
# measured day means (all cells of each day), scoring space
real = []
for d in S.FULL[DS]:
    idx = np.where(F.day == d)[0]; m = np.asarray(F.sspace(idx)[:, col].mean(0)).ravel()
    real += [dict(day=d, gene_set=s_, gene=x, real_mean=float(v), n_cells=len(idx)) for (s_, x), v in zip(mk2.values, m)]
real = pd.DataFrame(real); real.to_csv(f"{OUT}/marker_gene_real_by_day.csv", index=False); RM = real.pivot_table(index="gene", columns="day", values="real_mean")
sc_mean = RM[0]
# generated days: archived R1 cells
rows = []
for h in S.GEN[DS]:
    Fh = S.SFold(DS, h, counts=False); assert list(Fh.genes) == genes, "decoded genes differ between folds"
    for s in SEEDS:
        Y = sps.load_npz(f"{CELLS}/stack_{DS}_hold{h}_seed{s}.npz"); assert Y.shape[1] == len(genes)
        m = np.asarray(Y[:, col].mean(0)).ravel()
        rows += [dict(config=CFG, held_out_day=h, gene_set=s_, gene=x, seed=s, pred_mean=float(v), true_mean=float(RM.loc[x, h]), sc_mean=float(sc_mean[x]),
                      n_hidden_cells=int((F.day == h).sum()), n_generated_cells=Y.shape[0]) for (s_, x), v in zip(mk2.values, m)]
tr = pd.DataFrame(rows); tr.to_csv(f"{OUT}/marker_gene_trajectories_perseed.csv", index=False)
# sequenced days: reconstruction by the R1 adapter + decoder (no SDE)
C_ = ic.cache(DS); emb = np.load(f"{C_}/{ic.DATASETS[DS]['emb']}", mmap_mode="r"); assert emb.shape[0] == len(F.day)
cfgz = {"ziln_dir": f"{ic.B}/differentiation/scripts"}; arows = []
for s in SEEDS:
    rd = S.rundir(DS, s); m_ = json.load(open(f"{rd}/run_meta.json")); assert m_["train_days"] == [0, 6, 14, 21] and m_.get("recipe") == "R1" and m_["gene_idx"] == list(F.gsel)
    adapter, decoder, _ = sp._load_adapter(cfgz, sp.paths({"output_dir": rd}), dev)
    for d in S.ANCHORS[DS]:
        idx = np.sort(F.perm[d][-g.NSTART:]); S.leak(f"anchor reconstruction D{d} seed {s}", F.day, idx, DS)
        th.manual_seed(7000 + s); Ys = []
        with th.no_grad():
            for i in range(0, len(idx), 1000):
                z = adapter(th.from_numpy(np.asarray(emb[idx[i:i + 1000]], np.float32))); x = sp.ziln_sample(decoder, z).double()
                Ys.append(th.log1p(1e4 * x / x.sum(1, keepdim=True).clamp_min(1e-12))[:, col].float().numpy())
        m = np.vstack(Ys).mean(0)
        arows += [dict(config=CFG, anchor_day=d, gene_set=s_, gene=x, seed=s, pred_mean=float(v), true_mean=float(RM.loc[x, d])) for (s_, x), v in zip(mk2.values, m)]
        print("anchor", d, "seed", s, "done", flush=True)
an = pd.DataFrame(arows); an.to_csv(f"{OUT}/marker_gene_anchor_days_perseed.csv", index=False)
# seed means in the old schema
key = ["config", "held_out_day", "gene_set", "gene"]
tr.groupby(key, sort=False).agg(pred_mean=("pred_mean", "mean"), true_mean=("true_mean", "first"), sc_mean=("sc_mean", "first"), n_hidden_cells=("n_hidden_cells", "first")).reset_index().to_csv(f"{OUT}/marker_gene_trajectories.csv", index=False)
an.groupby(["config", "anchor_day", "gene_set", "gene"], sort=False).agg(pred_mean=("pred_mean", "mean"), true_mean=("true_mean", "first")).reset_index().to_csv(f"{OUT}/marker_gene_anchor_days.csv", index=False)
json.dump({"design": "blood-vessel organoid, days 0/6/14/21 sequenced, 3/4/5/7 generated", "recipe": "R1 (current)", "seeds": SEEDS, "space": "log1p CP10K over the decoded genes",
           "missing_markers": miss, "leakage_audit": {"generated_day_cells_in_training": 0, "anchor_reconstruction_cells_from_generated_days": 0, "generated_cells": "archived R1 cells, training days 0/6/14/21 only"}},
          open(f"{OUT}/marker_newhead.json", "w"), indent=1)
print("MARKER_NEWHEAD_DONE", flush=True)
