#!/usr/bin/env python
"""Write generated single cells, as counts with zeros, for a course the pipeline has already been run on.

    python celllapse/generate_cells.py --config my_config.yaml

`stack_pipeline.py` ends by writing `results/predicted.h5ad`, which holds the analytic mean of
the decoder for every cell: the right object for a gene's average curve over time, and the
wrong one for anything that reads cells, because a mean is positive for every gene in every
cell. This script writes the cells themselves. It reads the same config, the same cache, the
trained adapter and decoder, and the SDE checkpoint the validate stage chose, and draws one
zero-inflated log-normal profile per cell with the pipeline's own sampler, the one behind the
single-cell results of the paper. Nothing is retrained and `stack_pipeline.py` is not modified.

Output: `results/generated_cells.h5ad`
    X                 integer counts (each draw rounded to the nearest integer), sparse
    layers["draw"]    the draws before rounding (zero, or a positive real on the count scale)
    obs["t"]          the time in [0, 1] the cell was generated at
    obs["time_point"] the label of the sequenced time point at that t, if there is one
    obs["role"]       "anchor" (a training target), "held_out" (scored, never trained on) or
                      "prediction" (no measurement exists at this t)
Read it as a sequenced sample: normalise X, cluster, annotate, test for differential expression.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_pipeline as sp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_cells", type=int, default=None, help="cells per requested time (default: n_cells_predict of the config)")
    ap.add_argument("--seed", type=int, default=None, help="sampling seed (default: seed of the config)")
    ap.add_argument("--out", default=None, help="output file (default: <output_dir>/results/generated_cells.h5ad)")
    a = ap.parse_args()
    import anndata as ad, pandas as pd, scipy.sparse as sps, torch as th
    cfg = sp.load_config(a.config); P = sp.paths(cfg); dev = sp._dev()
    if not os.path.exists(P["chosen"]):
        raise SystemExit(f"ERROR: {P['chosen']} missing. Run stack_pipeline.py through the validate stage first; "
                         "this script generates from the checkpoint that stage chose.")
    ck = json.load(open(P["chosen"]))["sde_ckpt"]
    emb, C, tp, info = sp._load_cache(P); genes = info["genes"]
    adapter, decoder, _ = sp._load_adapter(cfg, P, dev); sde = sp._load_sde(ck, dev)
    seed = cfg["seed"] if a.seed is None else a.seed; n = cfg["n_cells_predict"] if a.n_cells is None else a.n_cells
    rng = np.random.default_rng(seed)
    start = min(cfg["anchor_days"], key=lambda d: cfg["_t"][d]); ea = emb[tp == start]
    ea = ea[rng.choice(len(ea), min(n, len(ea)), replace=False)]            # same start-cell rule as stage_predict
    want = {float(cfg["_t"][d]): d for d in cfg["predict_days"]}
    for t in cfg["predict_t"]:
        want.setdefault(float(t), None)
    print(f"generating from '{start}' with {os.path.basename(ck)}; {len(ea)} cells per time; seed {seed}")
    X, draws, obs = [], [], []
    for k, t in enumerate(sorted(want)):
        if not (0.0 <= t <= 1.0):
            raise SystemExit(f"ERROR: requested t={t} is outside [0,1]; the SDE was only trained between the first and last anchor.")
        th.manual_seed(seed * 1000 + k)
        x = sp._predict_at(adapter, decoder, sde, ea, cfg["_t"][start], t, cfg, dev, mode="sample").astype(np.float32)
        lbl = want[t] or next((d for d, v in cfg["_t"].items() if abs(v - t) < 1e-3), None)
        role = "prediction" if lbl is None or (tp == lbl).sum() == 0 else ("anchor" if lbl in cfg["anchor_days"] else "held_out")
        c = np.rint(x); det = (c > 0).mean(0)
        line = (f"  t={t:.4f}  {role:10s} {x.shape[0]} cells | per cell: median total {np.median(c.sum(1)):.0f}, "
                f"median genes detected {np.median((c > 0).sum(1)):.0f}")
        if role != "prediction":
            M = C[tp == lbl]; dm = (M > 0).mean(0)
            line += (f" | measured '{lbl}': {np.median(M.sum(1)):.0f}, {np.median((M > 0).sum(1)):.0f}; "
                     f"detection fraction differs by {100 * np.abs(det - dm).mean():.1f} points per gene on average")
        print(line, flush=True)
        X.append(sps.csr_matrix(c.astype(np.int32))); draws.append(sps.csr_matrix(x))
        obs += [{"t": t, "time_point": "" if lbl is None else str(lbl), "role": role}] * x.shape[0]
    out = ad.AnnData(X=sps.vstack(X).tocsr(), obs=pd.DataFrame(obs, index=[f"gen{i}" for i in range(len(obs))]), var=pd.DataFrame(index=genes))
    out.layers["draw"] = sps.vstack(draws).tocsr()
    out.uns["celllapse_generate"] = {"decode": "one zero-inflated log-normal draw per cell (stack_pipeline.ziln_sample), rounded to the nearest integer in X",
                                     "sde_ckpt": os.path.basename(ck), "start_time_point": str(start), "seed": int(seed),
                                     "anchors": [str(d) for d in cfg["anchor_days"]], "held_out": [str(d) for d in cfg["validate_on"]],
                                     "t_mapping": json.dumps({str(k): float(v) for k, v in cfg["_t"].items()}), "written": time.strftime("%Y-%m-%d %H:%M")}
    f = a.out or os.path.join(P["results"], "generated_cells.h5ad"); os.makedirs(os.path.dirname(f), exist_ok=True); out.write_h5ad(f)
    print(f"wrote {f}: {out.n_obs} cells x {out.n_vars} genes, {100 * (1 - out.X.nnz / (out.n_obs * out.n_vars)):.1f}% zeros")


if __name__ == "__main__":
    main()
