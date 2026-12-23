#!/usr/bin/env python
"""Write generated single cells for a course the pipeline has already been trained on.

    python celllapse/generate_cells.py --config my_config.yaml

This is the generation of the paper (paper/interp_score2.py, function `generate`): for each
requested time, the measured cells of the nearest PRECEDING training time point are passed
through the adapter, advanced by the latent SDE (80 Euler-Maruyama steps, the checkpoint at the
last training step) and decoded with ONE zero-inflated log-normal draw per cell. No cell-type
label, no target composition and no weighting is used: which cell types appear, and in what
proportion, is an output. Nothing is retrained.

`stack_pipeline.py` also writes `results/predicted.h5ad`, which holds the analytic MEAN of the
decoder for every cell. That object is for a gene's average curve over time only; a mean is
positive for every gene in every cell. Use the file written here for anything that reads cells.

Every time in predict_days and predict_times is generated, and so is every held-out time point
of validate_on, so that it can be compared with the cells measured there.

Output: `results/generated_cells.h5ad`
    X                       one draw per cell: exact zeros, or positive values on the scale of
                            counts. NOT rounded, as in the paper. Normalise it as you would counts.
    layers["rounded"]       the same draws rounded to the nearest integer, for tools that insist
                            on integers. Rounding turns values below 0.5 into extra zeros.
    obs["time"], obs["t"]   the requested time in the unit of time_points, and as model time
    obs["time_point"]       the label of the sequenced time point at that time, if there is one
    obs["role"]             "anchor" (a training time point), "held_out" (sequenced, never
                            trained on) or "prediction" (nothing was sequenced at this time)
    obs["start_time_point"] the training time point the cell was generated from
    obs["start_cell"]       the barcode of the measured cell it started from
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_pipeline as sp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_cells", type=int, default=None, help="start cells per requested time (default: n_cells_predict of the config, 6000 in the paper; 0 = every cell of the start time point)")
    ap.add_argument("--seed", type=int, default=None, help="seed of the SDE noise and of the decoder draw (default: seed of the config); the start cells do not depend on it")
    ap.add_argument("--device", default="cpu", help="cpu (default, as in the paper) or cuda")
    ap.add_argument("--out", default=None, help="output file (default: <output_dir>/results/generated_cells.h5ad)")
    a = ap.parse_args()
    import anndata as ad, pandas as pd, scipy.sparse as sps, torch as th
    cfg = sp.load_config(a.config); P = sp.paths(cfg); dev = th.device(a.device)
    ck = sp._final_ckpt(cfg, P)
    emb, C, tp, info = sp._load_cache(P); genes = info["genes"]; cells = sp._load_cells(P)
    adapter, decoder, _ = sp._load_adapter(cfg, P, dev); sde = sp._load_sde(ck, dev)
    seed = cfg["seed"] if a.seed is None else a.seed; n = cfg["n_cells_predict"] if a.n_cells is None else a.n_cells
    want = sp._requested_times(cfg); start_idx = {}
    print(f"checkpoint {os.path.basename(ck)}; seed {seed}; one draw per cell, not rounded")
    X, obs = [], []
    for t in sorted(want):
        st = sp._start_anchor(cfg, t)
        if st not in start_idx: start_idx[st] = sp._start_cells(cfg, tp, st, n)   # the same measured cells whatever the seed, as in the paper
        idx = start_idx[st]
        with th.no_grad():                                                   # seeds as in the paper's scorer: 1000 + seed before the integration, 7000 + seed before decoding
            z0 = adapter(th.from_numpy(emb[idx]).to(dev))
            th.manual_seed(1000 + seed); np.random.seed(1000 + seed)
            z = sp.integrate(sde, z0, cfg["_t"][st], t, cfg["sde_int_steps"])
            th.manual_seed(7000 + seed)
            x = np.vstack([sp.ziln_sample(decoder, z[i:i + 1000]).cpu().numpy() for i in range(0, len(idx), 1000)]).astype(np.float32)
        lbl = want[t] or next((d for d, v in cfg["_t"].items() if abs(v - t) < 1e-6), None)
        role = "prediction" if lbl is None or (tp == lbl).sum() == 0 else ("anchor" if lbl in cfg["anchor_days"] else "held_out")
        line = (f"  time {t * cfg['_tmax']:g}  {role:10s} from {st}: {x.shape[0]} cells | per cell: median total {np.median(x.sum(1)):.0f}, "
                f"median genes detected {np.median((x > 0).sum(1)):.0f}")
        if role != "prediction":
            M = C[tp == lbl]
            line += (f" | measured '{lbl}': {np.median(M.sum(1)):.0f}, {np.median((M > 0).sum(1)):.0f}; "
                     f"detection fraction differs by {100 * np.abs((x > 0).mean(0) - (M > 0).mean(0)).mean():.1f} points per gene on average")
        print(line, flush=True)
        X.append(sps.csr_matrix(x))
        obs.append(pd.DataFrame({"time": t * cfg["_tmax"], "t": t, "time_point": "" if lbl is None else str(lbl), "role": role,
                                 "start_time_point": str(st), "start_cell": cells[idx]}))
    obs = pd.concat(obs, ignore_index=True); obs.index = [f"gen{i}" for i in range(len(obs))]
    out = ad.AnnData(X=sps.vstack(X).tocsr(), obs=obs, var=pd.DataFrame(index=genes))
    r = out.X.copy(); r.data = np.rint(r.data); r.eliminate_zeros(); out.layers["rounded"] = r
    out.uns["celllapse_generate"] = {"decode": "one zero-inflated log-normal draw per cell (ziln_sample, clamp 200), not rounded",
                                     "start_rule": "measured cells of the nearest preceding training time point",
                                     "sde_ckpt": os.path.basename(ck), "sde_int_steps": int(cfg["sde_int_steps"]), "seed": int(seed),
                                     "anchors": [str(d) for d in cfg["anchor_days"]], "held_out": [str(d) for d in cfg["validate_on"]],
                                     "written": time.strftime("%Y-%m-%d %H:%M")}
    f = a.out or os.path.join(P["results"], "generated_cells.h5ad"); os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True); out.write_h5ad(f)
    print(f"wrote {f}: {out.n_obs} cells x {out.n_vars} genes, {100 * (1 - out.X.nnz / (out.n_obs * out.n_vars)):.1f}% zeros")


if __name__ == "__main__":
    main()
