#!/usr/bin/env python
"""
CellLapse time-course pipeline: train on YOUR data, then generate time points you did not sequence.

    your cells (RAW COUNTS)
        |  Stack-Large encoder, FROZEN (bc_large.ckpt, 217M parameters)   [stage: encode]
        v
    1,600-D embedding
        |  adapter  1,600 -> 60                                           [stage: train]
        v
    60-D latent  ----  latent SDE between ADJACENT sequenced time points   [stage: sde]
        |  zero-inflated log-normal (ZILN) count decoder
        v
    generated cells at any time between your first and last time point   [stage: predict]

Only the adapter, the SDE and the count decoder are trained on your data.

THIS FILE RUNS THE RECIPE OF THE PAPER. Every default below is the setting the paper used:

    encode    raw counts go to the encoder (it applies log1p itself). Cells of the first and last
              time point are embedded in sets of 128 + 128; cells of every other time point in sets
              of 64 first + 64 last + 128 of their own. A time point you hold out therefore never
              shares an encoder context with another interior time point.
    train     adapter + decoder, 40,000 steps.
    sde       40,000 steps, on pairs of ADJACENT training time points only.
    validate  the checkpoint at the last step is used. Held-out time points are scored with it and
              are never used to choose anything.
    predict   each requested time is generated from the measured cells of the nearest PRECEDING
              training time point (up to 6,000 cells).

Usage:
    python stack_pipeline.py --make_config              # write a template, then edit it
    python stack_pipeline.py --config my.yaml           # run everything
    python stack_pipeline.py --config my.yaml --only validate,predict
    python generate_cells.py --config my.yaml           # the generated cells, as counts with zeros

The first and the last sequenced time point must both be training time points: the model fills in
between sequenced days and does not go past them.

celllapse/paper/stack_pipeline.py is the byte-identical file the paper's own scripts
(interp_train_r1.py, interp_score2.py) import and check by md5. This file differs from it only in
that the paper's settings, which those scripts apply from outside, are built in here.
"""
import argparse
import json
import os
import sys
import time

import hashlib
import importlib.util

import numpy as np
import torch as th
from torch.optim import AdamW

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------- the paper's engine
# The model, its losses, the adapter/decoder training loop, the integrator and the two decoders
# are NOT re-implemented here. They are imported from celllapse/paper/stack_pipeline.py, the file
# every result in the paper was produced with, and its md5 is checked on import. What this file
# adds is what the paper's own scripts apply around that engine: the encoding, the adjacent-pair
# rule for the SDE, the fixed last checkpoint, and generation from the nearest preceding day.
PIPE_MD5 = "1d38dbc85d1a0b66d19dae3936f8f05d"
_ENGINE = os.path.join(HERE, "paper", "stack_pipeline.py")
if hashlib.md5(open(_ENGINE, "rb").read()).hexdigest() != PIPE_MD5:
    raise SystemExit(f"ERROR: {_ENGINE} is not the file the paper used (md5 mismatch). "
                     f"Restore it from the repository; do not edit it.")
_spec = importlib.util.spec_from_file_location("celllapse_paper_engine", _ENGINE)
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)

STACK_DIM, Z_DIM, DECODE_CLAMP = engine.STACK_DIM, engine.Z_DIM, engine.DECODE_CLAMP
log, paths, _dev = engine.log, engine.paths, engine._dev
Adapter, BellSDE, integrate = engine.Adapter, engine.BellSDE, engine.integrate
ziln_sample, ziln_mean = engine.ziln_sample, engine.ziln_mean
_load_cache, _engine_stage_train, _load_adapter = engine._load_cache, engine.stage_train, engine._load_adapter
_sde_ckpts, _load_sde, _predict_at = engine._sde_ckpts, engine._load_sde, engine._predict_at

TEMPLATE = """\
# ---------------------------------------------------------------------------
# CellLapse time-course config.
#   python stack_pipeline.py --config this_file.yaml
# Every default in the last block is the setting used in the paper.
# ---------------------------------------------------------------------------

# ===== YOU MUST FILL THESE =================================================

input_h5ad: /path/to/your_data.h5ad

# Raw integer counts. They feed both the frozen encoder (which applies log1p itself)
# and the count decoder. Use "X" if .X holds the counts.
counts_layer: counts

time_column: day          # obs column holding the time point label

# Every sequenced time point with its REAL time since the start of the protocol, in
# any one unit (days, weeks). Times must be >= 0. Model time is real time divided by
# the last time, so D0/D3/D14/D21 becomes t = 0 / 0.143 / 0.667 / 1.
time_points:
  D0: 0
  D7: 7
  D14: 14
  D21: 21

# Time points the model is TRAINED on. The first and the last time point must be here.
# The SDE is trained between each pair of neighbouring training time points.
anchor_days: [D0, D14, D21]

# Sequenced time points held out of training and used only to score the model.
# Must not appear in anchor_days. [] = every sequenced time point is trained on.
validate_on: [D7]

# What to generate. Sequenced labels, and/or real times in the unit of time_points.
# Times between sequenced time points are the point of the method.
predict_days: [D7]
predict_times: [3, 5, 10, 17]

output_dir: ./run_mydata

# ===== FROZEN ENCODER =======================================================
# Run  python fetch_base.py  once; it downloads arcinstitute/Stack-Large from
# HuggingFace (2.6 GB) into ./Stack-Large and these two defaults then resolve.
# Relative paths are resolved against THIS FILE's directory, not your cwd.

stack_ckpt: ./Stack-Large/bc_large.ckpt
stack_genes: ./Stack-Large/basecount_1000per_15000max.pkl

# ===== DEFAULTS = THE PAPER'S SETTINGS. Change only if you have a reason =====

cells_per_timepoint: 0      # 0 = use every cell (paper). N > 0 subsamples N cells per time point
min_frac_cells_expressed: 0.01   # output genes: detected in >= 1% of the training cells
max_genes: 0                # 0 = no cap; otherwise keep the top N by detection rate
adapter_steps: 40000        # adapter + decoder
sde_steps: 40000            # latent SDE, adjacent training time points
sde_save_every: 2000
adapter_batch: 256
sde_batch: 128
sde_int_steps: 80           # Euler-Maruyama steps per integration
lr: 0.001
seed: 42                    # the paper trains seeds 42, 43 and 44 and reports all three
n_cells_predict: 6000       # start cells per generated time (all cells of the start day if fewer)
score_all_checkpoints: false   # true: also print the held-out score of every saved checkpoint (never used to select)

pass_threshold: 0.80        # held-out Pearson at or above this: usable
warn_threshold: 0.60        # between: trends only. below: do not use
"""


# --------------------------------------------------------------------- config
def load_config(path):
    import yaml
    cfg = yaml.safe_load(open(path))
    base = os.path.dirname(os.path.abspath(path))

    def _res(v):
        # relative paths in the config resolve against the config file, so the
        # package works from any working directory
        return v if os.path.isabs(v) else os.path.normpath(os.path.join(base, v))

    for k in ("input_h5ad", "stack_ckpt", "stack_genes", "ziln_dir", "output_dir"):
        if isinstance(cfg.get(k), str):
            cfg[k] = _res(cfg[k])
    cfg.setdefault("ziln_dir", HERE if os.path.exists(os.path.join(HERE, "ziln_calib_model.py"))
                   else os.path.join(HERE, "models"))
    need = ["input_h5ad", "counts_layer", "time_column",
            "time_points", "anchor_days", "validate_on", "output_dir",
            "stack_ckpt", "stack_genes"]
    missing = [k for k in need if k not in cfg or cfg[k] in (None, "")]
    if missing:
        raise SystemExit(f"ERROR: config is missing required fields: {missing}")
    # Labels are matched against obs[time_column].astype(str), so every label is a string here,
    # whether or not the YAML quoted it.
    cfg["time_points"] = {str(k): v for k, v in cfg["time_points"].items()}
    for k in ("anchor_days", "validate_on", "predict_days"):
        cfg[k] = [str(x) for x in (cfg.get(k) or [])]
    tp = cfg["time_points"]
    if len(tp) < 2:
        raise SystemExit("ERROR: time_points needs at least 2 entries")
    try:
        vals = [float(v) for v in tp.values()]
    except (TypeError, ValueError):
        raise SystemExit(f"ERROR: time_points values must be numbers; got {list(tp.values())}")
    if not all(np.isfinite(vals)):
        raise SystemExit(f"ERROR: time_points values must be finite; got {vals}")
    if len(set(vals)) != len(vals):
        raise SystemExit(f"ERROR: two time_points have the same time value: {tp}. Each sequenced "
                         f"time point needs its own time.")
    order = sorted(tp, key=lambda k: float(tp[k]))
    lo, hi = float(tp[order[0]]), float(tp[order[-1]])
    if hi == lo:
        raise SystemExit("ERROR: first and last time_points have the same time value")
    if lo < 0:
        raise SystemExit("ERROR: time_points must be >= 0 -- give each time point its real time "
                         "since the start of the protocol.")
    # Model time is real time divided by the last time, as in the paper (day / last day).
    # With a first time point at 0 this is the usual [0, 1] scaling.
    cfg["_order"] = order
    cfg["_t"] = {k: float(tp[k]) / hi for k in order}
    cfg["_tmin"], cfg["_tmax"] = lo, hi
    anc = cfg["anchor_days"]
    if len(anc) < 2:
        raise SystemExit("ERROR: anchor_days needs at least 2 time points -- the SDE is "
                         "trained by transporting one anchor's cells onto another's.")
    unknown = [a for a in anc if a not in tp]
    if unknown:
        raise SystemExit(f"ERROR: anchor_days has labels not in time_points: {unknown}")
    # training time points in time order, whatever order the config lists them in
    anc = cfg["anchor_days"] = sorted(dict.fromkeys(anc), key=lambda k: float(tp[k]))
    ends = [e for e in (order[0], order[-1]) if e not in anc]
    if ends:
        raise SystemExit(
            f"ERROR: {ends} is the first or last sequenced time point and is not in anchor_days. "
            f"CellLapse fills in between sequenced time points and does not extrapolate, and the "
            f"encoder uses the first and last time point as context for every other one. Train on "
            f"both ends and hold out a time point in between.")
    overlap = [v for v in cfg["validate_on"] if v in anc]
    if overlap:
        raise SystemExit(
            f"ERROR: validate_on contains {overlap}, which are also anchor_days. An anchor "
            f"is a training target -- scoring it measures memorisation, not prediction. "
            f"Either drop it from anchor_days or from validate_on. If every sequenced day "
            f"is an anchor, set validate_on: [] and read the warning this prints.")
    unknown = [v for v in cfg["validate_on"] if v not in tp]
    if unknown:
        raise SystemExit(f"ERROR: validate_on has labels not in time_points: {unknown}")
    if cfg.get("lognorm_layer") not in (None, ""):
        print("NOTE: lognorm_layer is no longer used. The encoder is given the raw counts of "
              "counts_layer, as in the paper; it applies log1p itself.", flush=True)
    for k, v in [("cells_per_timepoint", 0), ("adapter_steps", 40000),
                 ("sde_steps", 40000), ("sde_save_every", 2000),
                 ("adapter_batch", 256), ("sde_batch", 128), ("sde_int_steps", 80),
                 ("lr", 1e-3), ("seed", 42), ("encode_batch_size", 1),
                 ("n_cells_predict", 6000), ("pass_threshold", 0.80),
                 ("score_all_checkpoints", False), ("predict_times", []),
                 ("min_frac_cells_expressed", 0.01), ("max_genes", 0),
                 ("warn_threshold", 0.60), ("predict_days", []),
                 ("predict_t", [])]:
        cfg.setdefault(k, v)
    if not (cfg["predict_days"] or cfg["predict_times"] or cfg["predict_t"]):
        cfg["predict_t"] = [i / 10 for i in range(11)]
    for p in ("stack_ckpt", "stack_genes"):
        if not os.path.exists(cfg[p]):
            raise SystemExit(
                f"ERROR: {p} not found at {cfg[p]}\n"
                f"The frozen Stack-Large base is NOT bundled (2.6 GB). Fetch it once:\n"
                f"    python fetch_base.py\n"
                f"which downloads arcinstitute/Stack-Large from HuggingFace into "
                f"./Stack-Large next to this package.")
    if not os.path.exists(os.path.join(cfg["ziln_dir"], "ziln_calib_model.py")):
        raise SystemExit(f"ERROR: ziln_calib_model.py not found in ziln_dir={cfg['ziln_dir']}. "
                         f"It ships next to this file -- leave ziln_dir unset unless you moved it.")
    _requested_times(cfg)        # refuse a time outside the sequenced range before anything runs
    return cfg


# -------------------------------------------------------------------- encode
ENCODE_SEED = 42      # fixed, as in the paper: one encoding serves every training seed


def _encode_modeC(cfg, X, var_names, lab, P, lf):
    """Stack-Large embeddings with end-day-only context ("Mode C" of the paper, encode_modeC.py).

    Cells of the first and last time point are embedded in sets of [128 first, 128 last]. Cells of
    every other time point d are embedded in sets of [64 first, 64 last, 128 of d]. A cell that
    falls into more than one set gets the average of its embeddings. Interior time points never
    share an encoder context with one another, so one encoding is valid whichever interior time
    point is held out. Input is raw counts; the encoder applies log1p itself. The model is loaded
    once."""
    import anndata as ad
    import pandas as pd
    from stack.cli.embedding import _load_model, _resolve_device
    dev = "cuda" if th.cuda.is_available() else "cpu"
    model = _load_model(cfg["stack_ckpt"], _resolve_device(dev))
    n = X.shape[0]
    adata = ad.AnnData(X=X, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
                       var=pd.DataFrame(index=pd.Index(list(var_names))))
    tmp = os.path.join(P["cache"], f"_stack_in_{os.getpid()}.h5ad")

    def enc(rows):
        assert len(rows) == 256
        sub = adata[rows].copy(); sub.obs_names_make_unique()
        sub.write_h5ad(tmp)
        e, _ = model.get_latent_representation(
            adata_path=tmp, genelist_path=cfg["stack_genes"], gene_name_col=None,
            batch_size=cfg["encode_batch_size"], show_progress=False, num_workers=2,
            random_state=0)
        os.remove(tmp)
        e = np.asarray(e, np.float32)
        assert e.shape[0] == 256, e.shape
        return e

    def take(order, start, k):
        m = len(order); s_ = order[start % m: start % m + k]
        while len(s_) < k:
            s_ = np.concatenate([s_, order[:k - len(s_)]])
        return s_

    first, last = cfg["_order"][0], cfg["_order"][-1]
    pf, pl = np.where(lab == first)[0], np.where(lab == last)[0]
    rng = np.random.default_rng(ENCODE_SEED)
    E, cnt, t0 = None, np.zeros(n, np.int32), time.time()

    def add(rows, e):
        nonlocal E
        if E is None:
            E = np.zeros((n, e.shape[1]), np.float32)
        np.add.at(E, rows, e); np.add.at(cnt, rows, 1)

    fo, lo = rng.permutation(len(pf)), rng.permutation(len(pl))
    for bi in range((max(len(pf), len(pl)) + 127) // 128):
        fb, lb = pf[take(fo, bi * 128, 128)], pl[take(lo, bi * 128, 128)]
        e = enc(np.concatenate([fb, lb])); add(fb, e[:128]); add(lb, e[128:])
    log(f"  {first} ({len(pf)} cells) + {last} ({len(pl)} cells): {(time.time()-t0)/60:.1f} min", lf)
    for d in cfg["_order"][1:-1]:
        q = np.where(lab == d)[0]
        qo = rng.permutation(len(q)); fo, lo = rng.permutation(len(pf)), rng.permutation(len(pl))
        for bi in range((len(q) + 127) // 128):
            sl = q[take(qo, bi * 128, 128)]
            ctx = np.concatenate([pf[take(fo, bi * 64, 64)], pl[take(lo, bi * 64, 64)]])
            e = enc(np.concatenate([ctx, sl])); add(sl, e[128:])
        log(f"  {d} ({len(q)} cells): {(time.time()-t0)/60:.1f} min", lf)
    assert cnt.min() >= 1 and np.isfinite(E).all()
    return (E / cnt[:, None]).astype(np.float32)


def stage_encode(cfg, P, lf):
    import pandas as pd
    import scanpy as sc
    import scipy.sparse as sps
    log("\n=== ENCODE (frozen Stack-Large; raw counts; end-day context, as in the paper) ===", lf)
    a = sc.read_h5ad(cfg["input_h5ad"])
    col = cfg["time_column"]
    if col not in a.obs:
        raise SystemExit(f"ERROR: obs has no column '{col}'. Present: {list(a.obs.columns)[:20]}")
    lab_all = a.obs[col].astype(str).values
    miss = [w for w in cfg["_order"] if w not in set(lab_all)]
    if miss:
        raise SystemExit(f"ERROR: time_points {miss} absent from obs['{col}']. "
                         f"Found: {sorted(set(lab_all))}")
    name = cfg["counts_layer"]
    if name == "X":
        M = a.X
    elif name in a.layers:
        M = a.layers[name]
    else:
        raise SystemExit(f"ERROR: counts_layer='{name}' is neither 'X' nor a layer. "
                         f"Layers present: {list(a.layers)}")
    vals = M.data if hasattr(M, "data") and hasattr(M, "indptr") else np.asarray(M)
    bad = None
    if not np.isfinite(vals).all():
        bad = "it holds NaN or infinite values"
    elif vals.size and float(vals.min()) < 0:
        bad = "it holds negative values"
    elif not np.array_equal(vals, np.rint(vals)):
        bad = f"{100 * float(np.mean(vals != np.rint(vals))):.1f}% of its stored values are not integers"
    if bad:
        raise SystemExit(f"ERROR: counts_layer='{name}' is not raw counts: {bad}. The encoder and "
                         f"the count decoder both take raw integer counts; normalised, scaled or "
                         f"SCT values will not do. Point counts_layer at the raw integer matrix.")
    log(f"  counts_layer='{name}': non-negative integers throughout", lf)
    import io
    back = pd.read_csv(io.StringIO("tp\n" + "\n".join(cfg["_order"]) + "\n"))["tp"].astype(str).tolist()
    if back != list(cfg["_order"]) or any(("," in w or "\n" in w or '"' in w) for w in cfg["_order"]):
        raise SystemExit(f"ERROR: the time point labels {cfg['_order']} do not survive being written "
                         f"to the cache as text (read back as {back}). Give them names that are not "
                         f"bare numbers with leading zeros or decimals, for example D01, D02.")

    rng = np.random.RandomState(cfg["seed"])
    keep = []
    for w in cfg["_order"]:
        idx = np.where(lab_all == w)[0]
        if len(idx) < 500:
            log(f"  WARNING: {w} has only {len(idx)} cells (<500). The paper's time points hold "
                f"thousands; expect a noisier result.", lf)
        cpt = int(cfg["cells_per_timepoint"])
        keep.append(np.sort(rng.choice(idx, cpt, replace=False)) if 0 < cpt < len(idx) else idx)
    keep = np.concatenate(keep)
    lab = lab_all[keep]
    X = sps.csr_matrix(M[keep]).astype(np.float32)
    var_names = [str(g) for g in a.var_names]
    log("  cells used: " + ", ".join(f"{w} {int((lab == w).sum())}" for w in cfg["_order"]), lf)

    # Output gene set: genes detected in at least min_frac_cells_expressed of the TRAINING cells.
    # Cells of held-out time points do not enter the rule. Genes are stored in sorted order.
    train = np.isin(lab, cfg["anchor_days"])
    det_all = np.asarray((X[train] > 0).mean(0)).ravel()
    genes = sorted(var_names)
    pos = {g: i for i, g in enumerate(var_names)}
    gi = np.array([pos[g] for g in genes])
    det = det_all[gi]
    n0 = len(genes)
    sel = np.ones(n0, dtype=bool)
    if cfg["min_frac_cells_expressed"] > 0:
        sel &= det >= cfg["min_frac_cells_expressed"]
    if cfg["max_genes"] and int(sel.sum()) > cfg["max_genes"]:
        cut = np.sort(det[sel])[::-1][cfg["max_genes"] - 1]
        sel &= det >= cut
    if int(sel.sum()) == 0:
        raise SystemExit("ERROR: the gene filter removed every gene. Lower "
                         "min_frac_cells_expressed.")
    if int(sel.sum()) < 200:
        log(f"  WARNING: the gene filter left only {int(sel.sum())} genes.", lf)
    genes = [g for g, k in zip(genes, sel) if k]
    gi = gi[sel]
    log(f"  output genes: {n0} -> {len(genes)} (detected in >= "
        f"{100*cfg['min_frac_cells_expressed']:.1f}% of the {int(train.sum())} training cells)", lf)

    os.makedirs(P["cache"], exist_ok=True)
    log(f"  encoding {X.shape[0]} cells x {X.shape[1]} genes (all genes of the object)", lf)
    t0 = time.time()
    emb = _encode_modeC(cfg, X, var_names, lab, P, lf)
    log(f"  embeddings {emb.shape} in {(time.time()-t0)/60:.1f} min", lf)
    if emb.shape[1] != STACK_DIM:
        log(f"  NOTE: embedding width {emb.shape[1]} != expected {STACK_DIM}; the adapter "
            f"will be built to match the data.", lf)
    C = np.asarray(X[:, gi].toarray(), dtype=np.float32)
    assert C.shape[1] == len(genes), (C.shape, len(genes))
    np.save(P["emb"], emb)
    np.save(P["counts"], C)
    pd.DataFrame({"tp": lab, "cell": a.obs_names[keep].astype(str)}).to_csv(P["meta"], index=False)
    json.dump({"genes": genes, "emb_dim": int(emb.shape[1]),
               "t_mapping": cfg["_t"], "anchors": cfg["anchor_days"],
               "validate_on": cfg["validate_on"], "encoder_input": "raw counts",
               "encoder_context": "first and last time point (Mode C)",
               "made_with": _fingerprint(cfg, "encode")},
              open(P["genes"], "w"), indent=1)
    log(f"  cached -> {P['cache']}", lf)


# ----------------------------------------------------------------------- sde
def stage_sde(cfg, P, lf):
    """The engine's stage_sde with one change, the one the paper's training script makes
    (paper/interp_train_r1.py): the day pair of each step is drawn from the ADJACENT pairs.
    tests/test_paper_recipe.py checks that this loop and the paper's script give identical
    weights."""
    from geomloss import SamplesLoss
    log("\n=== SDE (transport between adjacent training time points) ===", lf)
    dev = _dev()
    emb, C, tp, info = _load_cache(P)
    adapter, _, _ = _load_adapter(cfg, P, dev)
    th.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    with th.no_grad():
        Za = {d: adapter(th.from_numpy(emb[tp == d]).to(dev)) for d in cfg["anchor_days"]}
    for d, z in Za.items():
        log(f"  anchor {d} (t={cfg['_t'][d]:.4f}): {z.shape[0]} cells", lf)
    pairs = [(i, j) for i in cfg["anchor_days"] for j in cfg["anchor_days"]
             if cfg["_t"][j] > cfg["_t"][i]]
    # The paper trains on temporally ADJACENT training time points only. `adj` indexes those
    # pairs in the list above; drawing an index into `adj` consumes the random stream exactly
    # as the paper's training scripts do (interp_train_r1.py).
    anc_t = sorted(cfg["anchor_days"], key=lambda d: cfg["_t"][d])
    adj = [k for k, (i, j) in enumerate(pairs) if anc_t.index(j) == anc_t.index(i) + 1]
    assert len(adj) == len(anc_t) - 1
    log(f"  {len(adj)} adjacent pairs: {[pairs[k] for k in adj]}", lf)
    t_lo = min(cfg["_t"][d] for d in cfg["anchor_days"])
    t_hi = max(cfg["_t"][d] for d in cfg["anchor_days"])
    sde = BellSDE(dim=Z_DIM, t_lo=t_lo, t_hi=t_hi).to(dev)
    opt = AdamW(sde.parameters(), lr=cfg["lr"])
    sk = SamplesLoss(loss="sinkhorn", p=2, blur=0.1)
    os.makedirs(P["sde_dir"], exist_ok=True)
    t0 = time.time(); win = []; saved = []
    for step in range(cfg["sde_steps"]):
        di, dj = pairs[adj[np.random.randint(len(adj))]]
        Zi, Zj = Za[di], Za[dj]
        bs = min(cfg["sde_batch"], Zi.size(0), Zj.size(0))
        zi = Zi[th.randint(0, Zi.size(0), (bs,))]
        zj = Zj[th.randint(0, Zj.size(0), (bs,))]
        loss = sk(integrate(sde, zi, cfg["_t"][di], cfg["_t"][dj], cfg["sde_int_steps"]), zj)
        opt.zero_grad(); loss.backward()
        th.nn.utils.clip_grad_norm_(sde.parameters(), 10.0)
        opt.step()
        win.append(float(loss.detach()))
        if (step + 1) % 1000 == 0 or step == 0:
            log(f"  [step {step+1:6d}/{cfg['sde_steps']}] sinkhorn="
                f"{np.mean(win[-1000:]):.4f}  elapsed={(time.time()-t0)/60:.1f}m", lf)
        if (step + 1) % cfg["sde_save_every"] == 0 or step + 1 == cfg["sde_steps"]:
            p_ = os.path.join(P["sde_dir"], f"sde_step{step+1:06d}.pt")
            th.save({"sde": sde.state_dict(), "t_lo": t_lo, "t_hi": t_hi,
                     "step": step + 1}, p_)
            saved.append(p_)
    log(f"  final sinkhorn {np.mean(win[-1000:]):.4f} | {len(saved)} checkpoints", lf)
    log("  The checkpoint at the last step is the one used.", lf)
    fp = _fingerprint(cfg, "sde"); fp["adapter_md5"] = _md5(P["adapter"])
    json.dump(fp, open(_fp_file(P, "sde"), "w"), indent=1)


_FP_KEYS = {"encode": ("input_h5ad", "counts_layer", "time_column", "cells_per_timepoint",
                       "min_frac_cells_expressed", "max_genes"),
            "train": ("seed", "adapter_steps", "adapter_batch", "lr"),
            "sde": ("seed", "sde_steps", "sde_batch", "sde_int_steps", "lr")}


def _fingerprint(cfg, stage):
    """What a stage's output depends on. Stored beside the output and compared before reuse."""
    fp = {"anchors": list(cfg["anchor_days"]), "validate_on": list(cfg["validate_on"]),
          "t_mapping": {k: round(float(v), 9) for k, v in cfg["_t"].items()}}
    fp.update({k: cfg[k] for k in _FP_KEYS[stage]})
    return fp


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _fp_file(P, stage):
    return os.path.join(os.path.dirname(P["adapter"]), f"{stage}_made_with.json")


def _check_made_with(cfg, P, upto):
    """Stop if the cache or the trained model in output_dir was made with another config.

    Without this, a changed config would silently reuse an embedding, a gene set, an adapter or
    an SDE that belong to a different run, and the stages after it would still finish."""
    def differ(stage, have):
        want = _fingerprint(cfg, stage)
        d = [k for k in want if have.get(k) != want[k]]
        if d:
            raise SystemExit(
                f"ERROR: the {stage} output in {cfg['output_dir']} was made with a different "
                f"config (differs in: {', '.join(d)}). Rerun from the {stage} stage, or give this "
                f"config its own output_dir.")
    old = ("ERROR: {} in {} was written by an earlier version of this pipeline, which did not "
           "follow the recipe of the paper. Rerun all stages in a new output_dir.")
    if "encode" in upto and os.path.exists(P["genes"]):
        info = json.load(open(P["genes"]))
        if "made_with" not in info:
            raise SystemExit(old.format("the cache", cfg["output_dir"]))
        differ("encode", info["made_with"])
    for stage in ("train", "sde"):
        if stage in upto and os.path.exists(P["adapter"] if stage == "train" else P["sde_dir"]):
            if not os.path.exists(_fp_file(P, stage)):
                raise SystemExit(old.format(f"the {stage} output", cfg["output_dir"]))
            have = json.load(open(_fp_file(P, stage)))
            differ(stage, have)
            dep = {"train": ("genes", P["genes"]), "sde": ("adapter", P["adapter"])}[stage]
            if have.get(f"{dep[0]}_md5") != _md5(dep[1]):
                raise SystemExit(
                    f"ERROR: the {stage} output in {cfg['output_dir']} was trained on a different "
                    f"{'cache' if stage == 'train' else 'adapter and decoder'} than the one now "
                    f"there. Rerun from the {stage} stage.")


def stage_train(cfg, P, lf):
    """Adapter and count decoder: the engine's own training stage, unchanged."""
    _engine_stage_train(cfg, P, lf)
    fp = _fingerprint(cfg, "train"); fp["genes_md5"] = _md5(P["genes"])
    json.dump(fp, open(_fp_file(P, "train"), "w"), indent=1)


def _final_ckpt(cfg, P):
    """The checkpoint used: the one saved at the last configured SDE step."""
    p = os.path.join(P["sde_dir"], f"sde_step{int(cfg['sde_steps']):06d}.pt")
    if not os.path.exists(p):
        raise SystemExit(f"ERROR: {p} missing -- run the sde stage to its last step "
                         f"(sde_steps: {cfg['sde_steps']}).")
    _check_made_with(cfg, P, ("encode", "train", "sde"))
    return p


def _load_cells(P):
    """Barcodes of the cached cells, in the row order of the cache."""
    import pandas as pd
    m = pd.read_csv(P["meta"], dtype=str, keep_default_na=False)
    return m["cell"].values if "cell" in m else np.array([f"cell{i}" for i in range(len(m))])


def _start_anchor(cfg, t):
    """The training time point to generate time t from: the nearest one at or before t."""
    c = [d for d in cfg["anchor_days"] if cfg["_t"][d] <= t + 1e-9]
    if not c:
        raise SystemExit(f"ERROR: t={t:.4f} lies before the first training time point.")
    return max(c, key=lambda d: cfg["_t"][d])


START_SEED = 1234     # fixed, as in the paper's scorer: the start cells do not depend on the training seed


def _start_cells(cfg, tp, day, n):
    """Row indices of the start cells: every measured cell of `day`, or n of them.

    As in the paper's scorer (paper/interp_score2.py): one RandomState(1234) stream permutes the
    cells of each time point in time order, and the last n of a time point's permutation are
    used. Models trained with different seeds therefore start from the same measured cells."""
    rs = np.random.RandomState(START_SEED)
    perm = {d: rs.permutation(np.where(tp == d)[0]) for d in cfg["_order"]}
    return np.sort(perm[day][-n:]) if 0 < n < len(perm[day]) else np.sort(perm[day])


def _requested_times(cfg):
    """{model time: sequenced label or None} for predict_days, predict_times and predict_t."""
    want = {}
    for d in cfg["predict_days"]:
        if d not in cfg["_t"]:
            raise SystemExit(f"ERROR: predict_days has '{d}', which is not in time_points. "
                             f"To ask for an unmeasured time, put it in predict_times.")
        want[float(cfg["_t"][d])] = d
    for d in cfg["validate_on"]:         # a held-out time point is always generated, so it can be compared
        want[float(cfg["_t"][d])] = d
    lo = cfg["_tmin"] / cfg["_tmax"]
    for x in cfg["predict_times"]:
        want.setdefault(float(x) / cfg["_tmax"], None)
    for f_ in cfg["predict_t"]:          # older configs: fraction of the way from first to last
        want.setdefault(lo + float(f_) * (1.0 - lo), None)
    for t in want:
        if not (lo - 1e-9 <= t <= 1.0 + 1e-9):
            raise SystemExit(f"ERROR: requested time {t * cfg['_tmax']:g} is outside the sequenced "
                             f"range [{cfg['_tmin']:g}, {cfg['_tmax']:g}]. CellLapse does not "
                             f"extrapolate.")
    return want


# ------------------------------------------------------------------ validate
def stage_validate(cfg, P, lf):
    from scipy.stats import pearsonr
    log("\n=== VALIDATE (held-out time points, scored at the last checkpoint) ===", lf)
    final = _final_ckpt(cfg, P)
    cks = [c for c in _sde_ckpts(P) if c != final] + [final] if cfg["score_all_checkpoints"] else [final]
    if not cfg["validate_on"]:
        log("  validate_on is empty -- NOTHING IS VALIDATED. Every sequenced day is an "
            "anchor, so there is no held-out evidence that the generated profiles are "
            "right. Treat them as untested hypotheses, not predictions.", lf)
        json.dump({"validated": False, "sde_ckpt": cks[-1],
                   "selection": "none: the checkpoint at the last step is used, as in the paper"},
                  open(P["chosen"], "w"), indent=1)
        return cks[-1]
    dev = _dev()
    emb, C, tp, info = _load_cache(P)
    adapter, decoder, _ = _load_adapter(cfg, P, dev)
    # Each held-out time point is generated from the measured cells of the nearest preceding
    # training time point, as in the paper.
    src = {d: _start_anchor(cfg, cfg["_t"][d]) for d in cfg["validate_on"]}
    ea_of = {s_: emb[_start_cells(cfg, tp, s_, cfg["n_cells_predict"])] for s_ in sorted(set(src.values()))}
    for d in cfg["validate_on"]:
        log(f"  {d} is generated from {src[d]} ({len(ea_of[src[d]])} cells)", lf)
    # A correlation over every gene is inflated by the many genes that barely move:
    # they agree trivially. The honest headline is the correlation restricted to genes
    # that actually change across the measured time points, so both are reported.
    meas_mat = np.vstack([C[tp == d].mean(0) for d in cfg["_order"] if (tp == d).sum() > 0])
    span = np.log1p(meas_mat).max(0) - np.log1p(meas_mat).min(0)
    dyn = span >= max(0.25, float(np.percentile(span, 90)) * 0.1)
    log(f"  scoring on {int(dyn.sum())} dynamic genes of {len(dyn)} "
        f"(log1p range >= {max(0.25, float(np.percentile(span,90))*0.1):.2f}); "
        f"the all-gene number is reported alongside but is inflated by flat genes", lf)
    if len(dyn) < 3:
        raise SystemExit("ERROR: fewer than 3 output genes; nothing can be scored.")
    if dyn.sum() < 3:
        log("  WARNING: fewer than 3 genes change across the time points; scoring on all genes.", lf)
        dyn = np.ones(len(dyn), dtype=bool)
    if dyn.sum() < 50:
        log("  WARNING: fewer than 50 dynamic genes -- almost nothing changes across your "
            "time points. Check that the time labels are right.", lf)

    # The comparator the model has to beat. For each held-out time, interpolate linearly
    # in time between the two anchors that bracket it: no model, no training, no features.
    # A held-out day sitting between two anchors on a smooth trajectory is close to the
    # midpoint of its neighbours, so this is a strong comparator, and an overall
    # correlation of 0.98 can mean nothing without it. On our own acceptance run the model
    # won on the all-gene correlation (0.985 vs 0.978) and LOST on per-gene accuracy
    # (median relative error 0.300 vs 0.267; 18% of genes worse than their own dynamic
    # range versus 0%), beating the comparator on only 39% of genes.
    anchor_t = sorted((cfg["_t"][d], d) for d in cfg["anchor_days"])
    base_means, base_relerr = {}, {}
    for d in cfg["validate_on"]:
        if (tp == d).sum() == 0:
            continue
        td = cfg["_t"][d]
        lo_ = max([x for x in anchor_t if x[0] <= td], default=anchor_t[0])
        hi_ = min([x for x in anchor_t if x[0] >= td], default=anchor_t[-1])
        if hi_[0] == lo_[0]:
            w = 0.0
        else:
            w = (td - lo_[0]) / (hi_[0] - lo_[0])
        base_means[d] = (1 - w) * C[tp == lo_[1]].mean(0) + w * C[tp == hi_[1]].mean(0)
        mm_ = C[tp == d].mean(0)
        rng_d = np.vstack([C[tp == x].mean(0) for _, x in anchor_t] + [mm_])
        span_d = rng_d.max(0) - rng_d.min(0)
        # same floor as per_gene_heldout_error.csv, so the two outputs report one
        # denominator and cannot be read as two different gene sets
        ok_ = span_d > 1e-3
        base_relerr[d] = (np.abs(base_means[d] - mm_)[ok_] / span_d[ok_], ok_, span_d, mm_)

    rows = []
    for ck in cks:
        sde = _load_sde(ck, dev)
        rs, rs_all, sks = {}, {}, {}
        for d in cfg["validate_on"]:
            meas = C[tp == d]
            if meas.shape[0] == 0:
                continue
            pred = _predict_at(adapter, decoder, sde, ea_of[src[d]], cfg["_t"][src[d]],
                               cfg["_t"][d], cfg, dev)
            pm, mm = np.log1p(pred.mean(0)), np.log1p(meas.mean(0))
            rs_all[d] = float(pearsonr(pm, mm)[0])
            rs[d] = float(pearsonr(pm[dyn], mm[dyn])[0]) if dyn.sum() >= 3 else np.nan
            if d in base_means:
                mraw = meas.mean(0)
                sB = float(np.sum((base_means[d] - mraw) ** 2))
                sM = float(np.sum((pred.mean(0) - mraw) ** 2))
                sks[d] = (1.0 - sM / sB) if sB > 0 else float("nan")
        s = float(np.mean(list(rs.values()))) if rs else -np.inf
        sk_ = [v for v in sks.values() if np.isfinite(v)]
        sel = float(np.mean(sk_)) if sk_ else -np.inf
        rows.append({"ckpt": os.path.basename(ck), "per_day_dynamic": rs,
                     "per_day_all_genes": rs_all, "mean_r_dynamic": s,
                     "per_day_skill_vs_interpolation": sks,
                     "mean_skill_vs_interpolation": sel,
                     "mean_r_all_genes": float(np.mean(list(rs_all.values())))
                     if rs_all else None})
        log(f"  {os.path.basename(ck):22s} skill={sel:+.4f}   " +
            "  ".join(f"{k} r={v:.4f}" for k, v in rs.items()) +
            f"   (all genes {np.mean(list(rs_all.values())):.4f})", lf)
    # No checkpoint is selected: the last step is used, as in the paper. The scores of the
    # other checkpoints, if requested, are printed for information only.
    best = cks[-1]
    best_sel, best_s = rows[-1]["mean_skill_vs_interpolation"], rows[-1]["mean_r_dynamic"]
    pt, wt = cfg["pass_threshold"], cfg["warn_threshold"]
    verdict = "PASS" if best_s >= pt else ("WARN" if best_s >= wt else "FAIL")
    log(f"\n  checkpoint used: {os.path.basename(best)} (last step)  skill = {best_sel:+.4f}  "
        f"(held-out r = {best_s:.4f} -> accuracy gate {verdict})", lf)
    log({"PASS": "  usable. Still validate any single gene you intend to quote.",
         "WARN": "  trends only; do not trust individual genes. Report this r with any figure.",
         "FAIL": "  do not use. Check in this order: are time_points the real elapsed times? "
                 "is counts_layer really integer counts? are there enough cells per time "
                 "point? is batch confounded with time?"}[verdict], lf)

    # Head-to-head against the no-model comparator. This is the number that decides
    # whether training bought you anything; the correlation above does not.
    log("\n=== DOES THE MODEL BEAT DOING NOTHING? ===", lf)
    log("  comparator: linear interpolation in time between the bracketing anchors "
        "(no model, no training)", lf)
    sde_b = _load_sde(best, dev)
    head = {}
    for d in cfg["validate_on"]:
        if d not in base_relerr:
            continue
        relB, ok_, span_d, mm_ = base_relerr[d]
        if ok_.sum() < 3:
            continue
        predM = _predict_at(adapter, decoder, sde_b, ea_of[src[d]], cfg["_t"][src[d]],
                            cfg["_t"][d], cfg, dev).mean(0)
        relM = np.abs(predM - mm_)[ok_] / span_d[ok_]
        rM = float(pearsonr(np.log1p(predM[dyn]), np.log1p(mm_[dyn]))[0])
        rB = float(pearsonr(np.log1p(base_means[d][dyn]), np.log1p(mm_[dyn]))[0])
        winfrac = float((relM < relB).mean())
        head[d] = {"r_dynamic_model": rM, "r_dynamic_interpolation": rB,
                   "median_relerr_model": float(np.median(relM)),
                   "median_relerr_interpolation": float(np.median(relB)),
                   "frac_genes_model_better": winfrac,
                   "frac_model_worse_than_own_range": float((relM > 1).mean()),
                   "frac_interp_worse_than_own_range": float((relB > 1).mean()),
                   "n_genes": int(ok_.sum())}
        # PRIMARY metric: a reference-free skill score against the comparator.
        #   skill = 1 - SSE(model) / SSE(interpolation)
        # Nothing is subtracted from the truth, and it penalises magnitude error, which a
        # correlation does not. Positive means the model removed that fraction of the
        # comparator's squared error; zero means it bought nothing; negative means it hurt.
        # Correlation is kept below as an explicitly secondary quantity, because a
        # correlation can favour the model while its errors are larger -- which is what
        # happened on our acceptance run (r 0.979 vs 0.966, errors worse).
        sseM = float(np.sum((predM[ok_] - mm_[ok_]) ** 2))
        sseB = float(np.sum((base_means[d][ok_] - mm_[ok_]) ** 2))
        skill = 1.0 - sseM / sseB if sseB > 0 else float("nan")
        # Paired inference on the per-gene error difference: a marginal comparison of two
        # medians is not evidence. Bootstrap the paired difference and run a sign test.
        diff = relB - relM                       # positive = model closer on that gene
        rs_ = np.random.RandomState(cfg["seed"])
        boot = np.array([diff[rs_.randint(0, len(diff), len(diff))].mean()
                         for _ in range(2000)])
        lo_ci, hi_ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        nw = int((diff > 0).sum()); nt = int(np.isfinite(diff).sum())
        try:
            from scipy.stats import binomtest
            sign_p = float(binomtest(nw, nt, 0.5).pvalue)
        except Exception:
            from scipy.stats import binom
            sign_p = float(2 * min(binom.cdf(nw, nt, 0.5), 1 - binom.cdf(nw - 1, nt, 0.5)))
        head[d].update({"skill_score_vs_interpolation": skill,
                        "paired_mean_error_advantage": float(diff.mean()),
                        "paired_ci95": [lo_ci, hi_ci],
                        "sign_test_wins": nw, "sign_test_n": nt, "sign_test_p": sign_p})

        log(f"  {d}  (n={int(ok_.sum()):,} genes)", lf)
        log(f"    skill score vs interpolation  {skill:+.4f}"
            f"   [1 - SSE(model)/SSE(interpolation)]", lf)
        log(f"    paired error advantage        {diff.mean():+.4f}  "
            f"95% CI [{lo_ci:+.4f}, {hi_ci:+.4f}]  "
            f"closer on {nw:,}/{nt:,} genes, sign p={sign_p:.2e}", lf)
        log(f"    {'':22s}{'r (dynamic)':>13s}{'median rel.err':>16s}", lf)
        log(f"    {'model':22s}{rM:13.4f}{np.median(relM):16.3f}", lf)
        log(f"    {'interpolate anchors':22s}{rB:13.4f}{np.median(relB):16.3f}", lf)

    beats = [v for v in head.values()
             if v.get("skill_score_vs_interpolation", float("-inf")) > 0
             and v.get("paired_ci95", [0, 0])[0] > 0]
    if head:
        log(f"\n  beats interpolation on {len(beats)} of {len(head)} held-out day(s); "
            f"held-out r = {best_s:.4f} ({verdict})", lf)
        head["_summary"] = {"days_beating_comparator": len(beats),
                            "days_tested": len(head),
                            "accuracy_gate": verdict, "r_dynamic": best_s}
    json.dump({"validated": True, "sde_ckpt": best, "mean_heldout_r_dynamic": best_s,
               "mean_skill_vs_interpolation": best_sel,
               "selection": "none: the checkpoint at the last step is used, as in the paper; "
                            "held-out time points are scored and never used to select",
               "verdict": verdict, "all_checkpoints": rows,
               "vs_interpolation_baseline": head,
               "n_dynamic_genes": int(dyn.sum()), "n_genes_total": int(len(dyn)),
               "metric": "Pearson r of log1p mean profile on DYNAMIC genes "
                         "(log1p range >= threshold across measured time points); "
                         "the all-gene figure is recorded too but is inflated by "
                         "genes that barely move",
               "start_anchor": src}, open(P["chosen"], "w"), indent=1)
    return best


# ------------------------------------------------------------------- predict
def stage_predict(cfg, P, sde_ck, lf):
    import anndata as ad
    import pandas as pd
    from scipy.stats import pearsonr
    log("\n=== PREDICT ===", lf)
    dev = _dev()
    emb, C, tp, info = _load_cache(P)
    adapter, decoder, sd = _load_adapter(cfg, P, dev)
    sde = _load_sde(sde_ck, dev)
    genes = info["genes"]
    want = _requested_times(cfg)
    ea_of = {}
    blocks, meta, scored = {}, [], {}
    for t in sorted(want):
        st = _start_anchor(cfg, t)
        if st not in ea_of:
            ea_of[st] = emb[_start_cells(cfg, tp, st, cfg["n_cells_predict"])]
        pred = _predict_at(adapter, decoder, sde, ea_of[st], cfg["_t"][st], t, cfg, dev)
        blocks[t] = pred
        meta += [t] * pred.shape[0]
        lbl = want[t] or next((k for k, v in cfg["_t"].items() if abs(v - t) < 1e-3), None)
        line = f"  time {t * cfg['_tmax']:g} (t={t:.4f}) from {st}  {pred.shape[0]} cells"
        if lbl is not None and (tp == lbl).sum() > 0:
            r = float(pearsonr(np.log1p(pred.mean(0)),
                               np.log1p(C[tp == lbl].mean(0)))[0])
            scored[lbl] = r
            role = ("ANCHOR - a training target, not a prediction"
                    if lbl in cfg["anchor_days"] else "HELD-OUT validation point")
            line += f"  | measured {lbl}: r={r:.4f}  [{role}]"
        else:
            line += "  | no measurement here -- this is the prediction"
        log(line, lf)
    os.makedirs(P["results"], exist_ok=True)
    Xg = np.vstack([blocks[t] for t in sorted(blocks)])
    out = ad.AnnData(X=Xg, obs=pd.DataFrame({"t": meta, "time": np.array(meta) * cfg["_tmax"]},
                     index=[f"gen{i}" for i in range(len(meta))]),
                     var=pd.DataFrame(index=genes))
    out.uns["stack_pipeline"] = {"t_mapping": cfg["_t"], "anchors": cfg["anchor_days"],
                                 "validate_on": cfg["validate_on"], "seed": cfg["seed"],
                                 "sde_ckpt": os.path.basename(sde_ck),
                                 "decode": "analytic ZILN mean"}
    out.write_h5ad(os.path.join(P["results"], "predicted.h5ad"))
    means = pd.DataFrame({f"t={t:.4f}": blocks[t].mean(0) for t in sorted(blocks)},
                         index=genes)
    means.to_csv(os.path.join(P["results"], "gene_means_by_time.csv"))
    meas = pd.DataFrame({d: C[tp == d].mean(0) for d in cfg["_order"]
                         if (tp == d).sum() > 0}, index=genes)
    meas.to_csv(os.path.join(P["results"], "measured_means.csv"))
    if cfg["validate_on"]:
        rngv = meas.values.max(1) - meas.values.min(1)
        err = np.zeros(len(genes))
        for d in cfg["validate_on"]:
            if d not in meas.columns:
                continue
            err += np.abs(blocks[float(cfg["_t"][d])].mean(0) - meas[d].values)
        rel = np.where(rngv > 1e-3, err / np.maximum(rngv, 1e-9), np.nan)
        pd.DataFrame({"gene": genes, "measured_range": rngv,
                      "abs_error_heldout": err, "relative_error": rel}).to_csv(
            os.path.join(P["results"], "per_gene_heldout_error.csv"), index=False)
        ok = np.isfinite(rel)
        if ok.sum():
            log(f"\n  per-gene held-out error over {int(ok.sum())} dynamic genes: "
                f"median {np.nanmedian(rel):.2f} | below 0.5: "
                f"{100*np.nanmean(rel[ok] < 0.5):.0f}% | above 1.0: "
                f"{100*np.nanmean(rel[ok] > 1.0):.0f}%", lf)
            log("  An overall correlation is computed across all genes at once and does "
                "not license a claim about any one of them. Check a gene in "
                "per_gene_heldout_error.csv before quoting its curve.", lf)
    log(f"\n  wrote {P['results']}/", lf)


STAGES = ["encode", "train", "sde", "validate", "predict"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--make_config", action="store_true")
    ap.add_argument("--only", default=None, help="subset of: " + ",".join(STAGES))
    a = ap.parse_args()
    if a.make_config:
        open("stack_config_template.yaml", "w").write(TEMPLATE)
        print("wrote stack_config_template.yaml -- fill in the fields marked "
              "'YOU MUST FILL THESE', then:  python stack_pipeline.py --config "
              "stack_config_template.yaml")
        return
    if not a.config:
        raise SystemExit("ERROR: pass --config <file> (or --make_config for a template)")
    cfg = load_config(a.config)
    P = paths(cfg)
    for d in ("root", "cache", "runs", "results"):
        os.makedirs(P[d], exist_ok=True)
    lf = open(os.path.join(P["root"], "pipeline.log"), "a")
    only = [s.strip() for s in a.only.split(",")] if a.only else STAGES
    bad = [s for s in only if s not in STAGES]
    if bad:
        raise SystemExit(f"ERROR: unknown stage(s) {bad}; choose from {STAGES}")
    log(f"\n{'='*72}\nCellLapse pipeline | {time.strftime('%Y-%m-%d %H:%M')} | "
        f"stages: {only}\n  config: {a.config}\n  device: {_dev()}\n{'='*72}", lf)
    log(f"  time points {cfg['_order']} -> t "
        f"{[round(cfg['_t'][k], 4) for k in cfg['_order']]}", lf)
    log(f"  trained on: {cfg['anchor_days']}   held out: {cfg['validate_on']}", lf)

    if "encode" in only:
        stage_encode(cfg, P, lf)
    if "train" in only:
        stage_train(cfg, P, lf)
    if "sde" in only:
        stage_sde(cfg, P, lf)
    chosen = None
    if "validate" in only:
        chosen = stage_validate(cfg, P, lf)
    if "predict" in only:
        chosen = _final_ckpt(cfg, P)
        stage_predict(cfg, P, chosen, lf)
    log(f"\nDONE. outputs in {P['root']}", lf)


if __name__ == "__main__":
    main()
