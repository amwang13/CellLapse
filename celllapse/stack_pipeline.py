#!/usr/bin/env python
"""
Stack-BASCOT time-course pipeline: train on YOUR data, then predict unobserved time points.

This is the Stack model -- frozen Stack-Large base encoder, not Squidiff:

    your cells (log-normalised)
        |  Stack-Large base, FROZEN (bc_large.ckpt, 217M params)   [stage: encode]
        v
    1600-D embedding
        |  adapter  1600 -> 60                                     [stage: train]
        v
    60-D latent  ----  BellSDE, integrated over continuous time    [stage: sde]
        |  ZILN decoder (zero-inflated log-normal), trained on RAW COUNTS
        v
    predicted cells at any time you ask for                        [stage: predict]

Only the adapter, the SDE and the ZILN decoder are trained on your data. The base
encoder is never touched, which is the part that transfers across systems.

Usage:
    python stack_pipeline.py --make_config              # write a template, then edit it
    python stack_pipeline.py --config my.yaml           # run everything
    python stack_pipeline.py --config my.yaml --only validate,predict

WHAT DECIDES WHETHER YOUR DATA WORKS
The SDE is trained on ANCHOR time points: every ordered pair of anchors becomes a
transport problem (anchor_i -> anchor_j for t_j > t_i), solved with Sinkhorn optimal
transport in the 60-D latent. Time points you do NOT list as anchors are never seen in
training, so they are the only honest test of an interpolated or forecast day.

    2 anchors            -> trainable. With no spare sequenced day, NOT verifiable.
    2 anchors + 1 spare  -> trainable and verifiable. Minimum usable configuration.
    3+ anchors           -> more constraints on the path; keep at least one day spare.

A NOTE ON TRAINING LENGTH, FROM OUR OWN RUNS
Longer is not always better and the direction flips by dataset: on the organoid data a
long budget (adapter 40k + SDE 30k) improved forward prediction by +0.065, but on the
4-day differentiation data the same budget OVERFIT and cost -0.11 on the held-out day
versus the short budget (adapter 6k + SDE 2k). This pipeline therefore checkpoints the
SDE as it trains and picks the checkpoint with the best held-out score, rather than
trusting the last one. Set the budget generously and let validation choose.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch as th
import torch.nn as nn
from torch.optim import AdamW

HERE = os.path.dirname(os.path.abspath(__file__))
STACK_DIM = 1600
Z_DIM = 60

TEMPLATE = """\
# ---------------------------------------------------------------------------
# Stack-BASCOT time-course config.
#   python stack_pipeline.py --config this_file.yaml
# ---------------------------------------------------------------------------

# ===== YOU MUST FILL THESE =================================================

input_h5ad: /path/to/your_data.h5ad

# The ZILN decoder is a count model: it is trained on RAW COUNTS, while the Stack
# base encoder needs LOG-NORMALISED input. Both must exist in the object.
#   counts_layer:  layer holding integer counts; use "X" if .X is counts
#   lognorm_layer: layer holding log1p(CP10K); use "X" if .X is log-normalised
# If you only have one of the two, say so -- do not point both at the same thing.
counts_layer: counts
lognorm_layer: X

time_column: day          # obs column holding the time point label

# Every sequenced time point with its REAL time, in any consistent unit.
# Uneven spacing is handled: these are mapped onto t in [0,1] proportionally.
# D0/D3/D14/D21 becomes t = 0 / 0.143 / 0.667 / 1, NOT 0 / 0.33 / 0.67 / 1.
time_points:
  D0: 0
  D7: 7
  D14: 14
  D21: 21

# Which time points TRAIN the SDE. Every ordered pair of these becomes a transport
# problem. Needs at least 2. More anchors constrain the path more tightly.
anchor_days: [D0, D21]

# Sequenced time points held out of training, used to score the model. These are
# your only evidence. Must not appear in anchor_days.
validate_on: [D7, D14]

# What to generate after validation passes. Either day labels, or raw t values in
# [0,1], or both. Days not in time_points are fine -- that is the point.
predict_days: [D7, D14]
predict_t: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

output_dir: ./run_mydata

# ===== FROZEN BASE ==========================================================
# Run  python fetch_base.py  once; it downloads arcinstitute/Stack-Large from
# HuggingFace (2.6 GB) into ./Stack-Large and these two defaults then resolve.
# Relative paths are resolved against THIS FILE's directory, not your cwd.

stack_ckpt: ./Stack-Large/bc_large.ckpt
stack_genes: ./Stack-Large/basecount_1000per_15000max.pkl

# ===== DEFAULTS - change only if you have a reason ==========================

cells_per_timepoint: 2000   # subsampled per time point; >=500 real cells recommended

# Gene filter. The ZILN decoder has one output per gene, so an unfiltered object with
# ~34k genes gives a ~51M-parameter head that trains slowly for no benefit: most of those
# genes are detected in almost no cells and contribute nothing but a near-constant zero.
# Keep genes detected in at least this fraction of the sampled cells. 0 disables.
min_frac_cells_expressed: 0.01
max_genes: 0                # 0 = no cap; otherwise keep the top N by detection rate
adapter_steps: 20000        # 6000 = our short budget, 40000 = our long budget
sde_steps: 10000            # 2000 = short, 30000 = long
sde_save_every: 2000        # every checkpoint is scored on validate_on
adapter_batch: 256
sde_batch: 128
sde_int_steps: 80           # Euler steps per integration
lr: 0.001
seed: 42
encode_batch_size: 1        # Stack-Large extract_embeddings batch size
n_cells_predict: 600

pass_threshold: 0.80        # held-out Pearson at or above this: usable
warn_threshold: 0.60        # between: trends only. below: do not use
"""


def log(msg, f=None):
    print(msg, flush=True)
    if f is not None:
        f.write(msg + "\n"); f.flush()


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
    cfg.setdefault("ziln_dir", os.path.join(HERE, "models"))
    need = ["input_h5ad", "counts_layer", "lognorm_layer", "time_column",
            "time_points", "anchor_days", "validate_on", "output_dir",
            "stack_ckpt", "stack_genes"]
    missing = [k for k in need if k not in cfg or cfg[k] in (None, "")]
    if missing:
        raise SystemExit(f"ERROR: config is missing required fields: {missing}")
    tp = cfg["time_points"]
    if len(tp) < 2:
        raise SystemExit("ERROR: time_points needs at least 2 entries")
    order = sorted(tp, key=lambda k: float(tp[k]))
    lo, hi = float(tp[order[0]]), float(tp[order[-1]])
    if hi == lo:
        raise SystemExit("ERROR: first and last time_points have the same time value")
    cfg["_order"] = order
    cfg["_t"] = {k: (float(tp[k]) - lo) / (hi - lo) for k in order}
    anc = cfg["anchor_days"]
    if len(anc) < 2:
        raise SystemExit("ERROR: anchor_days needs at least 2 time points -- the SDE is "
                         "trained by transporting one anchor's cells onto another's.")
    unknown = [a for a in anc if a not in tp]
    if unknown:
        raise SystemExit(f"ERROR: anchor_days has labels not in time_points: {unknown}")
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
    if cfg["counts_layer"] == cfg["lognorm_layer"]:
        raise SystemExit(
            f"ERROR: counts_layer and lognorm_layer both point at '{cfg['counts_layer']}'. "
            f"The ZILN decoder needs raw counts and the Stack encoder needs log-normalised "
            f"values; they cannot be the same array.")
    for k, v in [("cells_per_timepoint", 2000), ("adapter_steps", 20000),
                 ("sde_steps", 10000), ("sde_save_every", 2000),
                 ("adapter_batch", 256), ("sde_batch", 128), ("sde_int_steps", 80),
                 ("lr", 1e-3), ("seed", 42), ("encode_batch_size", 1),
                 ("n_cells_predict", 600), ("pass_threshold", 0.80),
                 ("min_frac_cells_expressed", 0.01), ("max_genes", 0),
                 ("warn_threshold", 0.60), ("predict_days", []),
                 ("predict_t", [i / 10 for i in range(11)])]:
        cfg.setdefault(k, v)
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
                         f"It ships inside this package under models/ -- leave ziln_dir unset "
                         f"unless you moved it.")
    return cfg


def paths(cfg):
    o = cfg["output_dir"]
    return {"root": o, "cache": os.path.join(o, "cache"), "runs": os.path.join(o, "runs"),
            "results": os.path.join(o, "results"),
            "emb": os.path.join(o, "cache", "stack_emb.npy"),
            "counts": os.path.join(o, "cache", "counts.npy"),
            "meta": os.path.join(o, "cache", "meta.csv"),
            "genes": os.path.join(o, "cache", "genes.json"),
            "adapter": os.path.join(o, "runs", "adapter_decoder.pt"),
            "sde_dir": os.path.join(o, "runs", "sde"),
            "chosen": os.path.join(o, "runs", "chosen.json")}


def _dev():
    return th.device("cuda" if th.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ the model
class Adapter(nn.Module):
    def __init__(self, in_dim=STACK_DIM, z_dim=Z_DIM, hidden=512, depth=2):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        layers, prev = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(prev, hidden), nn.SiLU(), nn.Dropout(0.1)]
            prev = hidden
        layers += [nn.Linear(prev, z_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.norm(x))


def sinusoidal_t_embed(t, dim):
    half = dim // 2
    freqs = th.exp(-np.log(10000) * th.arange(half, device=t.device) / half)
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    return th.cat([th.sin(args), th.cos(args)], dim=-1)


class BellSDE(nn.Module):
    """Latent SDE with a bell-shaped noise envelope over the anchor span.

    sigma is largest in the middle of the anchor span and vanishes at its ends, so the
    endpoints stay pinned to the measured distributions while the path between them is
    free to bow away from a straight line. In our data the measured midpoint sits 113%
    of the endpoint-to-endpoint distance away from the straight interpolant and nearly
    orthogonal to it, which is why a straight path is the wrong prior.
    """
    sde_type = "ito"
    noise_type = "diagonal"

    def __init__(self, dim, t_lo, t_hi, t_dim=64, drift_hidden=256, diff_hidden=64,
                 sigma_min=1e-3, sigma_max=2.0):
        super().__init__()
        self.dim, self.t_dim = dim, t_dim
        self.sigma_min, self.sigma_max = sigma_min, sigma_max
        self.t_lo, self.t_hi = float(t_lo), float(t_hi)
        self.drift = nn.Sequential(
            nn.Linear(dim + t_dim, drift_hidden), nn.SiLU(),
            nn.Linear(drift_hidden, drift_hidden), nn.SiLU(),
            nn.Linear(drift_hidden, dim))
        self.diff_net = nn.Sequential(
            nn.Linear(dim + t_dim, diff_hidden), nn.SiLU(),
            nn.Linear(diff_hidden, diff_hidden), nn.SiLU(),
            nn.Linear(diff_hidden, dim))

    def f(self, t, z):
        t_b = t.expand(z.size(0)) if t.dim() == 0 else t
        return self.drift(th.cat([z, sinusoidal_t_embed(t_b, self.t_dim)], dim=-1))

    def g(self, t, z):
        t_b = t.expand(z.size(0)) if t.dim() == 0 else t
        raw = self.diff_net(th.cat([z, sinusoidal_t_embed(t_b, self.t_dim)], dim=-1))
        base = self.sigma_min + (self.sigma_max - self.sigma_min) * th.sigmoid(raw)
        center = 0.5 * (self.t_lo + self.t_hi)
        width = self.t_hi - self.t_lo
        bell_arg = ((t_b - center) / max(width, 1e-3)).clamp(-3, 3)
        return base * th.exp(-0.5 * bell_arg.pow(2)).unsqueeze(-1)


def integrate(sde, z0, t_start, t_end, n_steps=80):
    import torchsde
    if abs(t_end - t_start) < 1e-6:
        return z0
    ts = th.linspace(t_start, t_end, n_steps, device=z0.device)
    return torchsde.sdeint(sde, z0, ts, method="euler",
                           dt=(t_end - t_start) / n_steps)[-1]


# Upper clamp of the decoded expression value. This decoder is trained on RAW COUNTS, and the
# canonical raw-count script (113_nicole_CTRL_pilot_long_train.py) clamps at 200. The value 50
# in pertime/stack_wt.py belongs to the log-normalised-expression decoder; on raw counts it
# truncates the most highly expressed genes (those above 50 counts per cell).
DECODE_CLAMP = 200


def ziln_sample(decoder, z):
    """Same as the canonical sampler. Do NOT re-derive this from memory: the return order is
    (log_mu, log_sigma, logit_pi) and both clamps are load-bearing. The upper clamp is
    DECODE_CLAMP (see its definition): 200 for a raw-count decoder, as in the canonical
    raw-count script 113_nicole_CTRL_pilot_long_train.py."""
    log_mu, log_sigma, logit_pi = decoder(z)
    pi = th.sigmoid(logit_pi).clamp(1e-9, 1 - 1e-9)
    zero_mask = th.bernoulli(pi)
    sigma = log_sigma.clamp(-3, 3).exp()
    return (log_mu + sigma * th.randn_like(log_mu)).exp().clamp(0, DECODE_CLAMP) * (1 - zero_mask)


def ziln_mean(decoder, z):
    """Analytic mean of the zero-inflated log-normal: (1-pi) * exp(mu + sigma^2/2).
    Lower variance than sampling once per cell; use this when you want the expected
    profile rather than a simulated population."""
    log_mu, log_sigma, logit_pi = decoder(z)
    pi = th.sigmoid(logit_pi).clamp(1e-9, 1 - 1e-9)
    sigma = log_sigma.clamp(-3, 3).exp()
    return (1 - pi) * (log_mu + 0.5 * sigma.pow(2)).exp().clamp(0, DECODE_CLAMP)


# -------------------------------------------------------------------- encode
def stage_encode(cfg, P, lf):
    import anndata as ad
    import pandas as pd
    import scanpy as sc
    log("\n=== ENCODE (frozen Stack-Large base) ===", lf)
    a = sc.read_h5ad(cfg["input_h5ad"])
    col = cfg["time_column"]
    if col not in a.obs:
        raise SystemExit(f"ERROR: obs has no column '{col}'. Present: {list(a.obs.columns)[:20]}")
    lab = a.obs[col].astype(str).values
    miss = [w for w in cfg["_order"] if w not in set(lab)]
    if miss:
        raise SystemExit(f"ERROR: time_points {miss} absent from obs['{col}']. "
                         f"Found: {sorted(set(lab))}")

    def grab(which):
        name = cfg[which]
        if name == "X":
            M = a.X
        elif name in a.layers:
            M = a.layers[name]
        else:
            raise SystemExit(f"ERROR: {which}='{name}' is neither 'X' nor a layer. "
                             f"Layers present: {list(a.layers)}")
        return M

    Craw, Lraw = grab("counts_layer"), grab("lognorm_layer")
    probe = Craw[:200]
    probe = probe.toarray() if hasattr(probe, "toarray") else np.asarray(probe)
    frac_noninteger = float(np.mean(np.abs(probe - np.round(probe)) > 1e-6))
    log(f"  counts_layer='{cfg['counts_layer']}': {100*frac_noninteger:.1f}% non-integer values", lf)
    if frac_noninteger > 0.01:
        log("  WARNING: that layer is not integer counts. SCT/scran residuals look like "
            "counts but are not -- the ZILN decoder models counts and will be misfit. "
            "Point counts_layer at the real integer matrix.", lf)
    probe = Lraw[:200]
    probe = probe.toarray() if hasattr(probe, "toarray") else np.asarray(probe)
    log(f"  lognorm_layer='{cfg['lognorm_layer']}': max={float(probe.max()):.2f}", lf)
    if float(probe.max()) > 50:
        log("  WARNING: lognorm_layer max > 50 -- this looks like counts, not log1p(CP10K). "
            "The Stack base expects log-normalised input.", lf)

    rng = np.random.RandomState(cfg["seed"])
    keep = []
    for w in cfg["_order"]:
        idx = np.where(lab == w)[0]
        if len(idx) < 500:
            log(f"  WARNING: {w} has only {len(idx)} cells (<500); subsampling is with "
                f"replacement so its training cells will be largely duplicated.", lf)
        keep.append(rng.choice(idx, min(cfg["cells_per_timepoint"], len(idx) * 4),
                               replace=len(idx) < cfg["cells_per_timepoint"]))
    keep = np.concatenate(keep)
    sub = a[keep].copy()
    sub.obs_names_make_unique()
    genes = sorted(map(str, sub.var_names))
    sub = sub[:, genes].copy()

    # Column indices of `genes` in the ORIGINAL object. Every matrix pulled out below is
    # indexed with these so counts, the encoder input and genes.json stay the same width.
    # Getting this wrong stays silent until the final stage: the decoder gets built from
    # the unfiltered counts width while genes.json holds the filtered list, and predict
    # dies assembling the output object after hours of training.
    pos = {g: i for i, g in enumerate(map(str, a.var_names))}
    gi = [pos[g] for g in genes]

    # drop genes detected in almost no cells: they cost decoder parameters and training
    # time while carrying no signal
    Cf = grab("counts_layer")[keep]
    Cf = Cf.toarray() if hasattr(Cf, "toarray") else np.asarray(Cf)
    Cf = np.asarray(Cf, dtype=np.float32)
    # `genes` is sorted by name and this matrix is in the object's own column order, so it
    # is reindexed whether or not the two widths agree.
    Cf = Cf[:, gi]
    det = (Cf > 0).mean(0)
    n0 = len(genes)
    sel = np.ones(n0, dtype=bool)
    if cfg["min_frac_cells_expressed"] > 0:
        sel &= det >= cfg["min_frac_cells_expressed"]
    if cfg["max_genes"] and int(sel.sum()) > cfg["max_genes"]:
        cut = np.sort(det[sel])[::-1][cfg["max_genes"] - 1]
        sel &= det >= cut
    if int(sel.sum()) < 200:
        log(f"  WARNING: the gene filter left only {int(sel.sum())} genes; relaxing "
            f"min_frac_cells_expressed may be needed.", lf)
    if int(sel.sum()) == 0:
        raise SystemExit("ERROR: the gene filter removed every gene. Lower "
                         "min_frac_cells_expressed.")
    genes = [g for g, k in zip(genes, sel) if k]
    gi = [pos[g] for g in genes]
    sub = sub[:, genes].copy()
    log(f"  gene filter: {n0} -> {len(genes)} genes "
        f"(detected in >= {100*cfg['min_frac_cells_expressed']:.1f}% of sampled cells). "
        f"The ZILN decoder has one output per gene, so this sets training cost.", lf)
    log(f"  encoding {sub.shape[0]} cells x {sub.shape[1]} genes", lf)

    # one joint call: extract_embeddings reloads the 217M-parameter checkpoint on every
    # invocation, so calling it per time point both wastes an hour and leaks GPU memory
    enc_in = sub.copy()
    if cfg["lognorm_layer"] != "X":
        enc_in.X = grab("lognorm_layer")[keep][:, gi]
    enc_in.var.index.name = None
    os.makedirs(P["cache"], exist_ok=True)
    tmp = os.path.join(P["cache"], "_stack_in.h5ad")
    enc_in.write_h5ad(tmp)
    from stack.cli.embedding import extract_embeddings
    t0 = time.time()
    emb, _ = extract_embeddings(
        checkpoint_path=cfg["stack_ckpt"], adata_path=tmp,
        genelist_path=cfg["stack_genes"], gene_name_col=None,
        batch_size=cfg["encode_batch_size"], num_workers=2,
        random_seed=cfg["seed"], max_samples=None,
        device=("cuda" if th.cuda.is_available() else "cpu"), show_progress=False)
    emb = np.asarray(emb, dtype=np.float32)
    log(f"  embeddings {emb.shape} in {(time.time()-t0)/60:.1f} min", lf)
    if emb.shape[1] != STACK_DIM:
        log(f"  NOTE: embedding width {emb.shape[1]} != expected {STACK_DIM}; the adapter "
            f"will be built to match the data.", lf)
    C = grab("counts_layer")[keep]
    C = C.toarray() if hasattr(C, "toarray") else np.asarray(C)
    C = np.asarray(C, dtype=np.float32)
    C = C[:, gi]
    assert C.shape[1] == len(genes), (C.shape, len(genes))
    np.save(P["emb"], emb)
    np.save(P["counts"], C)
    pd.DataFrame({"tp": lab[keep]}).to_csv(P["meta"], index=False)
    json.dump({"genes": genes, "emb_dim": int(emb.shape[1]),
               "t_mapping": cfg["_t"], "anchors": cfg["anchor_days"],
               "validate_on": cfg["validate_on"]}, open(P["genes"], "w"), indent=1)
    os.remove(tmp)
    log(f"  cached -> {P['cache']}", lf)


def _load_cache(P):
    import pandas as pd
    for k in ("emb", "counts", "meta", "genes"):
        if not os.path.exists(P[k]):
            raise SystemExit(f"ERROR: {P[k]} missing -- run the encode stage first")
    info = json.load(open(P["genes"]))
    return (np.load(P["emb"]), np.load(P["counts"]),
            pd.read_csv(P["meta"])["tp"].astype(str).values, info)


# --------------------------------------------------------------------- train
def stage_train(cfg, P, lf):
    sys.path.insert(0, cfg["ziln_dir"])
    from ziln_calib_model import ZILNCalibHead, ziln_nll
    log("\n=== TRAIN adapter + ZILN decoder ===", lf)
    dev = _dev()
    emb, C, tp, info = _load_cache(P)
    th.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    anc = set(cfg["anchor_days"])
    m = np.isin(tp, list(anc))
    log(f"  training on anchor cells only: {int(m.sum())} of {len(tp)} "
        f"({sorted(anc)}) | device={dev}", lf)
    Z = th.from_numpy(emb[m]); X = th.from_numpy(C[m])
    labs = tp[m]
    cats = sorted(set(labs))
    y = th.from_numpy(np.asarray([cats.index(c) for c in labs], dtype=np.int64))
    G = X.shape[1]
    adapter = Adapter(in_dim=info["emb_dim"], z_dim=Z_DIM).to(dev)
    decoder = ZILNCalibHead(latent_dim=Z_DIM, gene_size=G).to(dev)
    opt = AdamW(list(adapter.parameters()) + list(decoder.parameters()), lr=cfg["lr"])
    adapter.train(); decoder.train()
    t0 = time.time(); win = []
    for step in range(cfg["adapter_steps"]):
        idx = th.randint(0, Z.size(0), (cfg["adapter_batch"],))
        z = adapter(Z[idx].to(dev))
        log_mu, log_sigma, logit_pi = decoder(z)
        loss_z = ziln_nll(X[idx].to(dev), log_mu, log_sigma, logit_pi)
        lab_b = y[idx].to(dev)
        loss_c = th.tensor(0.0, device=dev)
        u = th.unique(lab_b)
        for l_ in u:
            s = lab_b == l_
            if s.sum() >= 2:
                loss_c = loss_c + z[s].var(0).mean()
        loss = loss_z + 0.1 * loss_c / max(u.numel(), 1)
        opt.zero_grad(); loss.backward()
        th.nn.utils.clip_grad_norm_(
            list(adapter.parameters()) + list(decoder.parameters()), 5.0)
        opt.step()
        win.append(float(loss_z.detach()))
        if (step + 1) % 2000 == 0 or step == 0:
            log(f"  [step {step+1:6d}/{cfg['adapter_steps']}] ziln_nll="
                f"{np.mean(win[-2000:]):.4f}  elapsed={(time.time()-t0)/60:.1f}m", lf)
    os.makedirs(P["runs"], exist_ok=True)
    th.save({"adapter": adapter.state_dict(), "decoder": decoder.state_dict(),
             "gene_size": G, "emb_dim": info["emb_dim"], "cats": cats,
             "steps": cfg["adapter_steps"]}, P["adapter"])
    log(f"  final ziln_nll {np.mean(win[-2000:]):.4f}  -> {P['adapter']}", lf)


def _load_adapter(cfg, P, dev):
    sys.path.insert(0, cfg["ziln_dir"])
    from ziln_calib_model import ZILNCalibHead
    if not os.path.exists(P["adapter"]):
        raise SystemExit(f"ERROR: {P['adapter']} missing -- run the train stage first")
    sd = th.load(P["adapter"], map_location="cpu", weights_only=False)
    adapter = Adapter(in_dim=sd["emb_dim"], z_dim=Z_DIM).to(dev)
    adapter.load_state_dict(sd["adapter"]); adapter.eval()
    decoder = ZILNCalibHead(latent_dim=Z_DIM, gene_size=sd["gene_size"]).to(dev)
    decoder.load_state_dict(sd["decoder"]); decoder.eval()
    for p in list(adapter.parameters()) + list(decoder.parameters()):
        p.requires_grad_(False)
    return adapter, decoder, sd


# ----------------------------------------------------------------------- sde
def stage_sde(cfg, P, lf):
    from geomloss import SamplesLoss
    log("\n=== SDE (transport between every ordered pair of anchors) ===", lf)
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
    log(f"  {len(pairs)} ordered pairs: {pairs}", lf)
    t_lo = min(cfg["_t"][d] for d in cfg["anchor_days"])
    t_hi = max(cfg["_t"][d] for d in cfg["anchor_days"])
    sde = BellSDE(dim=Z_DIM, t_lo=t_lo, t_hi=t_hi).to(dev)
    opt = AdamW(sde.parameters(), lr=cfg["lr"])
    sk = SamplesLoss(loss="sinkhorn", p=2, blur=0.1)
    os.makedirs(P["sde_dir"], exist_ok=True)
    t0 = time.time(); win = []; saved = []
    for step in range(cfg["sde_steps"]):
        di, dj = pairs[np.random.randint(len(pairs))]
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
    log("  The last checkpoint is not automatically the best: on our 4-day data a long "
        "budget overfit the anchors and lost 0.11 on the held-out day. The validate "
        "stage scores every checkpoint and picks by held-out performance.", lf)


def _sde_ckpts(P):
    if not os.path.isdir(P["sde_dir"]):
        return []
    return sorted(os.path.join(P["sde_dir"], f) for f in os.listdir(P["sde_dir"])
                  if f.endswith(".pt"))


def _load_sde(path, dev):
    sd = th.load(path, map_location="cpu", weights_only=False)
    sde = BellSDE(dim=Z_DIM, t_lo=sd["t_lo"], t_hi=sd["t_hi"]).to(dev)
    sde.load_state_dict(sd["sde"]); sde.eval()
    return sde


@th.no_grad()
def _predict_at(adapter, decoder, sde, emb_anchor, t_from, t_to, cfg, dev, mode="mean"):
    z = adapter(th.from_numpy(emb_anchor).to(dev))
    z = integrate(sde, z, t_from, t_to, cfg["sde_int_steps"])
    return (ziln_mean if mode == "mean" else ziln_sample)(decoder, z).cpu().numpy()


# ------------------------------------------------------------------ validate
def stage_validate(cfg, P, lf):
    from scipy.stats import pearsonr
    log("\n=== VALIDATE (held-out days; picks the SDE checkpoint) ===", lf)
    cks = _sde_ckpts(P)
    if not cks:
        raise SystemExit("ERROR: no SDE checkpoints -- run the sde stage first")
    if not cfg["validate_on"]:
        log("  validate_on is empty -- NOTHING IS VALIDATED. Every sequenced day is an "
            "anchor, so there is no held-out evidence that the generated profiles are "
            "right. Treat them as untested hypotheses, not predictions.", lf)
        json.dump({"validated": False, "sde_ckpt": cks[-1]}, open(P["chosen"], "w"), indent=1)
        return cks[-1]
    dev = _dev()
    emb, C, tp, info = _load_cache(P)
    adapter, decoder, _ = _load_adapter(cfg, P, dev)
    rng = np.random.default_rng(cfg["seed"])
    start = min(cfg["anchor_days"], key=lambda d: cfg["_t"][d])
    ea = emb[tp == start]
    ea = ea[rng.choice(len(ea), min(cfg["n_cells_predict"], len(ea)), replace=False)]
    # A correlation over every gene is inflated by the many genes that barely move:
    # they agree trivially. The honest headline is the correlation restricted to genes
    # that actually change across the measured time points, so both are reported and
    # the checkpoint is chosen on the dynamic subset.
    meas_mat = np.vstack([C[tp == d].mean(0) for d in cfg["_order"] if (tp == d).sum() > 0])
    span = np.log1p(meas_mat).max(0) - np.log1p(meas_mat).min(0)
    dyn = span >= max(0.25, float(np.percentile(span, 90)) * 0.1)
    log(f"  scoring on {int(dyn.sum())} dynamic genes of {len(dyn)} "
        f"(log1p range >= {max(0.25, float(np.percentile(span,90))*0.1):.2f}); "
        f"the all-gene number is reported alongside but is inflated by flat genes", lf)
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

    rows, best, best_s, best_sel = [], None, -np.inf, -np.inf
    for ck in cks:
        sde = _load_sde(ck, dev)
        rs, rs_all, sks = {}, {}, {}
        for d in cfg["validate_on"]:
            meas = C[tp == d]
            if meas.shape[0] == 0:
                continue
            pred = _predict_at(adapter, decoder, sde, ea, cfg["_t"][start],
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
        # Checkpoints are selected on the PRIMARY metric, not the correlation. Selecting
        # on a quantity we then decline to headline would be incoherent, and the two
        # disagree: on our acceptance run the correlation favoured the model while the
        # skill score showed it carrying 70% more squared error than the comparator.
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
        if sel > best_sel:
            best_sel, best_s, best = sel, s, ck
    pt, wt = cfg["pass_threshold"], cfg["warn_threshold"]
    verdict = "PASS" if best_s >= pt else ("WARN" if best_s >= wt else "FAIL")
    log(f"\n  best by skill: {os.path.basename(best)}  skill = {best_sel:+.4f}  "
        f"(held-out r = {best_s:.4f} -> accuracy gate {verdict})", lf)
    if len(rows) > 1:
        by_r = max(rows, key=lambda x: x["mean_r_dynamic"])["ckpt"]
        if by_r != os.path.basename(best):
            log(f"  NOTE: the correlation would have picked {by_r} instead. The two "
                f"metrics disagree; the skill score is the one that penalises magnitude.", lf)
    log({"PASS": "  usable. Still validate any single gene you intend to quote.",
         "WARN": "  trends only; do not trust individual genes. Report this r with any figure.",
         "FAIL": "  do not use. Check in this order: are time_points proportional to real "
                 "elapsed time? is counts_layer really integer counts? are there enough "
                 "cells per anchor? is batch confounded with time?"}[verdict], lf)
    if best == _sde_ckpts(P)[-1] and len(rows) > 1:
        log("  (the best happened to be the last checkpoint -- consider a longer budget)", lf)
    elif len(rows) > 1:
        log(f"  (the last checkpoint scored skill "
            f"{rows[-1]['mean_skill_vs_interpolation']:+.4f}; training past the chosen "
            f"step made it worse -- this is the overfitting we saw on 4-day data)", lf)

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
        predM = _predict_at(adapter, decoder, sde_b, ea, cfg["_t"][start],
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
               "selection_metric": "skill score vs the interpolation comparator "
                                   "(correlation is secondary and is not used to select)",
               "verdict": verdict, "all_checkpoints": rows,
               "vs_interpolation_baseline": head,
               "n_dynamic_genes": int(dyn.sum()), "n_genes_total": int(len(dyn)),
               "metric": "Pearson r of log1p mean profile on DYNAMIC genes "
                         "(log1p range >= threshold across measured time points); "
                         "the all-gene figure is recorded too but is inflated by "
                         "genes that barely move",
               "start_anchor": start}, open(P["chosen"], "w"), indent=1)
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
    rng = np.random.default_rng(cfg["seed"])
    start = min(cfg["anchor_days"], key=lambda d: cfg["_t"][d])
    ea = emb[tp == start]
    ea = ea[rng.choice(len(ea), min(cfg["n_cells_predict"], len(ea)), replace=False)]
    want = {}
    for d in cfg["predict_days"]:
        if d not in cfg["_t"]:
            raise SystemExit(f"ERROR: predict_days has '{d}', which is not in time_points. "
                             f"To ask for an unmeasured time, put its t in predict_t.")
        want[float(cfg["_t"][d])] = d
    for t in cfg["predict_t"]:
        want.setdefault(float(t), None)
    blocks, meta, scored = {}, [], {}
    for t in sorted(want):
        if not (0.0 <= t <= 1.0):
            raise SystemExit(f"ERROR: requested t={t} is outside [0,1]; the SDE was only "
                             f"trained between the first and last anchor.")
        pred = _predict_at(adapter, decoder, sde, ea, cfg["_t"][start], t, cfg, dev)
        blocks[t] = pred
        meta += [t] * pred.shape[0]
        lbl = want[t] or next((k for k, v in cfg["_t"].items() if abs(v - t) < 1e-3), None)
        line = f"  t={t:.4f}  {pred.shape[0]} cells"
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
    out = ad.AnnData(X=Xg, obs=pd.DataFrame({"t": meta},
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
            t = cfg["_t"][d]
            col = min(means.columns, key=lambda c: abs(float(c.split("=")[1]) - t))
            err += np.abs(means[col].values - meas[d].values)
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
    log(f"\n{'='*72}\nStack-BASCOT pipeline | {time.strftime('%Y-%m-%d %H:%M')} | "
        f"stages: {only}\n  config: {a.config}\n  device: {_dev()}\n{'='*72}", lf)
    log(f"  time points {cfg['_order']} -> t "
        f"{[round(cfg['_t'][k], 4) for k in cfg['_order']]}", lf)
    log(f"  SDE anchors: {cfg['anchor_days']}   held out: {cfg['validate_on']}", lf)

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
        if chosen is None:
            if os.path.exists(P["chosen"]):
                chosen = json.load(open(P["chosen"]))["sde_ckpt"]
            else:
                cks = _sde_ckpts(P)
                if not cks:
                    raise SystemExit("ERROR: no SDE checkpoints -- run the sde stage")
                chosen = cks[-1]
                log("  WARNING: predicting with the LAST checkpoint because no validation "
                    "was run. Run the validate stage first.", lf)
        stage_predict(cfg, P, chosen, lf)
    log(f"\nDONE. outputs in {P['root']}", lf)


if __name__ == "__main__":
    main()
