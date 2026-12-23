#!/usr/bin/env python
"""Does `celllapse/stack_pipeline.py` train and generate the way the paper's own scripts do?

    python tests/test_paper_recipe.py            # CPU, about two minutes, no download

It builds a small synthetic cache (three training time points at uneven times and one held-out
time point), then trains twice in separate processes:

  A  the user pipeline:      stack_pipeline.stage_train + stage_sde, driven by a config whose
                             anchor_days are listed out of order;
  B  the paper's procedure:  the pinned engine (celllapse/paper/stack_pipeline.py) driven the way
                             celllapse/paper/interp_train_r1.py drives it -- stage_train, then
                             stage_sde with the day pair of every step redirected to an
                             ADJACENT pair.

and checks that
  1. the engine file has the md5 the paper's scripts require, and the user pipeline runs it;
  2. A and B end with identical adapter, decoder and SDE weights;
  3. training on every ordered pair instead (the pre-fix behaviour) gives DIFFERENT weights, so
     check 2 would catch a regression;
  4. generate_cells.py starts each requested time from the nearest preceding training time
     point, picks the start cells by the paper's rule (independent of the training seed), and
     its cells equal those of the paper's generation code (interp_score2.generate:
     adapter -> SDE, seed 1000 + seed -> one ZILN draw per cell, seed 7000 + seed), unrounded.
"""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CL = os.path.join(ROOT, "celllapse")
TIMES = {"D2": 2.0, "D3": 3.0, "D9": 9.0, "D20": 20.0}; ANCHORS_SHUFFLED = ["D20", "D2", "D9"]; HELD = ["D3"]
A_STEPS = S_STEPS = 300; SEED = 42; G = 120; N = 400


def make_cache(out):
    rs = np.random.RandomState(0); os.makedirs(os.path.join(out, "cache"), exist_ok=True); os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    emb, C, tp = [], [], []
    for k, d in enumerate(TIMES):
        emb.append(rs.normal(0.3 * k, 1.0, (N, 1600)).astype(np.float32))
        C.append(rs.poisson(rs.gamma(0.3, 2.0 + k, (1, G)), (N, G)).astype(np.float32)); tp += [d] * N
    np.save(f"{out}/cache/stack_emb.npy", np.vstack(emb)); np.save(f"{out}/cache/counts.npy", np.vstack(C))
    import pandas as pd
    pd.DataFrame({"tp": tp, "cell": [f"bc{i}" for i in range(len(tp))]}).to_csv(f"{out}/cache/meta.csv", index=False)
    json.dump({"genes": [f"G{i}" for i in range(G)], "emb_dim": 1600}, open(f"{out}/cache/genes.json", "w"))


def write_config(out, path):
    open(path, "w").write(f"""input_h5ad: {out}/unused.h5ad
counts_layer: counts
time_column: day
time_points: {{{', '.join(f"'{k}': {v}" for k, v in TIMES.items())}}}
anchor_days: {ANCHORS_SHUFFLED}
validate_on: {HELD}
predict_days: {HELD}
predict_times: [5, 9, 15]
output_dir: {out}
stack_ckpt: {__file__}
stack_genes: {__file__}
adapter_steps: {A_STEPS}
sde_steps: {S_STEPS}
sde_save_every: 100
seed: {SEED}
n_cells_predict: 250
""")


def worker(mode, out, cfg_path):
    import torch as th
    th.set_num_threads(1); sys.path.insert(0, CL)
    if mode == "user":
        import stack_pipeline as sp
        cfg = sp.load_config(cfg_path); P = sp.paths(cfg); lf = open(os.path.join(out, "pipeline.log"), "a")
        assert cfg["anchor_days"] == ["D2", "D9", "D20"], cfg["anchor_days"]
        info = json.load(open(P["genes"])); info["made_with"] = sp._fingerprint(cfg, "encode"); json.dump(info, open(P["genes"], "w"))
        sp.stage_train(cfg, P, lf); sp.stage_sde(cfg, P, lf)
        return
    sys.path.insert(0, os.path.join(CL, "paper")); import stack_pipeline as sp          # the pinned engine, as the paper's scripts import it
    assert hashlib.md5(open(sp.__file__, "rb").read()).hexdigest() == "1d38dbc85d1a0b66d19dae3936f8f05d", sp.__file__
    tmax = max(TIMES.values()); train = sorted([d for d in TIMES if d not in HELD], key=TIMES.get)
    cfg = {"seed": SEED, "anchor_days": train, "_t": {d: TIMES[d] / tmax for d in TIMES}, "_order": train, "validate_on": [], "lr": 1e-3, "adapter_steps": A_STEPS, "adapter_batch": 256,
           "sde_steps": S_STEPS, "sde_batch": 128, "sde_int_steps": 80, "sde_save_every": 100, "ziln_dir": CL, "output_dir": out}
    P = sp.paths(cfg); lf = open(os.path.join(out, "pipeline.log"), "a"); sp.stage_train(cfg, P, lf)
    if mode == "paper":                                                                 # the restriction of interp_train_r1.py, verbatim
        anc = cfg["anchor_days"]; pairs = [(i, j) for i in anc for j in anc if cfg["_t"][j] > cfg["_t"][i]]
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
    sp.stage_sde(cfg, P, lf)                                                            # mode "allpairs": the engine's default, every ordered pair


def weights(out):
    import torch as th
    a = th.load(f"{out}/runs/adapter_decoder.pt", map_location="cpu", weights_only=False); s = th.load(f"{out}/runs/sde/sde_step{S_STEPS:06d}.pt", map_location="cpu", weights_only=False)
    flat = lambda d: {k: v for k, v in d.items() if hasattr(v, "shape")}
    w = {}
    for name, obj in (("adapter_decoder", a), ("sde", s["sde"])):
        for k, v in obj.items():
            if isinstance(v, dict): w.update({f"{name}.{k}.{kk}": vv for kk, vv in flat(v).items()})
            elif hasattr(v, "shape"): w[f"{name}.{k}"] = v
    return w


def maxdiff(a, b):
    import torch as th
    assert a.keys() == b.keys() and len(a) > 10
    return max(float((a[k].double() - b[k].double()).abs().max()) for k in a)


def main():
    if len(sys.argv) > 1: return worker(*sys.argv[1:4])
    import torch as th
    eng = os.path.join(CL, "paper", "stack_pipeline.py")
    assert hashlib.md5(open(eng, "rb").read()).hexdigest() == "1d38dbc85d1a0b66d19dae3936f8f05d"
    for f in ("interp_common.py", "interp_train_r1.py", "interp_score2.py", "encode_modeC.py"): assert os.path.exists(os.path.join(CL, "paper", f)), f
    assert 'PIPE_MD5 = "1d38dbc85d1a0b66d19dae3936f8f05d"' in open(os.path.join(CL, "paper", "interp_common.py")).read()
    print("1. engine md5 OK; the paper's scripts sit beside it")
    tmp = tempfile.mkdtemp(prefix="celllapse_test_"); runs = {}
    for mode in ("user", "paper", "allpairs"):
        out = os.path.join(tmp, mode); make_cache(out); cfg = os.path.join(tmp, f"{mode}.yaml"); write_config(out, cfg); runs[mode] = (out, cfg)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), mode, out, cfg], capture_output=True, text=True)
        if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(f"FAIL: training in mode {mode}")
    wu, wp, wa = (weights(runs[m][0]) for m in ("user", "paper", "allpairs"))
    d = maxdiff(wu, wp); print(f"2. user pipeline vs the paper's procedure: max |weight difference| = {d:.3g} over {len(wu)} tensors"); assert d == 0.0, "user pipeline and paper procedure diverge"
    d2 = maxdiff({k: v for k, v in wp.items() if k.startswith("sde")}, {k: v for k, v in wa.items() if k.startswith("sde")})
    print(f"3. adjacent pairs vs every ordered pair (control): max |SDE weight difference| = {d2:.3g}"); assert d2 > 1e-4, "the control did not differ; check 2 is not informative"
    out, cfg_path = runs["user"]; sys.path.insert(0, CL); import stack_pipeline as sp, anndata as ad
    cfg = sp.load_config(cfg_path); P = sp.paths(cfg); json.dump({"sde_ckpt": sp._final_ckpt(cfg, P)}, open(P["chosen"], "w"))
    r = subprocess.run([sys.executable, os.path.join(CL, "generate_cells.py"), "--config", cfg_path], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("FAIL: generate_cells.py")
    g = ad.read_h5ad(os.path.join(P["results"], "generated_cells.h5ad")); got = dict(zip(g.obs["time"].round(6), g.obs["start_time_point"]))
    assert got == {3.0: "D2", 5.0: "D2", 9.0: "D9", 15.0: "D9"}, got
    emb, C, tp, info = sp._load_cache(P); dev = th.device("cpu"); adapter, decoder, _ = sp.engine._load_adapter(cfg, P, dev); sde = sp.engine._load_sde(sp._final_ckpt(cfg, P), dev)
    sel = (g.obs["time"].round(6) == 5.0).values; cells = sp._load_cells(P)
    rs_ = np.random.RandomState(1234); perm = {d: rs_.permutation(np.where(tp == d)[0]) for d in sorted(TIMES, key=TIMES.get)}      # interp_score2.py, lines 19 and 103
    idx = np.sort(perm["D2"][-250:]); assert list(cells[idx]) == list(g.obs["start_cell"][sel]), "start cells differ from the paper's rule"
    with th.no_grad():                                                                  # interp_score2.generate, written out
        z0 = adapter(th.from_numpy(emb[idx])); th.manual_seed(1000 + SEED); np.random.seed(1000 + SEED)
        z = sp.engine.integrate(sde, z0, 2.0 / 20.0, 5.0 / 20.0, 80); th.manual_seed(7000 + SEED)
        x = np.vstack([sp.engine.ziln_sample(decoder, z[i:i + 1000]).numpy() for i in range(0, len(idx), 1000)])
    gx = g.X[sel].toarray(); d3 = float(np.abs(gx - x).max()); zf = float((gx == 0).mean()); nonint = float((np.abs(gx - np.rint(gx)) > 1e-6)[gx > 0].mean())
    print(f"4. generation: start points {got}; vs the paper's generation code max |difference| = {d3:.3g}; zeros {zf:.2f}; non-integer among positives {nonint:.2f}")
    assert d3 == 0.0 and zf > 0 and nonint > 0.5
    c2 = cfg_path.replace(".yaml", "_changed.yaml"); open(c2, "w").write(open(cfg_path).read().replace("seed: 42", "seed: 43"))
    r = subprocess.run([sys.executable, os.path.join(CL, "generate_cells.py"), "--config", c2], capture_output=True, text=True)
    assert r.returncode != 0 and "different config" in (r.stdout + r.stderr), "a model trained with another seed was reused silently"
    print("5. a run directory trained with another config is refused, not reused")
    print("ALL PASS")


if __name__ == "__main__":
    main()
