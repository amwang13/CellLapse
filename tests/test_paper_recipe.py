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
     adapter -> SDE, seed 1000 + seed -> one ZILN draw per cell, seed 7000 + seed), unrounded;
  5. a run directory trained with another config is refused;
  6. the validate stage scores the held-out time point by the Wasserstein-1 distance of the paper:
     its CellLapse row is recomputed here from the cells generate_cells.py wrote and must be
     identical, the floor is below the unchanged start cells, and no held-out cell enters a fit;
  7. by default the check has no Waddington-OT row; with waddington_ot_reference: true the row
     is present when the optional `wot` package is installed, and without the package the
     stage still runs and says the reference was not computed;
  8. a second, smaller run: two held-out time points, one too small to score, fewer than 50
     genes (so fewer than 50 principal components);
  9. the scorer returns fixed values on a fixed input. Those values were produced by the
     implementation that reproduces the archived numbers of the paper's own scorer on all 14
     withheld days of the two organoid courses (difference 0), so a change here is a change
     away from the paper.
"""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CL = os.path.join(ROOT, "celllapse")
TIMES = {"D2": 2.0, "D3": 3.0, "D9": 9.0, "D20": 20.0}; ANCHORS_SHUFFLED = ["D20", "D2", "D9"]; HELD = ["D3"]
A_STEPS = S_STEPS = 300; SEED = 42; G = 120; N = 400
GOLDEN = [13.588396, 0.050277, 12.875116, 0.0]      # check 9


def make_cache(out, sizes=None, G=G):
    rs = np.random.RandomState(0); os.makedirs(os.path.join(out, "cache"), exist_ok=True); os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    emb, C, tp = [], [], []
    for k, d in enumerate(TIMES):
        N = (sizes or {}).get(d, globals()["N"])
        emb.append(rs.normal(0.3 * k, 1.0, (N, 1600)).astype(np.float32))
        C.append(rs.poisson(rs.gamma(0.3, 2.0 + k, (1, G)), (N, G)).astype(np.float32)); tp += [d] * N
    np.save(f"{out}/cache/stack_emb.npy", np.vstack(emb)); np.save(f"{out}/cache/counts.npy", np.vstack(C))
    import pandas as pd
    pd.DataFrame({"tp": tp, "cell": [f"bc{i}" for i in range(len(tp))]}).to_csv(f"{out}/cache/meta.csv", index=False)
    json.dump({"genes": [f"G{i}" for i in range(G)], "emb_dim": 1600}, open(f"{out}/cache/genes.json", "w"))


def write_config(out, path, anchors=ANCHORS_SHUFFLED, held=HELD):
    open(path, "w").write(f"""input_h5ad: {out}/unused.h5ad
counts_layer: counts
time_column: day
time_points: {{{', '.join(f"'{k}': {v}" for k, v in TIMES.items())}}}
anchor_days: {anchors}
validate_on: {held}
predict_days: {held}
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
    if mode in ("user", "small"):
        import stack_pipeline as sp
        cfg = sp.load_config(cfg_path); P = sp.paths(cfg); lf = open(os.path.join(out, "pipeline.log"), "a")
        assert mode == "small" or cfg["anchor_days"] == ["D2", "D9", "D20"], cfg["anchor_days"]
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

    # 6. validate stage == an independent recomputation from the cells generate_cells.py wrote
    import heldout_scoring as hs
    pipe = os.path.join(CL, "stack_pipeline.py")
    def validate(cfg_file, hide_wot=False):
        code = ("import sys, runpy\n" + ("sys.modules['wot'] = None\n" if hide_wot else "") +
                f"sys.argv = [{pipe!r}, '--config', {cfg_file!r}, '--only', 'validate']\nrunpy.run_path({pipe!r}, run_name='__main__')\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("FAIL: validate stage")
        return r.stdout
    has_wot = True
    try: import wot  # noqa: F401
    except Exception: has_wot = False
    log_ = validate(cfg_path); J = json.load(open(P["chosen"])); H = J["heldout"]["D3"]; W = H["w1"]
    assert J["validated"] and H["status"] == "scored" and H["flanking_training_time_points"] == ["D2", "D9"], H
    assert not any(k in json.dumps(J).lower() for k in ("pearson", "skill", "verdict", "linear interpolation")), "a mean-expression read-out is back"
    order = sorted(TIMES, key=TIMES.get); perm = hs.fixed_permutation(tp, order); anchors = [d for d in order if d not in HELD]
    B = hs.Basis(hs.scoring_space(C[np.concatenate([perm[d][:hs.N_FIT] for d in anchors])]))
    hp = perm["D3"]; nA = len(hp) // 2; Ph = B.project(hs.scoring_space(C[hp])); n_side = H["n_cells_per_side"]
    sel3 = (g.obs["time"].round(6) == 3.0).values
    mine = hs.score(Ph[:nA], {"m": (B.project(hs.scoring_space(g.X[sel3].toarray())), f"{hs.TAG_MODEL}|{SEED}"),
                              "s": (B.project(hs.scoring_space(C[tp == "D2"])), f"{hs.TAG_START}|-1"),
                              "f": (Ph[nA:], f"{hs.TAG_FLOOR}|-1")}, n_side)
    dm = max(abs(mine["m"]["w1"] - W[sp.ROW_MODEL]["w1"]), abs(mine["s"]["w1"] - W[sp.ROW_START]["w1"]), abs(mine["f"]["w1"] - W[sp.ROW_FLOOR]["w1"]))
    print(f"6. validate stage: CellLapse W1 {W[sp.ROW_MODEL]['w1']:.4f}, start unchanged {W[sp.ROW_START]['w1']:.4f}, floor {W[sp.ROW_FLOOR]['w1']:.4f} "
          f"({n_side} cells per side); vs recomputation from generate_cells.py max |difference| = {dm:.3g}")
    assert dm < 1e-9 and W[sp.ROW_FLOOR]["w1"] < W[sp.ROW_START]["w1"] and W[sp.ROW_FLOOR]["w1"] < W[sp.ROW_MODEL]["w1"]
    A = J["leakage_audit"]; assert A["principal_components_fitted_on"] == anchors and A["heldout_cells_in_any_fit"] is False

    # 7. Waddington-OT is off by default; opt-in, with and without the optional package
    assert list(W) == [sp.ROW_MODEL, sp.ROW_START, sp.ROW_FLOOR] and "waddington_ot" not in H and "addington" not in log_, (list(W), log_[-800:])
    assert "closer_to_measured_cells" not in json.dumps(J) and "addington" not in json.dumps(J), J
    cfg_wot = os.path.join(tmp, "with_wot.yaml"); open(cfg_wot, "w").write(open(cfg_path).read() + "waddington_ot_reference: true\n")
    if has_wot:
        validate(cfg_wot); J1 = json.load(open(P["chosen"])); W1_ = J1["heldout"]["D3"]["w1"]
        assert sp.ROW_WOT in W1_ and W1_[sp.ROW_WOT]["w1"] > W1_[sp.ROW_FLOOR]["w1"] and "closer_to_measured_cells" not in json.dumps(J1), W1_
        assert J1["leakage_audit"]["waddington_ot_reference"]["highly_variable_genes_chosen_on"] == anchors and abs(W1_[sp.ROW_MODEL]["w1"] - W[sp.ROW_MODEL]["w1"]) < 1e-9
    log2 = validate(cfg_wot, hide_wot=True); J2 = json.load(open(P["chosen"])); H2 = J2["heldout"]["D3"]
    assert sp.ROW_WOT not in H2["w1"] and "not computed" in H2["waddington_ot"]["status"] and "not installed" in log2
    assert J2["leakage_audit"]["waddington_ot_reference"]["transport_map_computed_on"] is None and abs(H2["w1"][sp.ROW_MODEL]["w1"] - W[sp.ROW_MODEL]["w1"]) < 1e-9
    print("7. Waddington-OT: no row by default; with waddington_ot_reference: true " +
          (f"the row is present (W1 {W1_[sp.ROW_WOT]['w1']:.4f})" if has_wot else "(wot is not installed here, row not tested)") +
          "; without the package the stage still runs and says the reference was not computed")
    validate(cfg_path)

    # 8. small run: two held-out time points, one too small, fewer than 50 genes
    out8 = os.path.join(tmp, "small"); make_cache(out8, sizes={"D2": 120, "D3": 120, "D9": 60, "D20": 120}, G=40)
    cfg8 = os.path.join(tmp, "small.yaml"); write_config(out8, cfg8, anchors=["D2", "D20"], held=["D3", "D9"])
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "small", out8, cfg8], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("FAIL: training of the small run")
    log8 = validate(cfg8); J8 = json.load(open(os.path.join(out8, "runs", "chosen.json"))); a8, b8 = J8["heldout"]["D3"], J8["heldout"]["D9"]
    assert J8["validated"] and a8["status"] == "scored" and a8["n_cells_per_side"] == 60 and a8["n_principal_components"] == 40, a8
    assert b8["status"].startswith("not scored") and "w1" not in b8, b8
    assert a8["flanking_training_time_points"] == ["D2", "D20"] and J8["leakage_audit"]["principal_components_fitted_on"] == ["D2", "D20"]
    assert "only 40 principal components" in log8 and "fewer than 1,000 cells per side" in log8
    print("8. small run: D3 scored with 60 cells per side in 40 principal components; D9 (60 cells) reported as too small; training time points only in every fit")

    # 9. fixed input -> fixed values
    rs9 = np.random.RandomState(7); mu = rs9.gamma(0.5, 2.0, (1, 300))
    cnt = lambda n, f: rs9.poisson(mu * f, (n, 300)).astype(np.float32)
    B9 = hs.Basis(hs.scoring_space(cnt(600, 1.0))); T9 = B9.project(hs.scoring_space(cnt(400, 1.3)))
    r9 = hs.score(T9[:200], {"a": (B9.project(hs.scoring_space(cnt(500, 1.0))), f"{hs.TAG_MODEL}|42"), "f": (T9[200:], f"{hs.TAG_FLOOR}|-1")}, 200)
    got9 = [r9["a"]["w1"], r9["a"]["sd"], r9["f"]["w1"], r9["f"]["sd"]]
    print("9. scorer on a fixed input:", " ".join(f"{v:.6f}" for v in got9))
    Xr = np.repeat(cnt(3, 1.0), 40, axis=0); Br = hs.Basis(hs.scoring_space(Xr)); assert Br.n_pc == 2 and np.isfinite(Br.project(hs.scoring_space(Xr))).all(), Br.n_pc
    try: hs.Basis(hs.scoring_space(np.ones((30, 20), np.float32))); raise SystemExit("FAIL: constant training cells were accepted")
    except ValueError: pass
    print("   rank-deficient training cells: only the components that vary are kept; constant cells are refused")
    assert GOLDEN is not None and np.allclose(got9, GOLDEN, atol=2e-4), ("the scorer changed", got9, GOLDEN)
    print("ALL PASS")


if __name__ == "__main__":
    main()
