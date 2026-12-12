# sq_turf_A.py -- registry section 99, part A: Squidiff's own read-outs (He et al., Nat Methods 2026, Fig. 2c,g and Fig. 3b,c; code
# squidiff_on_differentiation.ipynb cal_metric, squidiff_on_genepertb.ipynb calculate_metrics / calculate_overlap) applied to the ARCHIVED
# pseudobulks of the leave-one-day-out design (interp_gen/scores) and the first+last design (interp_gen/shape/e0/scores46).
# Each comparator is scored in its own gene space, StackOT in the same space. No model is run; nothing is re-sampled.
# Optional: SCGEN=1 adds scGen pseudobulks from /u/scratch/a/amwang/interp_gen_scgen (part C) in the Squidiff space.
import os, sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import r2_score
W = "/u/project/xyang123/amwang/project/BarbaraCell/interp_gen"; OUT = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS"
DESIGNS = {"leave_one_day_out": f"{W}/scores", "first_and_last": f"{W}/shape/e0/scores46"}
SEEDS = [42, 43, 44]; ST = "Stack_R1_without_composition_component"
COMP = {"sq2": [("Squidiff", "Squidiff_path_flank_nonoise"), ("Squidiff_firstlast_path", "Squidiff_path_firstlast_nonoise")],
        "sq500": [("Squidiff_default_noise_FAILED", "Squidiff_path_flank")], "scnode": [("scNODE", "scNODE")], "cfm": [("OT-CFM", "OT_CFM")]}
SPACE = {"sq2": "sq500", "sq500": "sq500", "scnode": "scnode2000", "cfm": "all"}
def metrics(p, t, s):
    dp, dt = p - s, t - s
    return {"pearson_mean": float(np.corrcoef(p, t)[0, 1]), "r2_mean_squidiff_order": float(r2_score(p, t)), "r2_mean": float(r2_score(t, p)),
            "pearson_delta": float(np.corrcoef(dp, dt)[0, 1]), "r2_delta_squidiff_order": float(r2_score(dp, dt)), "r2_delta": float(r2_score(dt, dp)),
            "opposite_sign_fraction": float(np.count_nonzero(((dp > 0) & (dt < 0)) | ((dp < 0) & (dt > 0))) / dp.size)}
rows = []
for design, D in DESIGNS.items():
    for grp, comps in COMP.items():
        for f in sorted(glob.glob(f"{D}/pb_{grp}_*_hold*.npz")):
            ds, hold = os.path.basename(f)[:-4].split("_")[-2], int(os.path.basename(f)[:-4].split("hold")[-1]); z = np.load(f); sp = SPACE[grp]
            t, s = z["truth"].astype(np.float64), z["start_day"].astype(np.float64)
            fb = f.replace(f"pb_{grp}_", "pb_sq500_" if grp == "sq2" else "pb_base_"); zb = np.load(fb) if os.path.exists(fb) else None
            if zb is not None: assert np.allclose(zb["truth"], z["truth"]) if zb["truth"].shape == z["truth"].shape else True
            def add(method, key, sd):
                k = f"{sp}|{key}|native|{sd}"
                src = z if k in z.files else (zb if (zb is not None and k in zb.files and zb["truth"].shape == z["truth"].shape) else None)
                if src is not None: rows.append({"design": design, "dataset": ds, "held_out_day": hold, "space": sp, "comparison": None, "method": method, "seed": sd, **metrics(src[k].astype(np.float64), t, s)})
                return
                if k in z.files: rows.append({"design": design, "dataset": ds, "held_out_day": hold, "space": sp, "comparison": None, "method": method, "seed": sd, **metrics(z[k].astype(np.float64), t, s)})
            for cname, key in comps:
                for sd in SEEDS:
                    add(cname, key, sd)
                    add("StackOT", ST, sd)
            if "linear_interp" in z.files: rows.append({"design": design, "dataset": ds, "held_out_day": hold, "space": sp, "method": "Linear interpolation", "seed": -1, **metrics(z["linear_interp"].astype(np.float64), t, s)})
# first+last design, official Squidiff stored samples (one model per course x seed trained on the first and last day; isp_sq_sample / ish_sq_nonoise)
for f in sorted(glob.glob(f"{DESIGNS['first_and_last']}/pb_sq500_*_hold*.npz")):
    ds, hold = os.path.basename(f)[:-4].split("_")[-2], int(os.path.basename(f)[:-4].split("hold")[-1]); z = np.load(f)
    t, s = z["truth"].astype(np.float64), z["start_day"].astype(np.float64); b = f"/u/scratch/a/amwang/interp_gen_sq/shape_e0/g500/{ds}"
    assert (np.load(f"{b}/aux.npz")["hvg_names"] == z["genes"]).all()
    for sd in SEEDS:
        for fn, key, name in [(f"gen_hold{hold}_nonoise.npz", "path_firstlast_nonoise", "Squidiff"), (f"gen_hold{hold}.npz", "path_firstlast", "Squidiff_default_noise_FAILED")]:
            if os.path.exists(f"{b}/seed{sd}/{fn}"):
                rows.append({"design": "first_and_last", "dataset": ds, "held_out_day": hold, "space": "sq500", "method": name, "seed": sd, **metrics(np.load(f"{b}/seed{sd}/{fn}")[key].mean(0).astype(np.float64), t, s)})
        if f"sq500|{ST}|native|{sd}" in z.files:
            rows.append({"design": "first_and_last", "dataset": ds, "held_out_day": hold, "space": "sq500", "method": "StackOT", "seed": sd, **metrics(z[f"sq500|{ST}|native|{sd}"].astype(np.float64), t, s)})
if os.environ.get("SCGEN") == "1":                       # part C, Squidiff space; truth / start from the same pseudobulk file
    for design, D in DESIGNS.items():
        for f in sorted(glob.glob(f"{D}/pb_sq500_*_hold*.npz")):
            ds, hold = os.path.basename(f)[:-4].split("_")[-2], int(os.path.basename(f)[:-4].split("hold")[-1]); z = np.load(f)
            t, s = z["truth"].astype(np.float64), z["start_day"].astype(np.float64)
            for sd in SEEDS:
                g = f"/u/scratch/a/amwang/interp_gen_scgen/g500/{ds}_hold{hold}/seed{sd}/gen.npz"
                if not os.path.exists(g): continue
                if design == "leave_one_day_out":
                    rows.append({"design": design, "dataset": ds, "held_out_day": hold, "space": "sq500", "method": "scGen", "seed": sd, **metrics(np.load(g)["path_flank"].mean(0).astype(np.float64), t, s)})
            for sd in SEEDS:
                g0 = f"/u/scratch/a/amwang/interp_gen_scgen/shape_e0/g500/{ds}/seed{sd}/gen_hold{hold}.npz"
                if design == "first_and_last" and os.path.exists(g0):
                    rows.append({"design": design, "dataset": ds, "held_out_day": hold, "space": "sq500", "method": "scGen", "seed": sd, **metrics(np.load(g0)["path_firstlast"].mean(0).astype(np.float64), t, s)})
df = pd.DataFrame(rows).drop(columns=["comparison"]).drop_duplicates(subset=["design", "dataset", "held_out_day", "space", "method", "seed"])
df.to_csv(f"{OUT}/sq_turf_A_rows.csv", index=False)
# paired differences (section 97 rule): per held-out day, seed-mean StackOT minus seed-mean comparator, bootstrap over held-out days within course
MET = ["pearson_mean", "r2_mean_squidiff_order", "r2_mean", "pearson_delta", "r2_delta_squidiff_order", "r2_delta", "opposite_sign_fraction"]
rng = np.random.default_rng(99); out = []
for (design, ds, sp), d in df.groupby(["design", "dataset", "space"]):
    per = d[d.seed >= 0].groupby(["method", "held_out_day"])[MET].mean()
    if "StackOT" not in per.index.get_level_values(0): print("NO StackOT in", design, ds, sp); continue
    for comp in [m for m in per.index.get_level_values(0).unique() if m != "StackOT"]:
        a, b = per.loc["StackOT"], per.loc[comp]; days = sorted(set(a.index) & set(b.index))
        for m in MET:
            diff = (a.loc[days, m] - b.loc[days, m]).values; sign = -1 if m == "opposite_sign_fraction" else 1
            bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
            better, worse = (lo > 0, hi < 0) if sign > 0 else (hi < 0, lo > 0)
            call = "StackOT better" if better else ("comparator better" if worse else "not separable")
            out.append({"design": design, "dataset": ds, "space": sp, "comparator": comp, "metric": m, "n_days": len(days), "stackot": float(a.loc[days, m].mean()), "comparator_value": float(b.loc[days, m].mean()),
                        "diff": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "days_stackot_better": int(np.sum(sign * diff > 0)), "call": call})
res = pd.DataFrame(out); res.to_csv(f"{OUT}/sq_turf_A_summary.csv", index=False)
print(res[res.metric.isin(["pearson_mean", "r2_mean", "r2_delta", "opposite_sign_fraction"])].round(3).to_string())
