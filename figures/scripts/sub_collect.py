# sub_collect.py -- registry 101: collect interp_gen/scores_sub/sub_*.json. Targets = hidden sub-populations that pass the half-B checks
# (share within 0.5-2x of half A and purity >= 0.7), judged in the all-gene space and frozen across gene spaces.
import glob, json, numpy as np, pandas as pd
R = "/u/project/xyang123/amwang/project/BarbaraCell/HANDOFF_20261126/RESULTS/"
d = pd.concat([pd.DataFrame(json.load(open(f))["rows"]) for f in sorted(glob.glob("/u/project/xyang123/amwang/project/BarbaraCell/interp_gen/scores_sub/sub_*.json"))], ignore_index=True)
d.to_csv(R + "sub_rows.csv", index=False); key = ["ds", "hold", "resolution", "subpop"]
a = d[(d.space == "all") & (d.method == "REF_half_B")].copy(); a["real"] = (a.share_half_B / a.share_half_A).between(0.5, 2) & (a.purity_half_B >= 0.7)
print("candidates / real targets per resolution:", a.groupby("resolution").real.agg(["size", "sum"]).to_dict())
d = d.merge(a[key + ["real"]], on=key); t = d[d.real].copy()
t["ratio"] = t.share / t.share_half_B; t["ratio_within"] = t.within_type_share / t.within_type_share_half_B; t["ratio_nogate"] = t.share_nogate / t.share_half_B_nogate
m = t.groupby(key + ["space", "method", "type", "share_half_B"], as_index=False)[["ratio", "ratio_within", "ratio_nogate", "share", "on_manifold_fraction"]].mean()   # seed mean
m.to_csv(R + "sub_targets.csv", index=False)
def summ(x):
    return pd.Series({"n_targets": len(x), "present_0.25x": int((x.ratio >= 0.25).sum()), "about_right_0.5-2x": int(((x.ratio >= 0.5) & (x.ratio <= 2)).sum()), "median_ratio": x.ratio.median(),
                      "within_type_about_right": int(((x.ratio_within >= 0.5) & (x.ratio_within <= 2)).sum()), "present_nogate": int((x.ratio_nogate >= 0.25).sum()), "on_manifold": x.on_manifold_fraction.mean()})
s = m.groupby(["resolution", "space", "ds", "method"]).apply(summ).reset_index(); s.to_csv(R + "sub_summary.csv", index=False)
pd.set_option("display.width", 250); print(s[s.resolution == 0.5].round(2).to_string(index=False))
# paired: StackOT against the references and comparators, per target (primary resolution)
for sp, others in (("all", ["REF_start_day_cells", "REF_mixture_flanking", "OT-CFM"]), ("scnode2000", ["scNODE"]), ("sq500", ["Squidiff", "scGen"])):
    w = m[(m.resolution == 0.5) & (m.space == sp)].pivot_table(index=["ds", "hold", "subpop"], columns="method", values="ratio")
    for o in others:
        if o in w: 
            for ds in ("vasc", "ie"):
                x = w.loc[ds] if ds in w.index.get_level_values(0) else None
                if x is not None: print(f"{sp:10s} {ds:5s} StackOT closer to 1x than {o:22s}: {int((np.abs(np.log2(x['StackOT'] + 1e-3)) < np.abs(np.log2(x[o] + 1e-3))).sum())} of {len(x)} targets; present: StackOT {int((x['StackOT'] >= 0.25).sum())}, {o} {int((x[o] >= 0.25).sum())}")
