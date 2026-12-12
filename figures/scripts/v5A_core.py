# v5A_core.py -- registry 119 (fork A): gen_user_core data + draw_days (copy of gen_user_core.draw with day-consistency counts instead of
# significance marks). gen_user_core.py itself is unchanged.
from gen_user_core import *
def draw_days(fig, L, key, x0, x1, y0, y1, src, gap=0.025, short=True):
    met, yl, spaces, better, ylim, yt = PANELS[key]; w = (x1 - x0 - gap) / 2; span = ylim[1] - ylim[0]
    for j, (ds, dl) in enumerate(DS):
        ax = fig.add_axes([x0 + j * (w + gap), y0, w, y1 - y0]); x = 0; xt = []; xl = []
        for sp in spaces:
            cm, cl, gl, gl2 = PAIRS[sp]; a = vec(ds, sp, MAIN, met); b = vec(ds, sp, cm, met); days = a.index.intersection(b.index); a, b = a[days], b[days]
            bar_dots(ax, x, a.values, COL[NAME], width=0.8, jitter=0.2, seed=1, dot=3.0); bar_dots(ax, x + 1, b.values, COL[cl], width=0.8, jitter=0.2, seed=2, dot=3.0)
            f = vec(ds, sp, "REF_floor_heldout_other_half", met).reindex(days).mean()
            if np.isfinite(f) and better != "one": ax.plot([x - 0.5, x + 1.5], [f, f], "--", color=US["ink"], lw=1.0, zorder=4)
            g = (np.abs(np.log(b)) - np.abs(np.log(a))) if better == "one" else ((b - a) if better == "lower" else (a - b)); lo, hi = boot(g.values)
            nw = int((g.values > 0).sum()); mark = f"{nw}/{len(g)} days"      # registry 119: day-consistency count (held-out days StackOT better), no significance mark
            top = max(a.max(), b.max(), f if (np.isfinite(f) and better == "higher") else -9, 1.0 if better == "one" else -9); yb = top + 0.06 * span
            ax.plot([x, x, x + 1, x + 1], [yb, yb + 0.02 * span, yb + 0.02 * span, yb], "-", color=US["ink"], lw=0.9, clip_on=False)
            ax.text(x + 0.5, yb + 0.035 * span, mark, ha="center", va="bottom", fontsize=8)
            src.append(dict(panel=L, metric=met, course=ds, gene_space=gl, comparator=cl, n_days=len(days), this_model=a.mean(), comparator_value=b.mean(), measured_other_half=f,
                            gain_this_model=g.mean(), ci_lo=lo, ci_hi=hi, call=f"StackOT better on {nw} of {len(g)} held-out days"))
            xt.append(x + 0.5); xl.append(gl2); x += 2.6
        if better == "one": ax.axhline(1, ls="--", color=US["ink"], lw=1.0, zorder=4)
        ax.set_ylim(*ylim); ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt] if j == 0 else []); ax.set_xlim(-0.8, x - 0.8); ax.set_xticks(xt); ax.set_xticklabels(xl); ax.tick_params(axis="x", length=0, pad=4)
        ax.set_title(dl.replace(' organoid', '') if short else dl, fontsize=10, pad=5)
        if j == 0: ax.set_ylabel(yl)
