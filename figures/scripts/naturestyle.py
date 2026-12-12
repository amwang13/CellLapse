# naturestyle.py -- second pass of the figure style (2026-11-27 22:00) after the user's note that the userstyle figures "look AI-made":
# every bar carries its points; light bar fill with dark points; published comparators in muted hues, simple baselines in greys; legends use point markers
# or direct labels instead of rows of colour patches; every embedding gets the L-shaped arrows with both axis names. Font sizes stay at the user's request (10 pt body).
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from userstyle import user_style, panel, check_text
NS = dict(model="#1F5FA8", cpa="#C4675C", stack="#5FA3B8", otcfm="#D9A441", scnode="#5BA37A", squidiff="#8E7BB5", lookup="#8C9198", ridge="#B9BEC4", const="#D5D8DC",
          ink="#1A1A1A", dgrey="#555555", grey="#B9BEC4")
def tint(c, f=0.62): r = np.array(to_rgb(c)); return tuple(r + (1 - r) * f)
def dotbar(ax, x, values, color, width=0.62, jitter=0.16, seed=0, ms=4.2, err=True, alpha=1.0, raster=False):
    """Light bar at the mean, s.d. whisker, and every value as a filled point with a white rim."""
    v = np.asarray(values, float); v = v[~np.isnan(v)]; m = float(v.mean()); ax.bar(x, m, width=width, color=tint(color), edgecolor=color, linewidth=1.0, zorder=1)
    if err and len(v) > 2: ax.plot([x, x], [m - v.std(ddof=1), m + v.std(ddof=1)], color=NS["ink"], lw=1.1, zorder=4)
    xs = x + (np.random.RandomState(seed).rand(len(v)) - 0.5) * 2 * jitter if len(v) > 1 else np.array([x])
    ax.scatter(xs, v, s=ms ** 2, color=color, edgecolor="white", linewidth=0.5 if ms > 3 else 0.0, zorder=3, alpha=alpha, rasterized=raster); return m
def umap_axes(ax, labels=True, frac=0.2, fs=9, ox=0.0, oy=0.0, fy=None):
    """L-shaped arrows at the lower left with both axis names; the names start at the corner and run along the arrows, so they never meet."""
    fy = frac if fy is None else fy; ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    kw = dict(xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color=NS["dgrey"], lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=8))
    ax.annotate("", xy=(ox + frac, oy), xytext=(ox, oy), **kw); ax.annotate("", xy=(ox, oy + fy), xytext=(ox, oy), **kw)
    if labels:
        ax.annotate("UMAP1", xy=(ox, oy), xytext=(1, -3), textcoords="offset points", xycoords="axes fraction", ha="left", va="top", fontsize=fs, color=NS["dgrey"])
        ax.annotate("UMAP2", xy=(ox, oy), xytext=(-3, 1), textcoords="offset points", xycoords="axes fraction", ha="right", va="bottom", rotation=90, fontsize=fs, color=NS["dgrey"])
def dot_handle(color, label, marker="o"): return mpl.lines.Line2D([], [], marker=marker, ls="", color=color, mec="white", mew=0.5, ms=7, label=label)
