# userstyle.py -- style measured off the user's own figures (2026-11-27): Arial; large bold capital panel letters; plain (not bold) panel titles;
# black open axes 1 pt; outward ticks; solid bars with open black dots; thick lines; legends without frame in a row above the panel;
# palette recovered from the original PDF (llai/publication_figures/README.md).
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for _f in ["arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"]: fm.fontManager.addfont("/u/home/a/amwang/miniconda3/envs/fonts/fonts/" + _f)
US = dict(model="#1F5FA8", squidiff="#8E7BB5", pca="#B9BEC4", persist="#8C9198", otcfm="#D9A441", scnode="#5BA37A", scgen="#B07AA1", cpa="#C4675C", stack="#5FA3B8", ink="#1A1A1A", grey="#B9BEC4", dgrey="#555555", grid="#E3E5E8")
CT = {"PSC": "#A78BC9", "Mesoderm": "#4C9F63", "Endo": "#1860A8", "Mural": "#E07B28", "NC": "#D48BBE", "Epi-1": "#8E9296", "Epi-2": "#C9CCD0"}
def user_style():
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 10, "axes.labelsize": 10.5, "axes.titlesize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 3.5,
        "ytick.major.size": 3.5, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 4, "axes.labelpad": 3, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 110, "savefig.facecolor": "white", "lines.linewidth": 2.0, "lines.markersize": 5.5, "axes.edgecolor": US["ink"], "text.color": US["ink"],
        "axes.labelcolor": US["ink"], "xtick.color": US["ink"], "ytick.color": US["ink"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular"})
def panel(fig, s, x, y): fig.text(x, y, s, fontsize=16, fontweight="bold", va="top", ha="left", color=US["ink"])        # figure coordinates: letters share exact columns / rows
def tint(c, f=0.62):
    from matplotlib.colors import to_rgb
    r = np.array(to_rgb(c)); return tuple(r + (1 - r) * f)
def bar_dots(ax, x, values, color, width=0.72, jitter=0.17, seed=0, dot=3.6, err=True):
    """Second-pass style (2026-11-27/28): light bar at the mean with a coloured edge, s.d. whisker (n > 2), every value as a filled point with a white rim."""
    v = np.asarray(values, float); v = v[~np.isnan(v)]; h = float(np.mean(v)); ax.bar(x, h, width=width, color=tint(color), edgecolor=color, linewidth=1.0, zorder=1)
    if err and len(v) > 2: ax.plot([x, x], [h - v.std(ddof=1), h + v.std(ddof=1)], color=US["ink"], lw=1.0, zorder=4)
    xs = x + (np.random.RandomState(seed).rand(len(v)) - 0.5) * 2 * jitter if len(v) > 1 else np.array([x])
    ax.scatter(xs, v, s=(dot + 0.6) ** 2, color=color, edgecolor="white", linewidth=0.5, zorder=3); return h
def bar_plain(ax, x, h, color, width=0.72, **kw): return ax.bar(x, h, width=width, color=tint(color), edgecolor=color, linewidth=1.0, zorder=1, **kw)
def dot_handle(color, label, marker="o"): return mpl.lines.Line2D([], [], marker=marker, ls="", color=color, mec="white", mew=0.5, ms=7.5, label=label)
def check_text(fig):
    r = fig.canvas.get_renderer(); ts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
    tick = set(); leg = set()
    for a in fig.axes:
        tick |= set(a.get_xticklabels()) | set(a.get_yticklabels())
        if a.get_legend(): leg |= set(a.get_legend().get_texts())
    ov = [(a.get_text()[:22], b.get_text()[:22]) for i, (a, ba) in enumerate(ts) for b, bb in ts[i + 1:] if ba.overlaps(bb) and not (a in tick and b in tick) and not (a in leg and b in leg)]
    out = [t.get_text()[:28] for t, bb in ts if not (fig.bbox.x0 <= bb.x0 and bb.x1 <= fig.bbox.x1 and fig.bbox.y0 <= bb.y0 and bb.y1 <= fig.bbox.y1)]
    return dict(overlaps=ov[:10], outside=out[:10], fonts=set(t.get_fontname() for t, _ in ts), min_fontsize=min(t.get_fontsize() for t, _ in ts))

# ---- 2026-11-27 22:15 stricter layout audit (user: Arial only; no text may touch titles, panel letters or plotted data) ----
def _data_hits(ax, bb, r):
    """Return a short name of the first plotted element of `ax` that falls inside display bbox `bb` (lines, points, bars, filled areas)."""
    from matplotlib.lines import Line2D
    from matplotlib.collections import PathCollection, PolyCollection, LineCollection
    from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
    ab = ax.get_window_extent(r)
    def inside(P, clip=True):
        P = np.asarray(P, float); P = P[np.isfinite(P).all(1)] if P.ndim == 2 and len(P) else P
        if clip and P.ndim == 2 and len(P): P = P[(P[:, 0] >= ab.x0) & (P[:, 0] <= ab.x1) & (P[:, 1] >= ab.y0) & (P[:, 1] <= ab.y1)]   # clipped marks are not drawn
        return len(P) > 0 and bool(((P[:, 0] > bb.x0) & (P[:, 0] < bb.x1) & (P[:, 1] > bb.y0) & (P[:, 1] < bb.y1)).any())
    for art in ax.get_children():
        if not art.get_visible() or art is ax.patch: continue
        try:
            if isinstance(art, Line2D):
                xy = art.get_transform().transform(np.column_stack(art.get_data()).astype(float))
                if len(xy) > 1:
                    t = np.linspace(0, 1, 12)[:, None, None]; xy = (xy[:-1][None] * (1 - t) + xy[1:][None] * t).reshape(-1, 2)
                if art.get_linestyle() in ("None", "", " ") and art.get_marker() in (None, "None", "", " "): continue
                if inside(xy, art.get_clip_on()): return "line"
            elif isinstance(art, PathCollection):
                off = art.get_offsets()
                if len(off) and inside(art.get_offset_transform().transform(np.asarray(off, float)), art.get_clip_on()): return "points"
            elif isinstance(art, (Rectangle, Polygon, PolyCollection, LineCollection, FancyArrowPatch)):
                e = art.get_window_extent(r)
                if art.get_clip_on():
                    e = mpl.transforms.Bbox.intersection(e, ab)
                    if e is None: continue
                if e.width > 0 and e.height > 0 and e.overlaps(bb):
                    if isinstance(art, (PolyCollection, LineCollection)):
                        segs = [p.vertices for p in art.get_paths()]
                        if segs and inside(art.get_transform().transform(np.vstack(segs))): return type(art).__name__
                    else: return type(art).__name__
        except Exception: pass
    return None
def check_layout(fig, pad=1.0):
    """Strict audit. Every visible text is checked against (1) every other text, (2) the plotting area of every axes it does not belong to,
    (3) the plotted data of every axes whose area it touches. Tick labels of one axis may sit next to each other; legend entries are checked
    against data like any other text. Returns lists of problems plus fonts and minimum font size."""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    tick = {}; leg = {}; offview = set()
    for a in fig.axes:
        ab = a.get_window_extent(r)
        if not a.axison or not a.get_visible():
            offview |= {id(t) for t in list(a.get_xticklabels()) + list(a.get_yticklabels())}
        for t in a.get_xticklabels():
            tick[id(t)] = a; c = t.get_window_extent(r)
            if (c.x0 + c.x1) / 2 < ab.x0 - 2 or (c.x0 + c.x1) / 2 > ab.x1 + 2: offview.add(id(t))     # ticks outside the view are never drawn
        for t in a.get_yticklabels():
            tick[id(t)] = a; c = t.get_window_extent(r)
            if (c.y0 + c.y1) / 2 < ab.y0 - 2 or (c.y0 + c.y1) / 2 > ab.y1 + 2: offview.add(id(t))
        L = a.get_legend()
        if L:
            for t in L.get_texts(): leg[id(t)] = a
    ts = [(t, t.get_window_extent(r).padded(-pad)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible() and t.get_alpha() != 0 and id(t) not in offview]
    tt, ta, td = [], [], []
    for i, (a, ba) in enumerate(ts):
        for b, bb in ts[i + 1:]:
            if ba.overlaps(bb) and not (id(a) in tick and id(b) in tick) and not (id(a) in leg and id(b) in leg):
                ra, rb = a.get_rotation() % 180, b.get_rotation() % 180
                if ra == rb and ra not in (0, 90):                        # two parallel slanted labels: boxes are axis-aligned, so test along the normal instead
                    n = np.array([-np.sin(np.radians(ra)), np.cos(np.radians(ra))]); pa = [n @ p for p in ba.corners()]; pb = [n @ p for p in bb.corners()]
                    ca, cb = np.mean(pa), np.mean(pb); ha_ = a.get_fontsize() * fig.dpi / 72 * 0.5
                    if abs(ca - cb) > 2 * ha_: continue
                tt.append((a.get_text()[:24], b.get_text()[:24]))
    for t, bb in ts:
        own = tick.get(id(t)) or leg.get(id(t)) or t.axes
        for a in fig.axes:
            if not a.get_visible(): continue
            if a is own:
                if id(t) in tick: continue                       # tick labels sit outside their own axes by construction
                h = _data_hits(a, bb, r)
                if h: td.append((t.get_text()[:24], h))
            else:
                ab = a.get_window_extent(r)
                if ab.width < 2 or ab.height < 2: continue
                if bb.overlaps(ab):
                    h = _data_hits(a, bb, r)
                    if h or a.axison: ta.append((t.get_text()[:24], h or "axes area"))
    out = [t.get_text()[:28] for t, bb in ts if not (fig.bbox.x0 <= bb.x0 and bb.x1 <= fig.bbox.x1 and fig.bbox.y0 <= bb.y0 and bb.y1 <= fig.bbox.y1)]
    return dict(text_text=tt[:15], text_on_other_axes=ta[:15], text_on_data=td[:15], outside=out[:10],
                fonts=sorted(set(t.get_fontname() for t, _ in ts)), min_fontsize=min(t.get_fontsize() for t, _ in ts))
_check_text_old = check_text
def check_text(fig):
    res = check_layout(fig); import sys
    bad = sum(len(res[k]) for k in ("text_text", "text_on_other_axes", "text_on_data", "outside")) + (res["fonts"] != ["Arial"]) + (res["min_fontsize"] < 9)
    print("LAYOUT_AUDIT", "PASS" if not bad else "FAIL", res, file=sys.stderr); return res
