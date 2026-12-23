"""An optional reference row for a held-out time point: Waddington-OT.

Waddington-OT (Schiebinger et al., Cell 2019) pairs the measured cells of the two flanking
training time points by optimal transport and moves each pair along a straight line to the
requested time. It is run here exactly as for the paper, with the official `wot` package
(1.0.8.post2) and its library defaults:

* transport map: wot.ot.OTModel(local_pca=30, epsilon=0.05, lambda1=1, lambda2=50,
  growth_iters=1), no growth-rate field (uniform growth), between all cells of the two
  flanking training time points, on 2,000 highly variable genes chosen on the training cells
  only (scanpy.pp.highly_variable_genes(n_top_genes=2000) on log(1 + counts per 10,000));
* interpolation: wot.ot.interpolate_with_ot(P0, P1, map, w, n), the official function, on
  the full matrices of the same cells, w = the fraction of the interval elapsed, n = the
  number of measured cells of the held-out time point.

It needs no training and no cells of the held-out time point.

Memory: the two flanking time points are held as dense float64 matrices (cells x output genes)
and the transport map is cells x cells, as in the paper. With flanking time points of 9,456 and
5,692 cells over 14,160 genes the peak was about 10 GB.

`wot` is an optional dependency (pip install wot==1.0.8.post2 POT==0.9.7.post1). Without it
the reference is reported as not computed and the rest of the check still runs.
"""
import numpy as np

N_HVG = 2000
WOT_CONFIG = dict(local_pca=30, epsilon=0.05, lambda1=1, lambda2=50, growth_iters=1)
INSTALL = "pip install wot==1.0.8.post2 POT==0.9.7.post1"


def available():
    """(True, "") or (False, why the official package cannot be used here)."""
    try:
        import wot  # noqa: F401
        return True, ""
    except ImportError as exc:
        return False, f"the `wot` package is not installed ({exc}). To add it: {INSTALL}"
    except Exception as exc:
        return False, f"the `wot` package is installed but failed to import ({type(exc).__name__}: {exc})"


def training_hvg(S_train):
    """Column indices of the 2,000 highly variable genes of the training cells, or of every
    gene when there are no more than 2,000. S_train: log(1 + counts per 10,000), cells of the
    training time points only, in their original order."""
    import anndata
    import scanpy
    import scipy.sparse as sps
    G = S_train.shape[1]
    if G <= N_HVG:
        return np.arange(G), f"all {G} output genes (no more than {N_HVG})"
    a = anndata.AnnData(sps.csr_matrix(S_train, dtype=np.float32))
    hv = scanpy.pp.highly_variable_genes(a, n_top_genes=N_HVG, inplace=False)
    hvg = np.where(hv["highly_variable"].values)[0]
    note = f"{len(hvg)} highly variable genes of the training cells"
    if len(hvg) != N_HVG:
        note += f" (the paper's protocol selects exactly {N_HVG}; scanpy returned {len(hvg)} here)"
    return hvg, note


def waddington_ot_cells(S0, S1, t0, t1, w, n_out, hvg, seed):
    """Cells interpolated by Waddington-OT at the fraction w of the interval from t0 to t1.

    S0, S1 : log(1 + counts per 10,000) of every cell of the earlier and of the later flanking
             training time point, over the output genes
    Returns (n_out x genes float32 array, information dict)."""
    import anndata
    import pandas as pd
    import scipy.sparse as sps
    import wot
    n0, n1 = S0.shape[0], S1.shape[0]
    cfg = dict(WOT_CONFIG)
    X = sps.vstack([sps.csr_matrix(S0[:, hvg], dtype=np.float64),
                    sps.csr_matrix(S1[:, hvg], dtype=np.float64)]).tocsr()
    names = [f"a{i}" for i in range(n0)] + [f"b{i}" for i in range(n1)]
    ad = anndata.AnnData(X, obs=pd.DataFrame(
        {"day": np.r_[np.full(n0, float(t0)), np.full(n1, float(t1))]}, index=names))
    model = wot.ot.OTModel(ad, day_field="day", **cfg)
    tm = model.compute_transport_map(float(t0), float(t1))
    T = np.asarray(tm.X, dtype=np.float64)
    if list(tm.obs_names) != names[:n0] or list(tm.var_names) != names[n0:]:
        raise RuntimeError("the transport map is not in the order of the cells")
    if T.shape != (n0, n1) or not np.isfinite(T).all() or T.sum() <= 0:
        raise RuntimeError("the transport map is empty or not finite")
    np.random.seed(seed)
    Y = wot.ot.interpolate_with_ot(np.asarray(S0, dtype=np.float64), np.asarray(S1, dtype=np.float64),
                                   T, float(w), int(n_out)).astype(np.float32)
    if Y.shape != (int(n_out), S0.shape[1]) or not np.isfinite(Y).all():
        raise RuntimeError("the interpolated cells are not finite")
    return Y, {"package": "wot " + str(getattr(wot, "__version__", "1.0.8.post2")), "config": cfg,
               "growth": "uniform (no growth-rate field)", "cells_earlier": int(n0),
               "cells_later": int(n1), "fraction_of_interval": float(w), "seed": int(seed)}
