"""Scoring of a held-out time point, as in the paper.

The read-out is the Wasserstein-1 distance between a population of cells and the measured
cells of the held-out time point, in 50 principal components fitted on the training time
points only. Everything here reproduces the scorer that produced the numbers of the paper,
including its random streams, so that the same cells give the same number:

* scoring space: log(1 + counts per 10,000) over the output genes;
* principal components: centred, not scaled, fitted on up to 1,000 cells of every training
  time point (the first 1,000 of that time point's fixed permutation);
* target: the first half of the held-out time point's fixed permutation. The other half is
  scored against it and is the floor: the distance between two samples of the same measured
  population, which no method can be expected to beat;
* 20 draws of 1,000 cells per side (fewer when a population is smaller; the number used is
  recorded), exact Wasserstein-1 by optimal one-to-one assignment under Euclidean distance;
  the mean over draws is reported, with the standard deviation over draws.

No torch is needed here.
"""
import zlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

PERM_SEED = 1234      # the fixed permutation of the cells of each time point
TARGET_SEED = 2024    # the draws from the held-out half
N_FIT = 1000          # cells per training time point in the principal-component fit
N_SIDE = 1000         # cells per side of one distance
N_DRAWS = 20
N_PC = 50
MIN_SIDE = 50         # below this a time point is reported as too small to score

# Names of the random streams of the paper's scorer. They only seed the draws.
TAG_MODEL = "CellLapse_without_composition"
TAG_WOT = "Waddington-OT"
TAG_START = "REF_copy_source_day"
TAG_FLOOR = "REF_floor_heldout_other_half"


def fixed_permutation(tp, order):
    """{time point: permuted row indices}. One RandomState(1234) stream, time points in time
    order. The same stream fixes the start cells of the generator."""
    rs = np.random.RandomState(PERM_SEED)
    return {d: rs.permutation(np.where(tp == d)[0]) for d in order}


def scoring_space(X, dtype=np.float32):
    """Counts (or decoded draws) over the output genes -> log(1 + counts per 10,000).
    Computed in float64; a cell with no counts stays all zero."""
    X = np.asarray(X, dtype=np.float64)
    t = X.sum(1, keepdims=True)
    return np.log1p(X * np.where(t > 0, 1e4 / np.maximum(t, 1e-12), 0.0)).astype(dtype)


class Basis:
    """Principal components of the training cells. Held-out cells never enter the fit."""

    def __init__(self, S_fit, n_pc=N_PC):
        Xf = np.asarray(S_fit, dtype=np.float32)
        k = int(min(n_pc, Xf.shape[0] - 1, Xf.shape[1]))
        if k < 2:
            raise ValueError("too few training cells or genes to fit principal components")
        self.mu = Xf.mean(0)
        Xc = Xf - self.mu
        wv, U = np.linalg.eigh(Xc @ Xc.T)
        ev = wv[::-1][:k]
        # Components whose variance is below 1e-5 of the first are numerically zero and are dropped (constant genes, duplicated
        # cells, small panels). With well-conditioned data all k are kept and nothing changes.
        k = int(np.sum(np.cumprod(ev > max(float(ev[0]), 0.0) * 1e-5)))
        if k < 2:
            raise ValueError("the training cells do not vary enough to fit principal components")
        self.n_pc = k
        self.V = (Xc.T @ U[:, ::-1][:, :k]) / np.sqrt(ev[:k])
        self.muV = self.mu @ self.V

    def project(self, Y):
        Y = np.ascontiguousarray(Y, dtype=np.float32)
        return np.vstack([np.asarray(Y[i:i + 4000], np.float64) @ self.V
                          for i in range(0, len(Y), 4000)]) - self.muV


def project_counts(basis, X, chunk=2000):
    """Counts -> scoring space -> principal components, a block of cells at a time, so that the
    log-normalised matrix of a whole population is never held in memory."""
    return np.vstack([basis.project(scoring_space(X[i:i + chunk])) for i in range(0, len(X), chunk)])


def w1_exact(A, B):
    """Exact Wasserstein-1 between two equally sized clouds."""
    M = cdist(A, B, metric="euclidean")
    r, c = linear_sum_assignment(M)
    return float(M[r, c].mean())


def n_per_side(n_half_a, sizes):
    """Cells per side: 1,000, or the smallest population if that is smaller."""
    return int(min([N_SIDE, n_half_a] + [int(s) for s in sizes]))


def score(P_half_a, clouds, n_side, n_draws=N_DRAWS):
    """Mean and standard deviation over draws of the Wasserstein-1 distance of every cloud to
    the held-out half.

    P_half_a : projected cells of the first half of the held-out permutation, in that order
    clouds   : {name: (projected cells, stream tag)}; tag is "<method>|<seed>", "-1" for none
    """
    rr = np.random.RandomState(TARGET_SEED)
    RA = [rr.choice(len(P_half_a), n_side, replace=False) for _ in range(n_draws)]
    out = {}
    for name, (P, tag) in clouds.items():
        n = len(P)
        if n < n_side:
            out[name] = {"w1": None, "sd": None, "n_cells": int(n), "note": "fewer cells than one side"}
            continue
        rp = np.random.RandomState(zlib.crc32(tag.encode()) % (2 ** 31))
        d = [w1_exact(P[rp.choice(n, n_side, replace=False)], P_half_a[ra]) for ra in RA]
        out[name] = {"w1": float(np.mean(d)), "sd": float(np.std(d)), "n_cells": int(n)}
    return out
