#!/usr/bin/env python
"""Check an .h5ad against what stack_pipeline.py needs, before you spend GPU hours on it.

    python check_my_data.py mydata.h5ad
    python check_my_data.py mydata.h5ad --stack_genes ./Stack-Large/basecount_1000per_15000max.pkl
    python check_my_data.py mydata.h5ad --time_column day --write_config my_config.yaml

Reads the file with h5py and touches at most a few thousand values, so it is fast on a
large object and does not need the file to fit in memory. It reports three levels:

    BLOCK  the pipeline will fail, or silently produce wrong numbers
    WARN   it will run, but the result is likely to be poor
    OK     nothing to do

One BLOCK case is silent if you skip this check, so it is worth stating up front. The
frozen Stack-Large encoder matches genes by UPPERCASED symbol, so mouse symbols (Sox2)
match human ones (SOX2) and the run completes with meaningless embeddings.

The pipeline needs ONE matrix: raw integer counts. It feeds them to the encoder (which
applies log1p itself) and to the count decoder, as in the paper. It builds the encoder's
input object itself, so a .raw slot or an obs['organism'] column in your file is ignored.

Standard library plus h5py and numpy. It does not import anndata, scanpy or torch.
"""

import argparse, io, os, pickle, sys

import h5py
import numpy as np

BLOCK, WARN, OK = "BLOCK", "WARN", "OK"
findings = []


def say(level, what, fix=None):
    findings.append((level, what, fix))
    tag = {BLOCK: "BLOCK", WARN: "WARN ", OK: "OK   "}[level]
    print(f"  [{tag}] {what}")
    if fix:
        for line in fix.splitlines():
            print(f"          {line}")


# ----------------------------------------------------------------- h5ad reading
def decode(arr):
    """bytes -> str for an h5py string array."""
    arr = np.asarray(arr)
    if arr.dtype.kind == "S":
        return np.char.decode(arr, "utf-8")
    if arr.dtype.kind == "O":
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
    return arr.astype(str)


def read_column(grp, name):
    """One obs/var column as a string array, categorical or not. None if absent."""
    if name not in grp:
        return None
    node = grp[name]
    if isinstance(node, h5py.Group):
        if "categories" in node and "codes" in node:
            cats = decode(node["categories"][:])
            codes = np.asarray(node["codes"][:])
            out = np.where(codes >= 0, cats[np.clip(codes, 0, len(cats) - 1)], "nan")
            return out
        return None
    return decode(node[:])


def index_names(grp):
    """The row/column names of an obs or var group."""
    for key in ("_index", "index"):
        if key in grp.attrs:
            key = grp.attrs[key]
            key = key.decode() if isinstance(key, bytes) else str(key)
            if key in grp:
                return decode(grp[key][:])
    for key in ("_index", "index"):
        if key in grp:
            return decode(grp[key][:])
    return None


def matrix_probe(node, n=200000):
    """(fraction non-integer, max, min, n_values_seen) from the first values of a matrix."""
    if isinstance(node, h5py.Group):          # sparse
        if "data" not in node:
            return None
        v = np.asarray(node["data"][:n], dtype=np.float64)
    else:                                     # dense
        rows = min(200, node.shape[0])
        v = np.asarray(node[:rows], dtype=np.float64).ravel()
    if v.size == 0:
        return (0.0, 0.0, 0.0, 0)
    nonint = float(np.mean(np.abs(v - np.round(v)) > 1e-6))
    return (nonint, float(v.max()), float(v.min()), int(v.size))


def matrix_shape(node, n_obs, n_var):
    if isinstance(node, h5py.Group):
        sh = node.attrs.get("shape")
        return tuple(int(x) for x in sh) if sh is not None else (n_obs, n_var)
    return tuple(int(x) for x in node.shape)


# ----------------------------------------------------------------- gene list
# The published gene list is a numpy-backed object, so a few numpy constructors have to
# be allowed. They only rebuild arrays and scalars; anything else -- an import of os,
# subprocess, or any other callable -- is refused, so a tampered file cannot run code.
_ALLOWED = {
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("collections", "OrderedDict"),
}


class _NoClasses(pickle.Unpickler):
    """Rebuilds plain data and refuses every other import."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"the gene list tried to import {module}.{name}, which a list of gene names "
            f"has no reason to need. Refusing to load it.")


def load_gene_list(path):
    with open(path, "rb") as f:
        obj = _NoClasses(io.BytesIO(f.read())).load()
    if isinstance(obj, dict):
        obj = list(obj.keys())
    return [str(g).upper() for g in obj]


# ----------------------------------------------------------------- the checks
def looks_like_ensembl(names):
    return float(np.mean([n.upper().startswith("ENS") for n in names[:500]]))


def looks_like_mouse(names):
    """Mouse symbols are Title case (Sox2); human are upper (SOX2)."""
    sample = [n for n in names[:2000] if n[:1].isalpha()]
    if not sample:
        return 0.0
    title = sum(1 for n in sample if n[0].isupper() and any(c.islower() for c in n[1:]))
    return title / len(sample)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("h5ad")
    ap.add_argument("--stack_genes", default="./Stack-Large/basecount_1000per_15000max.pkl",
                    help="the model's gene list; the gene-overlap check is skipped if absent")
    ap.add_argument("--time_column", default=None,
                    help="obs column holding the time point; guessed if not given")
    ap.add_argument("--write_config", default=None,
                    help="write a filled-in config to this path")
    a = ap.parse_args()

    if not os.path.exists(a.h5ad):
        sys.exit(f"ERROR: no such file: {a.h5ad}")

    print(f"\nFile: {a.h5ad}  ({os.path.getsize(a.h5ad)/1e9:.2f} GB)")
    f = h5py.File(a.h5ad, "r")

    var_names = index_names(f["var"])
    obs_names = index_names(f["obs"])
    n_var = len(var_names) if var_names is not None else 0
    n_obs = len(obs_names) if obs_names is not None else 0
    print(f"Cells: {n_obs:,}   Genes: {n_var:,}")

    # ---------------------------------------------------------------- 1. .raw
    print("\n1. .raw")
    if "raw" in f and "var" in f["raw"]:
        raw_names = index_names(f["raw"]["var"])
        n_raw = 0 if raw_names is None else len(raw_names)
        say(OK, f"the object carries .raw ({n_raw:,} genes); the pipeline ignores it and reads "
                f"the counts_layer the config names")
    else:
        say(OK, "no .raw")

    # ---------------------------------------------------------------- 2. organism
    print("\n2. obs['organism']")
    org = read_column(f["obs"], "organism")
    if org is None:
        say(OK, "no organism column, so every cell is kept")
    else:
        vals, cnt = np.unique(org, return_counts=True)
        human = int(cnt[vals == "Homo sapiens"].sum())
        shown = ", ".join(f"{v} ({c:,})" for v, c in zip(vals[:5], cnt[:5]))
        if human == 0:
            say(WARN,
                f"organism holds {shown} and no cell says 'Homo sapiens'. The encoder was "
                f"trained on human cells; the pipeline will encode every cell regardless of "
                f"this column, so make sure the cells are human.")
        elif human < n_obs:
            say(WARN, f"only {human:,} of {n_obs:,} cells say 'Homo sapiens'; the rest "
                      f"are encoded all the same ({shown})")
        else:
            say(OK, "every cell says 'Homo sapiens'")

    # ---------------------------------------------------------------- 3. genes
    print("\n3. Gene names")
    print(f"   first five: {', '.join(var_names[:5])}")
    ens = looks_like_ensembl(var_names)
    mouse = looks_like_mouse(var_names)
    alt = []
    for key in f["var"]:
        if key.startswith("_"):
            continue
        col = read_column(f["var"], key)
        if col is not None and col.dtype.kind in "US" and looks_like_ensembl(col) < 0.1:
            alt.append(key)
    if ens > 0.5:
        say(BLOCK,
            f"{100*ens:.0f}% of var_names are Ensembl IDs. The encoder matches by gene "
            f"SYMBOL and would find none.",
            (f"A var column may hold the symbols: {', '.join(alt[:4])}\n"
             "a.var_names = a.var['<that column>'].astype(str); a.var_names_make_unique()"
             if alt else
             "Map the IDs to HGNC symbols and set a.var_names to them."))
    elif mouse > 0.6:
        say(BLOCK,
            f"{100*mouse:.0f}% of symbols are Title case, which is how mouse genes are "
            f"written. The encoder uppercases before matching, so Sox2 matches SOX2 and "
            f"the run finishes with meaningless embeddings instead of failing.",
            "Stack-Large is trained on human cells. Map to human orthologues first,\n"
            "or do not use this pipeline on mouse data.")
    else:
        say(OK, "var_names look like human gene symbols")

    if os.path.exists(a.stack_genes):
        try:
            target = set(load_gene_list(a.stack_genes))
            mine = set(n.upper() for n in var_names)
            hit = len(target & mine)
            pct = 100 * hit / max(1, len(target))
            if hit == 0:
                say(BLOCK, f"none of the model's {len(target):,} genes appear in this "
                           f"object; the encoder stops with \"No target genes found\"")
            elif pct < 30:
                say(WARN, f"only {hit:,} of the model's {len(target):,} genes are present "
                          f"({pct:.0f}%); the embedding is built from a thin slice")
            else:
                say(OK, f"{hit:,} of the model's {len(target):,} genes are present ({pct:.0f}%)")
        except Exception as e:
            say(WARN, f"could not read the gene list ({e.__class__.__name__}: {e})")
    else:
        say(WARN, f"gene list not found at {a.stack_genes}; the overlap check was skipped",
            "python fetch_base.py")

    # ---------------------------------------------------------------- 4. matrices
    print("\n4. Matrices")
    cands = {}
    if "X" in f:
        cands["X"] = f["X"]
    if "layers" in f:
        for key in f["layers"]:
            cands[key] = f["layers"][key]
    counts_pick = None
    for name, node in cands.items():
        p = matrix_probe(node)
        if p is None:
            continue
        nonint, mx, mn, seen = p
        sh = matrix_shape(node, n_obs, n_var)
        kind = []
        if nonint == 0 and mn >= 0 and mx >= 1:
            kind.append("integer counts")
            counts_pick = counts_pick or name
        if nonint > 0.01 and 0 <= mx <= 25:
            kind.append("log-normalised (not used by the pipeline)")
        if mn < -1e-6:
            kind.append("has negatives -- scaled/z-scored, not usable")
        label = ", ".join(kind) if kind else "unclear"
        print(f"   {name:<16} shape {sh}  max {mx:>9.2f}  min {mn:>7.2f}  "
              f"non-integer {100*nonint:5.1f}%   -> {label}")

    if counts_pick is None:
        say(BLOCK, "no raw integer count matrix found. The encoder and the count decoder both "
                   "take raw counts; normalised or scaled values will not do.",
            "Keep the raw counts in a layer: a.layers['counts'] = raw_counts_matrix")
    else:
        say(OK, f"counts_layer: {counts_pick}")
    # ---------------------------------------------------------------- 5. time
    print("\n5. Time column")
    obs_keys = [k for k in f["obs"] if not k.startswith("_")]
    guesses = []
    for key in obs_keys:
        col = read_column(f["obs"], key)
        if col is None:
            continue
        u = np.unique(col)
        if not (2 <= len(u) <= 40):
            continue
        score = 0
        low = key.lower()
        if any(w in low for w in ("day", "time", "stage", "week", "hour", "age", "tp")):
            score += 10
        if np.mean([any(c.isdigit() for c in str(x)) for x in u]) > 0.8:
            score += 5
        if score:
            guesses.append((score, len(u), key, u))
    guesses.sort(reverse=True)
    col_name = a.time_column
    if col_name is None and guesses:
        col_name = guesses[0][2]
    if guesses:
        print("   candidates: " + ", ".join(f"{k} ({n} values)" for _, n, k, _ in guesses[:5]))
    if col_name is None:
        say(BLOCK, f"no obs column looks like a time point. Columns: "
                   f"{', '.join(obs_keys[:12])}")
        levels = []
    else:
        col = read_column(f["obs"], col_name)
        if col is None:
            say(BLOCK, f"obs['{col_name}'] could not be read as labels")
            levels = []
        else:
            vals, cnt = np.unique(col, return_counts=True)
            levels = list(vals)
            print(f"   using '{col_name}': " +
                  ", ".join(f"{v} ({c:,})" for v, c in zip(vals, cnt)))
            if len(vals) < 2:
                say(BLOCK, f"'{col_name}' has {len(vals)} time point. The model needs at least two.")
            elif len(vals) == 2:
                say(WARN, f"'{col_name}' has 2 time points. The model can be trained and will "
                          f"generate the times in between, but with no third sequenced time "
                          f"point nothing can be held out to check it.")
            else:
                say(OK, f"{len(vals)} time points in '{col_name}'")
            thin = [(v, c) for v, c in zip(vals, cnt) if c < 500]
            if thin:
                say(WARN, "fewer than 500 cells at " +
                          ", ".join(f"{v} ({c:,})" for v, c in thin[:6]) +
                          ". The time points of the paper hold thousands of cells; expect a "
                          "noisier result")
    f.close()

    # ---------------------------------------------------------------- verdict
    nb = sum(1 for lv, _, _ in findings if lv == BLOCK)
    nw = sum(1 for lv, _, _ in findings if lv == WARN)
    print("\n" + "-" * 70)
    if nb:
        print(f"{nb} blocking problem(s), {nw} warning(s). Fix the BLOCK lines first.")
    else:
        print(f"Ready to run. {nw} warning(s) above are worth reading.")

    # ---------------------------------------------------------------- config
    if levels and counts_pick:
        import re as _re

        def num(s):
            # exactly one plain non-negative number in the label: D7 -> 7, week_12.5 -> 12.5
            hits = _re.findall(r"\d+(?:\.\d+)?", str(s))
            if len(hits) != 1 or _re.search(r"\d[eE][-+]?\d", str(s)):
                return None
            return float(hits[0])

        order = sorted(levels, key=lambda s: (num(s) if num(s) is not None else 1e9, str(s)))
        if all(num(v) is not None for v in order) and len(set(num(v) for v in order)) == len(order):
            times = {v: num(v) for v in order}
            note = "time_points were read out of the labels -- check them"
        else:
            times = {v: float(i) for i, v in enumerate(order)}
            note = "the labels carry no single number, so time_points are placeholders -- REPLACE THEM"
        # Labels are quoted because the pipeline matches them against
        # obs[time_column].astype(str); an unquoted 3 is read by YAML as the
        # integer 3 and never matches the string '3'.
        def q(v):
            return "'" + str(v).replace("'", "''") + "'"
        sg = os.path.abspath(a.stack_genes)
        ck = os.path.join(os.path.dirname(sg), "bc_large.ckpt")
        tp = "\n".join(f"  {q(v)}: {times[v]:g}" for v in order)
        # Hold out ONE interior time point, the one nearest the middle of the course, and train
        # on every other one. The first and last time point are always trained on.
        held = []
        if len(order) >= 3:
            mid = (times[order[0]] + times[order[-1]]) / 2
            held = [min(order[1:-1], key=lambda v: (abs(times[v] - mid), times[v]))]
        anchors = [v for v in order if v not in held]
        here = os.path.dirname(os.path.abspath(__file__))
        cfg = f"""# written by check_my_data.py -- {note}
input_h5ad: {q(os.path.abspath(a.h5ad))}
counts_layer: {q(counts_pick)}
time_column: {q(col_name)}
time_points:
{tp}
anchor_days: [{', '.join(q(x) for x in anchors)}]
validate_on: [{', '.join(q(x) for x in held)}]
predict_days: [{', '.join(q(x) for x in held)}]
predict_times: []        # real times to generate, in the unit of time_points, e.g. [4, 5, 6]
output_dir: ./run_mydata
stack_ckpt: {q(ck)}
stack_genes: {q(sg)}
# the lines below are the settings of the paper
cells_per_timepoint: 0
min_frac_cells_expressed: 0.01
adapter_steps: 40000
sde_steps: 40000
sde_save_every: 2000
n_cells_predict: 6000
seed: 42
# This config holds out one time point so the run ends with a check (docs/own_data.md, step 6).
# After reading it, set  validate_on: []  and add that time point to anchor_days, then rerun, so the final model
# is trained on every sequenced time point. The paper reports three seeds: 42, 43, 44.
"""
        print(f"\nConfig ({note}):\n")
        print(cfg)
        if a.write_config:
            open(a.write_config, "w").write(cfg)
            print(f"written to {a.write_config}")

    sys.exit(1 if nb else 0)


if __name__ == "__main__":
    main()
