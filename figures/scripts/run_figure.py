#!/usr/bin/env python
"""Run a figure script from a checkout of this repository.

The figure scripts name the absolute paths of the machine the paper was produced on,
because they are the record of how each published figure was made. This launcher does
not edit them. It redirects those two path prefixes, for reads and for writes, into the
checkout:

    /u/project/xyang123/amwang/project/BarbaraCell/  ->  <repo>/cluster_mirror/BarbaraCell/
    /u/scratch/a/amwang/                             ->  <repo>/cluster_mirror/scratch_amwang/

The inputs every published figure needs are already under cluster_mirror/. Anything a
script writes is created under the same tree, so a rerun overwrites its own outputs and
leaves the repository's published copies in figures/rendered/ alone.

Usage, from this directory:

    python run_figure.py fig1_overview.py
"""
import builtins
import copy
import dataclasses
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MIRROR = os.path.join(ROOT, "cluster_mirror")
MAP = (
    ("/u/project/xyang123/amwang/project/BarbaraCell/", os.path.join(MIRROR, "BarbaraCell") + os.sep),
    ("/u/scratch/a/amwang/", os.path.join(MIRROR, "scratch_amwang") + os.sep),
)

# One script reaches a data directory by a path relative to its own, which lands outside
# figures/ in the checkout. Send that to the same place its absolute form goes.
LEGACY = os.path.join(ROOT, "OrganoDynaSim_v2")
LEGACY_TO = os.path.join(MIRROR, "BarbaraCell", "OrganoDynaSim_v2")


def remap(p):
    """Return p with a recorded machine prefix replaced by its place in the checkout."""
    try:
        s = os.fspath(p)
    except TypeError:
        return p
    if not isinstance(s, str):
        return p
    full = s if os.path.isabs(s) else os.path.abspath(s)
    if full == LEGACY or full.startswith(LEGACY + os.sep):
        return LEGACY_TO + full[len(LEGACY):]
    if full == ROOT or full.startswith(ROOT + os.sep):
        return s          # already inside the checkout; a second pass must not fire
    for old, new in MAP:
        if s.startswith(old):
            return new + s[len(old):]
    return s


def _parent(p):
    d = os.path.dirname(p)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


_open = builtins.open


def _open_remapped(file, mode="r", *a, **k):
    f = remap(file)
    if isinstance(f, str) and any(c in str(mode) for c in "wxa"):
        _parent(f)
    return _open(f, mode, *a, **k)


builtins.open = _open_remapped

for _mod, _name in (
    (os.path, "exists"), (os.path, "isfile"), (os.path, "isdir"), (os.path, "getsize"),
    (os, "listdir"), (os, "makedirs"), (os, "remove"), (os, "chdir"),
):
    _orig = getattr(_mod, _name)

    def _wrap(orig=_orig):
        def w(p, *a, **k):
            return orig(remap(p), *a, **k)
        return w

    setattr(_mod, _name, _wrap())

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import matplotlib           # noqa: E402
from matplotlib import font_manager as _fm   # noqa: E402

# The style module and the composer load Arial from the directory it sat in on the machine
# the paper was produced on. Arial is not redistributable, so that directory is not in the
# checkout and loading it would raise. Set CELLLAPSE_FONT_DIR to your own copy to match the
# published type; otherwise a stand-in face shipped with matplotlib is used instead.
FONT_DIR = os.environ.get("CELLLAPSE_FONT_DIR")
_TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
_STANDIN = {
    "arial.ttf": "DejaVuSans.ttf", "arialbd.ttf": "DejaVuSans-Bold.ttf",
    "ariali.ttf": "DejaVuSans-Oblique.ttf", "arialbi.ttf": "DejaVuSans-BoldOblique.ttf",
}
_said = set()


def font_file(path):
    """A readable font file for a recorded Arial path."""
    if not isinstance(path, str) or os.path.exists(path):
        return path
    base = os.path.basename(path).lower()
    if FONT_DIR:
        own = os.path.join(FONT_DIR, os.path.basename(path))
        if os.path.exists(own):
            return own
    sub = os.path.join(_TTF, _STANDIN.get(base, ""))
    if _STANDIN.get(base) and os.path.exists(sub):
        if base not in _said:
            _said.add(base)
            print(f"run_figure: {os.path.basename(path)} is not on this machine; using "
                  f"{os.path.basename(sub)}. Set CELLLAPSE_FONT_DIR to your own Arial to "
                  "match the published type.", file=sys.stderr)
        return sub
    return path


_addfont = _fm.FontManager.addfont
_ALIAS = {"arial.ttf": "Arial", "arialbd.ttf": "Arial",
          "ariali.ttf": "Arial", "arialbi.ttf": "Arial"}


def _addfont_substituted(self, path):
    """Register the file, and when it stood in for a missing face, register it under the
    name the scripts ask for as well, so matplotlib resolves that name instead of warning
    once per text element."""
    use = font_file(path)
    out = _addfont(self, use)
    name = _ALIAS.get(os.path.basename(str(path)).lower())
    if name and use != path and self.ttflist:
        entry = self.ttflist[-1]
        try:                                   # FontEntry is a frozen dataclass
            alias = dataclasses.replace(entry, name=name)
        except Exception:
            alias = copy.copy(entry)
            try:
                object.__setattr__(alias, "name", name)
            except Exception:
                alias = None
        if alias is not None:
            self.ttflist.append(alias)
            self._findfont_cached.cache_clear()
    return out


_fm.FontManager.addfont = _addfont_substituted

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.figure    # noqa: E402

for _obj, _name, _write in (
    (np, "load", False), (np, "loadtxt", False), (np, "save", True), (np, "savez", True),
    (np, "savez_compressed", True), (np, "savetxt", True),
    (pd, "read_csv", False), (pd, "read_table", False), (pd, "read_json", False),
    (pd, "read_parquet", False),
):
    _orig = getattr(_obj, _name)

    def _wrap(orig=_orig, write=_write):
        def w(p, *a, **k):
            q = remap(p)
            if write and isinstance(q, str):
                _parent(q)
            return orig(q, *a, **k)
        return w

    setattr(_obj, _name, _wrap())

_savefig = matplotlib.figure.Figure.savefig


def _savefig_remapped(self, fname, *a, **k):
    q = remap(fname)
    if isinstance(q, str):
        _parent(q)
    return _savefig(self, q, *a, **k)


matplotlib.figure.Figure.savefig = _savefig_remapped

_to_csv = pd.DataFrame.to_csv


def _to_csv_remapped(self, path_or_buf=None, *a, **k):
    if isinstance(path_or_buf, (str, bytes, os.PathLike)):
        q = remap(path_or_buf)
        _parent(q)
        return _to_csv(self, q, *a, **k)
    return _to_csv(self, path_or_buf, *a, **k)


pd.DataFrame.to_csv = _to_csv_remapped

# PyMuPDF opens and saves files in C, so those calls do not pass through builtins.open.
try:
    import fitz as _fz
except ImportError:  # pragma: no cover
    try:
        import pymupdf as _fz
    except ImportError:
        _fz = None
if _fz is not None:
    _DOC = _fz.Document
    _fz_open = _fz.open

    def _fz_open_remapped(*a, **k):
        if a and isinstance(a[0], (str, bytes, os.PathLike)):
            a = (remap(a[0]),) + a[1:]
        if "filename" in k and isinstance(k["filename"], (str, bytes, os.PathLike)):
            k["filename"] = remap(k["filename"])
        return _fz_open(*a, **k)

    _fz.open = _fz_open_remapped

    def _patch_save(cls):
        _orig = cls.save

        def w(self, filename, *a, **k):
            q = remap(filename)
            if isinstance(q, str):
                _parent(q)
            return _orig(self, q, *a, **k)

        cls.save = w

    _patch_save(_DOC)
    _patch_save(_fz.Pixmap)

    _insert_font = _fz.Page.insert_font

    def _insert_font_substituted(self, *a, **k):
        if "fontfile" in k:
            k["fontfile"] = font_file(k["fontfile"])
        return _insert_font(self, *a, **k)

    _fz.Page.insert_font = _insert_font_substituted

    _FzFont = _fz.Font

    def _font_substituted(*a, **k):
        if "fontfile" in k:
            k["fontfile"] = font_file(k["fontfile"])
        return _FzFont(*a, **k)

    _fz.Font = _font_substituted


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = sys.argv[1]
    sys.argv = sys.argv[1:]
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    # Two scripts chdir into the scripts directory of the machine the paper was produced on
    # and import from it. The redirect sends them here, so keep this directory importable
    # from wherever they land, and keep the model package importable too.
    sys.path.insert(0, os.path.join(ROOT, "celllapse"))
    runpy.run_path(target, run_name="__main__")
