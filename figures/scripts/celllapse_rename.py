# celllapse_rename.py -- 2026-12-04 the model is renamed StackOT -> CellLapse (PI decision). Display-only: every matplotlib text and every source-data csv
# written while this module is imported has the old name replaced. No data, file key or computation changes (internal keys stay "StackOT").
import matplotlib.text as _mt, pandas as _pd
_OLD = (("StackOT", "CellLapse"), ("stackot", "celllapse"), ("STACKOT", "CELLLAPSE"))
def _r(s):
    for a, b in _OLD: s = s.replace(a, b)
    return s
_st = _mt.Text.set_text
def _set_text(self, s):
    return _st(self, _r(s) if isinstance(s, str) else s)
_mt.Text.set_text = _set_text
_csv = _pd.DataFrame.to_csv
def _to_csv(self, *a, **k):
    d = self.rename(columns=lambda c: _r(c) if isinstance(c, str) else c)
    if isinstance(d.index, _pd.Index) and d.index.dtype == object: d.index = [_r(i) if isinstance(i, str) else i for i in d.index]
    for c in d.columns:
        if d[c].dtype == object: d[c] = d[c].map(lambda v: _r(v) if isinstance(v, str) else v)
    return _csv(d, *a, **k)
_pd.DataFrame.to_csv = _to_csv
