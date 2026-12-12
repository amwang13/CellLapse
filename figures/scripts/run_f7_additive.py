# run_f7_additive.py -- 2026-12-05 (registry 128.7 / 129): display name of the Fig. 4 baseline. The archived identifier `TxPert_general_baseline` and every number stay;
# only the drawn text and the source-csv labels change to "Additive baseline" (adapted from Ahlmann-Eltze et al., 2025). Applied to the transfer panel only (tag f7).
import sys, os, runpy
S = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S); import celllapse_rename as c
c._OLD = (("TxPert general baseline", "Additive baseline"), ("TxPert baseline", "Additive baseline"), ("TxPert", "Additive")) + tuple(c._OLD)
sys.argv = ["v4_parts_runner.py", "f7", os.path.join(S, "fig7_transfer_v6.py")]; runpy.run_path(os.path.join(S, "v4_parts_runner.py"), run_name="__main__")
