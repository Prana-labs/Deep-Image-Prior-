"""seismic_dip: seismic extension of improved_DIP (Marmousi2).

All training maths, models and metrics come UNCHANGED from ../baseline_code_snapshot/dip
(a byte-identical copy of improved_DIP/dip; hashes in Marmousi2_Research/environment/).
This package only adds: seismic data loading (verified by SHA-256), checkpoint/resume,
spectral-norm and GPU logging, resource guards, and run persistence.
"""
import os
import sys

sys.dont_write_bytecode = True
_SNAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline_code_snapshot")
if _SNAP not in sys.path:
    sys.path.insert(0, os.path.abspath(_SNAP))
