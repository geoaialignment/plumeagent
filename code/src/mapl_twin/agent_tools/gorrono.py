"""Nature-run adapter for the Gorroño et al. 2026 WRF-LES plumes prepared by experiments/agent_study/gorrono_prepare.py.

Columns are kg m-2 per 1 kg/s (Q_ref normalisation of the dataset authors). Tool-readiness check (LOG 2026-10-13): domain-integrated
mass per unit emission agrees with the MicroHH library within the same 1.92 km fetch (509 s at U10 2.57 m/s vs 535 s at 2.80 m/s).
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, 'data', 'interim', 'agent_study', 'gorrono')
SIZE_M = {'plume1': 20, 'plume2': 60, 'plume3': 100, 'plume4': 180, 'plume5': 300}
H_WM2, ZI_M = 150.0, 650.0     # dataset forcing (README; input_sounding inversion base)


@lru_cache(maxsize=16)
def _load(run):
    return dict(np.load(os.path.join(D, run + '.npz')))


def runs():
    return sorted(f[:-4] for f in os.listdir(D) if f.endswith('.npz'))


def u10(run, snapshot=None):
    d = _load(run)
    return float(d['u10'].mean() if snapshot is None else d['u10'][snapshot])


def column(nat: dict):
    d = _load(nat['run'])
    src = d['src']
    return d[nat['tracer']][nat['snapshot']].astype(np.float64), (float(src[0]), float(src[1])), float(d['dx'])
