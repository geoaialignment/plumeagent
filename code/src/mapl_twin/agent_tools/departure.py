"""T9 departure tool (AS-1): pre-simulation dissimilarity of a case from the library design (validation_route v2.1 §5).

Axes (the LES inputs, d = 4): U10/w*, z_i, source extent, and the heat-flux-driven convective velocity w* itself enters through the ratio.
- w* = (g / theta_0 * H / (rho c_p) * z_i)^(1/3) (Deardorff convective velocity scale; theta_0 = 300 K as in the LES base state).
- Library design points (v2.3, F4.1): the 5 wind cells (U10, H from step 0, z_i = 1200 m) x extent {0, 275 m} — exactly the response
  NEVER uses (PF rows 5, 9, 59, 64); the BLH pair is a paper-1 sensitivity and is not a library point here.
- Dissimilarity index (Meyer & Pebesma 2021, version of record): distance to the nearest design point in standardized predictor space,
  divided by the mean pairwise distance between design points. Used as a continuous predictor (its threshold rule is not used).
  Standardization uses the admissible ranges (les.RANGE), not design-point spread (C: the design has 2 levels on z_i and extent).
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np

from mapl_twin.agent_tools.les import DESIGN, RANGE

G, TH0, RHO_CP = 9.81, 300.0, 1.2 * 1005.0


def w_star(H: float, zi: float) -> float:
    return float((G / TH0 * H / RHO_CP * zi) ** (1.0 / 3.0))


def _features(u10, H, zi, extent):
    ws = w_star(H, zi)
    lo_r, hi_r = 0.86 / w_star(RANGE['H'][1], RANGE['zi'][1]), 6.96 / w_star(RANGE['H'][0], RANGE['zi'][0])
    return np.array([
        (np.log(u10 / ws) - np.log(lo_r)) / (np.log(hi_r) - np.log(lo_r)),
        (np.log(zi) - np.log(RANGE['zi'][0])) / (np.log(RANGE['zi'][1]) - np.log(RANGE['zi'][0])),
        extent / RANGE['extent'][1],
        (np.log(u10) - np.log(RANGE['u10'][0])) / (np.log(RANGE['u10'][1]) - np.log(RANGE['u10'][0])),
    ])


def design_points():
    """v2.3 (F4.1): the points of the response NEVER actually uses — 5 wind cells x {point, 275 m} at z_i = 1200 m."""
    pts = []
    for c in DESIGN['cells']:
        for ext in (0.0, 275.0):
            pts.append(_features(c['u10_target'], c['heat_flux_wm2'], DESIGN['zi_m'], ext))
    return np.array(pts)


_P = design_points()
_DBAR = float(np.mean([np.linalg.norm(a - b) for a, b in itertools.combinations(_P, 2)]))


def assess(u10: float, H: float, zi: float, extent: float) -> dict:
    f = _features(u10, H, zi, extent)
    dist = np.linalg.norm(_P - f, axis=1)
    k = int(np.argmin(dist))
    names = ['U10/w*', 'z_i', 'extent', 'U10']
    return {'DI': float(dist[k] / _DBAR), 'per_axis_offset': {n: float(abs(f[i] - _P[k][i])) for i, n in enumerate(names)},
            'w_star_m_s': w_star(H, zi), 'u10_over_w_star': float(u10 / w_star(H, zi))}
