"""Standard column-wise matched filter and retrieval precision sigma_dXCH4 (protocol row 13).

- Retrieval: alpha = (x - mu)^T S^-1 t / (t^T S^-1 t), with mu and S estimated per detector column (crosstrack id) and the Jacobian
  target t = -mu * k (first-order Beer-Lambert; Thompson et al. 2015 AMT, Eqs. 3-12; column-wise statistics as in Thompson 2015 and the
  EMIT GHG ATBD Sect. 4.2.1; PRISMA/EMIT practice in Guanter et al. 2021 RSE). Units: ppm m.
- Window 2110-2450 nm (Guanter et al. 2021, Sect. 2.1).
- Unit absorption k (per ppm m) per EMIT band from the transmittances shipped with the released MAPL code
  (satellite_gas_statistics_v14_emit.npz: band spectral response x transmittance with 0 and 150 ppm m CH4 added):
  k = -ln(T_ch4 / T_none) / 150.
- Covariance: Ledoit-Wolf shrinkage (Ledoit & Wolf 2004), because a column inside a window has a few hundred pixels for ~46 bands.
- Precision: two passes as in Roger et al. 2025 AMT Sect. 2.1 / Guanter et al. 2021: pixels with alpha > 2 sigma in the first pass are
  excluded from mu and S in the second pass; sigma_dXCH4 = standard deviation of alpha over the non-excluded pixels in the second pass.
"""
from __future__ import annotations

import os
import numpy as np
from sklearn.covariance import LedoitWolf

from mapl import wavelengths as _wl

_NPZ = os.path.join(os.path.dirname(_wl.__file__), 'satellite_gas_statistics_v14_emit.npz')
WINDOW_NM = (2110.0, 2450.0)


def unit_absorption() -> tuple[np.ndarray, np.ndarray]:
    """Returns (band indices in the window, k per ppm m for those bands)."""
    d = np.load(_NPZ, allow_pickle=True)
    idx, ks = [], []
    for i in range(285):
        c = _wl.EMIT_L1B_WAVELENGTHS_BANDWIDTHS.get(f'radiance_{i}')
        if c is None:
            continue
        if not (WINDOW_NM[0] <= c[0] <= WINDOW_NM[1]):
            continue
        pre = f'emit_l1b_radiance_{i}'
        srf = d[f'{pre}_none_spectral_responses']
        t0 = (srf * d[f'{pre}_none_transmittances']).sum() / srf.sum()
        t1 = (srf * d[f'{pre}_methane_transmittances']).sum() / srf.sum()
        added = float(d[f'{pre}_methane_spectral_data_added_ppm-m'][0])
        idx.append(i); ks.append(-np.log(t1 / t0) / added)
    return np.array(idx), np.array(ks)


def _stats(x: np.ndarray):
    mu = x.mean(0)
    S = LedoitWolf().fit(x).covariance_
    return mu, S


def _alpha(x, mu, S, k):
    t = -mu * k
    Si_t = np.linalg.solve(S, t)
    return (x - mu) @ Si_t / (t @ Si_t)


def _pass(x_all, valid, xtrack, k, use):
    """One matched-filter pass. Column-wise mu and S where the column has more distinct pixels than bands (rank condition for a
    full-rank sample covariance); otherwise the window-wide statistics (all used pixels) are applied to that column."""
    p = x_all.shape[-1]
    mu_w, S_w = _stats(x_all[valid & use])
    alpha = np.full(valid.shape, np.nan)
    n_col = 0
    for c in np.unique(xtrack[valid]):
        m = valid & (xtrack == c)
        xu = x_all[m & use]
        if len(np.unique(xu, axis=0)) > p:
            mu, S = _stats(xu); n_col += 1
        else:
            mu, S = mu_w, S_w
        alpha[m] = _alpha(x_all[m], mu, S, k)
    return alpha, n_col


def retrieval_and_sigma(rad: np.ndarray, xtrack: np.ndarray, valid: np.ndarray, idx=None, k=None):
    """rad (H, W, 285), xtrack (H, W) detector column ids, valid (H, W) bool.
    Returns (alpha map in ppm m, sigma_dXCH4, number of pixels in the sigma estimate, number of columns with own statistics)."""
    if idx is None:
        idx, k = unit_absorption()
    x_all = rad[..., idx].astype(np.float64)
    a1, _ = _pass(x_all, valid, xtrack, k, np.ones(valid.shape, bool))
    excl = a1 > 2 * np.nanstd(a1[valid])
    a2, n_col = _pass(x_all, valid, xtrack, k, ~excl)
    keep = valid & ~excl & np.isfinite(a2)
    return a2, float(np.std(a2[keep])), int(keep.sum()), n_col
