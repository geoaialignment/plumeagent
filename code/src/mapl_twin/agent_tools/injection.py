"""T5 injection operator: LES column field -> EMIT 60 m enhancement -> radiance (agent-study tool version AS-1).

Steps (protocol rows 10-12; validation_route §1):
1. Q scaling: passive tracer, linear in Q (PF row 10). LES columns are kg m-2 for a 1 kg s-1 source (G-mass check, SMOKE_LOG 10-09).
2. Placement: the LES x axis (mean wind) is rotated to the downwind direction; the source sits at the window pixel given by the caller.
3. 60 m sampling: area average of the LES column over each 60 m EMIT pixel (EMIT 60 m GSD, Thompson et al. 2024 RSE). The instrument
   point-spread beyond the pixel footprint is not modelled (C, stated in the tool card).
4. Units: kg m-2 CH4 -> ppm m with the molar air density at 273.15 K and 101325 Pa (C: standard-condition convention, stated).
5. Radiance: Beer-Lambert per band with the transmittance tables shipped with the released MAPL code (PF row 12), the band ratio
   R_b(c) = sum(SRF * T_std^a * (T_gas/T_std)^(a c / c0)) / sum(SRF * T_std^a), a = 1/cos(SZA) + 1/cos(VZA) (geometric AMF; the same
   form as mapl.spectral_matching._calculate_ref_transmittance_ratios), c0 = the table's added column (ppm m).
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from scipy import ndimage

from mapl import wavelengths as _wl

_NPZ = os.path.join(os.path.dirname(_wl.__file__), 'satellite_gas_statistics_v14_emit.npz')
M_CH4 = 16.04e-3          # kg mol-1
N_AIR_STP = 101325.0 / (8.314462618 * 273.15)   # mol m-3 at 273.15 K, 1 atm
PIX = 60.0                # EMIT GSD (m)
SUB = 6                   # sub-samples per pixel side (10 m sampling of a 20/40 m LES grid)


def kg_m2_to_ppm_m(col_kg_m2: np.ndarray) -> np.ndarray:
    """Column mass enhancement (kg m-2) -> ppm m (1 ppm m = 1e-6 m x n_air mol m-3)."""
    return col_kg_m2 / M_CH4 / N_AIR_STP * 1e6


@lru_cache(maxsize=1)
def _tables():
    d = np.load(_NPZ, allow_pickle=True)
    srf, tstd, ratio, c0 = [], [], [], []
    for i in range(285):
        pre = f'emit_l1b_radiance_{i}'
        s = d[f'{pre}_none_spectral_responses']
        t0 = d[f'{pre}_none_transmittances']
        t1 = d[f'{pre}_methane_transmittances']
        added = d[f'{pre}_methane_spectral_data_added_ppm-m']
        srf.append(s); tstd.append(t0); ratio.append(t1 / (t0 + 1e-12))
        c0.append(float(added[0]) if added.size else 0.0)
    return srf, tstd, ratio, np.array(c0)


def band_ratio_lut(amf: float, c_grid: np.ndarray) -> np.ndarray:
    """R[b, j] = band transmittance ratio for enhancement c_grid[j] (ppm m) at path factor amf. Shape (285, len(c_grid))."""
    srf, tstd, ratio, c0 = _tables()
    out = np.ones((285, c_grid.size))
    for b in range(285):
        if c0[b] <= 0:
            continue
        base = srf[b] * np.power(tstd[b], amf)
        den = base.sum() + 1e-20
        e = amf * c_grid / c0[b]
        out[b] = (base[None, :] * np.power(ratio[b][None, :], e[:, None])).sum(1) / den
    return out


FETCH_M = 1900.0   # v2.3: every LES column (library, case cell, nature) is cropped 1.9 km downwind (Gorroño fetch 96 x 20 m; C)


def place_column(col: np.ndarray, les_dx: float, src_ij_les: tuple[float, float], window_n: int,
                 src_pix: tuple[float, float], downwind_deg: float, max_along_m: float | None = FETCH_M) -> np.ndarray:
    """Resample an LES column field (ny, nx; x = mean-wind axis) onto the EMIT window grid (window_n x window_n, 60 m).

    src_ij_les: source position in LES grid indices (row, col). src_pix: source position in window pixels (row, col), sub-pixel allowed.
    downwind_deg: direction the plume travels, degrees clockwise from window 'up' (north-up windows: meteorological wind-to direction).
    Returns the 60 m pixel-mean column (same units as col).
    """
    th = np.radians(downwind_deg)
    # sub-pixel sample centres in window metres relative to the source (east = +x, north = +y)
    off = (np.arange(window_n * SUB) + 0.5) / SUB * PIX
    gx = off[None, :] - (src_pix[1] + 0.5) * PIX            # east
    gy = (src_pix[0] + 0.5) * PIX - off[:, None]            # north (row 0 at top)
    # rotate into plume coordinates: along = projection on the downwind unit vector (sin th, cos th), cross = perpendicular
    along = gx * np.sin(th) + gy * np.cos(th)
    cross = gx * np.cos(th) - gy * np.sin(th)
    r = src_ij_les[0] + cross / les_dx
    c = src_ij_les[1] + along / les_dx
    fine = ndimage.map_coordinates(col, [r.ravel(), c.ravel()], order=1, mode='constant', cval=0.0).reshape(r.shape)
    if max_along_m is not None:
        fine[along > max_along_m] = 0.0
    return fine.reshape(window_n, SUB, window_n, SUB).mean(axis=(1, 3))


def inject(rad: np.ndarray, valid: np.ndarray, enh_ppm_m: np.ndarray, sza: np.ndarray, vza: np.ndarray,
           n_lut: int = 64) -> np.ndarray:
    """Multiply radiance (H, W, 285) by the per-band transmittance ratio for the enhancement field (H, W, ppm m).

    The ratio is evaluated on a log-spaced enhancement grid at the window-mean AMF and interpolated per pixel (the AMF varies by
    < 1 % across a 640-px EMIT window; checked in the tool smoke test).
    """
    amf = float(np.nanmean(1.0 / np.cos(np.radians(sza[valid])) + 1.0 / np.cos(np.radians(vza[valid]))))
    m = enh_ppm_m > 0
    if not m.any():
        return rad.copy()
    cmax = float(enh_ppm_m[m].max())
    grid = np.concatenate([[0.0], np.geomspace(max(cmax * 1e-6, 1e-3), cmax, n_lut - 1)])
    lut = band_ratio_lut(amf, grid)                       # (285, n_lut)
    out = rad.copy()
    rr, cc = np.nonzero(m & valid)
    cv = enh_ppm_m[rr, cc]
    j = np.clip(np.searchsorted(grid, cv) - 1, 0, n_lut - 2)
    w = (cv - grid[j]) / (grid[j + 1] - grid[j])
    fac = lut[:, j] * (1 - w) + lut[:, j + 1] * w        # (285, npx)
    out[rr, cc, :] = rad[rr, cc, :] * fac.T
    return out
