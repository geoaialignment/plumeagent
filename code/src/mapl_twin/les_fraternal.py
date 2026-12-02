"""Fraternal MicroHH nature runs for the OSSE truth (validation_route v2.1 §3.1; Halliwell et al. 2014 'fraternal twin').

They differ from the tool model (40 m / 16 m, smag2, z0 = 0.1 m, 8 K inversion, steady forcing and emission) in named ways:
- grid 20 m / 8 m (the protocol's fine candidate grid, PF row 2);
- SGS scheme tke2 (MicroHH Deardorff-type TKE closure) instead of smag2;
- perturbed surface roughness and inversion strength (values passed per run; labelled C in the run manifest);
- optional unsteady point-source strength (MicroHH [source] swtimedep_strength) and time-varying geostrophic wind
  ([force] swtimedep_geo), which the tool model cannot represent.
The base case comes from mapl_twin.les_case.write_case; this module edits its ini and input NetCDF.
"""
from __future__ import annotations

import os

import netCDF4 as nc
import numpy as np

from mapl_twin.les_case import Cell, write_case


def _set(ini: str, section: str, key: str, value: str) -> str:
    head = f'[{section}]\n'
    i = ini.index(head) + len(head)
    j = ini.find('\n[', i)
    body = ini[i:j if j >= 0 else len(ini)]
    lines = [l for l in body.split('\n') if not l.startswith(f'{key}=')]
    lines.insert(0, f'{key}={value}')
    return ini[:i] + '\n'.join(l for l in lines if l != '' or False) + '\n' + (ini[j:] if j >= 0 else '')


def write_fraternal(cell: Cell, outdir: str, z0: float, inv_dtheta: float, strength_t=None, strength_f=None,
                    geo_t=None, geo_factor=None) -> dict:
    """Write a fraternal nature-run case. strength_t/strength_f: times (s) and multipliers of the point-source strength;
    geo_t/geo_factor: times (s) and multipliers of the geostrophic wind profile."""
    info = write_case(cell, outdir)
    p = os.path.join(outdir, 'twin.ini')
    ini = open(p).read()
    ini = _set(ini, 'time', 'savetime', f'{2 * cell.endtime:g}')  # no restart files (a 20 m set is 1.4-2.8 GB; runs are never continued)
    ini = _set(ini, 'diff', 'swdiff', 'tke2')
    ini = _set(ini, 'advec', 'fluxlimit_list', 'pt,ar,sgstke')
    ini = _set(ini, 'boundary', 'sbot[sgstke]', '0')
    ini = _set(ini, 'boundary', 'stop[sgstke]', '0')
    ini = _set(ini, 'boundary', 'z0m', f'{z0:g}')
    ini = _set(ini, 'boundary', 'z0h', f'{z0:g}')
    if strength_t is not None:
        ini = _set(ini, 'source', 'swtimedep_strength', '1')
    if geo_t is not None:
        ini = _set(ini, 'force', 'swtimedep_geo', '1')
    open(p, 'w').write(ini)

    with nc.Dataset(os.path.join(outdir, 'twin_input.nc'), 'a') as f:
        z = f['z'][:]
        g = f.groups['init']
        # inversion strength: rescale the 100 m inversion jump (base 8 K) to inv_dtheta
        th = g['th'][:]
        zi = cell.zi
        inv = (z > zi - 50) & (z <= zi + 50)
        above = z > zi + 50
        th_new = th.copy()
        th_new[inv] = 300.0 + (z[inv] - (zi - 50)) * (inv_dtheta / 100.0)
        th_new[above] = 300.0 + inv_dtheta + (z[above] - (zi + 50)) * 0.003
        g['th'][:] = th_new
        g.createVariable('sgstke', 'f8', ('z',))[:] = np.full_like(z, 1e-4)
        if strength_t is not None or geo_t is not None:
            td = f.createGroup('timedep')
            if strength_t is not None:
                td.createDimension('time_source', len(strength_t))
                td.createVariable('time_source', 'f8', ('time_source',))[:] = strength_t
                n_src = open(p).read().split('\nsourcelist=')[1].split('\n')[0].count(',') + 1
                strengths = [float(x) for x in open(p).read().split('\nstrength=')[1].split('\n')[0].split(',')]
                for i in range(n_src):
                    fac = np.asarray(strength_f) if i == 0 else np.ones(len(strength_t))  # point source only
                    td.createVariable(f'source_strength_{i}', 'f8', ('time_source',))[:] = strengths[i] * fac
            if geo_t is not None:
                td.createDimension('time_ls', len(geo_t))
                td.createVariable('time_ls', 'f8', ('time_ls',))[:] = geo_t
                ug = g['u_geo'][:]
                td.createVariable('u_geo', 'f8', ('time_ls', 'z'))[:] = np.outer(geo_factor, ug)
                td.createVariable('v_geo', 'f8', ('time_ls', 'z'))[:] = np.zeros((len(geo_t), z.size))
    info.update({'fraternal': {'grid_m': cell.dx, 'sgs': 'tke2', 'z0': z0, 'inv_dtheta': inv_dtheta,
                               'unsteady_emission': strength_t is not None, 'time_varying_forcing': geo_t is not None}})
    return info
