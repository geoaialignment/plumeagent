"""MicroHH case generator for the twin's LES plume library (protocol rows 1-10, 64, 65).

One convective cell = (geostrophic wind Ug, surface sensible heat flux H, inversion height z_i, seed). Each run carries two passive
tracers: `pt` (near-surface point source, sigma = 1 grid box; Razhnjevic 2022) and `ar` (area source of 14 grid-aligned parallel 275 m
`line_x` segments at spacing dx with sigma_y = dx, i.e. a ~280 x 275 m uniform footprint, Zhang 2025 SI S3 geometry, because MicroHH's source.cxx treats line_x / line_y as either/or). Output: column-integrated xy cross-sections
(`pt_path`, `ar_path`) every 120 s (Ouerghi 2025) plus standard statistics; no 3-D snapshots (row 65).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import netCDF4 as nc

RHO_CP = 1.2 * 1005.0  # J m-3 K-1, converts W m-2 to K m s-1


@dataclass
class Cell:
    name: str
    ug: float                 # geostrophic wind along x (m/s)
    heat_flux_wm2: float      # surface sensible heat flux (W m-2), upward positive
    zi: float = 1200.0        # initial inversion height (m)
    seed: int = 1
    dx: float = 20.0
    dz: float = 8.0
    xsize: float = 7680.0   # protocol row 3: source offset 0.64 km + plume_len_max q95 6.54 km
    ysize: float = 6400.0   # protocol row 3: Varon 2018 / Ouerghi 2025 6 km precedent
    z_uniform_top_factor: float = 1.3   # uniform dz up to 1.3 z_i (row 2), stretched above
    ztop: float = 2400.0
    endtime: float = 3 * 3600.0         # 1 h spin-up + 2 h sampled (Varon 2018)
    spinup: float = 3600.0
    cross_dt: float = 120.0
    area_side: float = 275.0            # Zhang 2025 SI S3
    source_x0_frac: float = 640.0 / 7680.0
    fc: float = 1e-4
    extra: dict = field(default_factory=dict)


def vertical_grid(cell: Cell):
    """Half levels: uniform dz to 1.3 z_i, then geometric stretching (5 %) to ztop."""
    zh = [0.0]
    while zh[-1] < cell.z_uniform_top_factor * cell.zi:
        zh.append(zh[-1] + cell.dz)
    d = cell.dz
    while zh[-1] < cell.ztop:
        d *= 1.05
        zh.append(zh[-1] + d)
    zh = np.array(zh)
    z = 0.5 * (zh[1:] + zh[:-1])
    return z, zh


def write_case(cell: Cell, outdir: str) -> dict:
    os.makedirs(outdir, exist_ok=True)
    z, zh = vertical_grid(cell)
    ktot, zsize = len(z), float(zh[-1])
    itot, jtot = int(round(cell.xsize / cell.dx)), int(round(cell.ysize / cell.dx))

    # Initial profiles (Sullivan & Patton 2011 shape: mixed layer, 100 m inversion, 0.003 K/m above), u = u_geo = Ug.
    th = np.where(z <= cell.zi - 50, 300.0,
                  np.where(z <= cell.zi + 50, 300.0 + (z - (cell.zi - 50)) * 0.08, 308.0 + (z - (cell.zi + 50)) * 0.003))
    u = np.full_like(z, cell.ug)
    zero = np.zeros_like(z)

    with nc.Dataset(os.path.join(outdir, 'twin_input.nc'), 'w') as f:
        f.createDimension('z', ktot)
        f.createVariable('z', 'f8', ('z',))[:] = z
        g = f.createGroup('init')
        tracers = ['pt'] + ([f'a{int(e):03d}' for e in cell.extra['extents']] if cell.extra.get('extents') else ['ar'])
        for name, val in [('th', th), ('u', u), ('u_geo', u), ('v', zero), ('v_geo', zero)] + \
                         [(t, zero) for t in tracers] + [(t + '_inflow', zero) for t in tracers]:
            g.createVariable(name, 'f8', ('z',))[:] = val

    x0 = cell.source_x0_frac * cell.xsize
    y0 = 0.5 * cell.ysize
    # area tracers: the library keeps one tracer 'ar' of side cell.area_side; agent-study case cells (v2.3) carry one tracer per
    # extent in cell.extra['extents'] (names a060, a120, ...), so one run serves every footprint
    areas = [(f'a{int(e):03d}', float(e)) for e in cell.extra['extents']] if cell.extra.get('extents') else [('ar', cell.area_side)]
    names = ['pt'] + [a for a, _ in areas]
    nl = ','.join(names)
    # point source + n parallel x-lines per area source (grid-aligned lines at spacing dx; n = round(side / dx))
    jc = int(y0 // cell.dx)  # grid-aligned cell centres, spacing dx
    src = {k: [] for k in ('sourcelist', 'source_x0', 'source_y0', 'source_z0', 'sigma_x', 'sigma_y', 'sigma_z', 'strength', 'swvmr',
                           'line_x', 'line_y', 'line_z')}

    def add(name, x, y, strength, lx):
        for k, v in (('sourcelist', name), ('source_x0', x), ('source_y0', y), ('source_z0', 0.5 * cell.dz), ('sigma_x', cell.dx),
                     ('sigma_y', cell.dx), ('sigma_z', cell.dz), ('strength', strength), ('swvmr', 0), ('line_x', lx), ('line_y', 0.0),
                     ('line_z', 0.0)):
            src[k].append(v)

    add('pt', x0, y0, 1.0, 0.0)              # 1 kg/s total per tracer; Q scaled linearly later (row 10)
    for name, side in areas:
        n = max(1, int(round(side / cell.dx)))   # 14 at 20 m, 7 at 40 m for the library's ~280 m square
        for i in range(n):
            add(name, x0 - 0.5 * side, (jc - n // 2 + i + 0.5) * cell.dx, 1.0 / n, side)
    fmt = lambda v: ','.join(f'{x:g}' if isinstance(x, float) else str(x) for x in v)
    ini = f"""[master]
npx=1
npy=1

[grid]
itot={itot}
jtot={jtot}
ktot={ktot}
xsize={cell.xsize}
ysize={cell.ysize}
zsize={zsize}
swspatialorder=2

[advec]
swadvec=2i5
cflmax=1.3
fluxlimit_list={nl}

[diff]
swdiff=smag2
dnmax=0.3

[thermo]
swthermo=dry
swbasestate=boussinesq
pbot=1e5
thref0=300.

[force]
swlspres=geo
fc={cell.fc}
swls=0
swwls=0

[boundary]
swboundary=surface
mbcbot=noslip
mbctop=freeslip
sbcbot=flux
sbctop=neumann
sbot=0
stop=0
sbot[th]={cell.heat_flux_wm2 / RHO_CP:.5f}
stop[th]=0.003
z0m=0.1
z0h=0.1
scalar_outflow={nl}
swtimedep_outflow=0
flow_direction[west]=inflow
flow_direction[north]=outflow
flow_direction[east]=outflow
flow_direction[south]=outflow

[fields]
visc=1.e-5
svisc=1.e-5
slist={nl}
rndseed={cell.seed}
rndamp[th]=0.1
rndz=300.
rndexp=2.

[source]
swsource=1
""" + '\n'.join(f'{k}={fmt(v)}' for k, v in src.items()) + f"""

[buffer]
swbuffer=1
zstart={0.8 * zsize:.1f}
sigma=0.00223
beta=2.

[limiter]
limitlist={nl}

[time]
endtime={cell.endtime}
dt=6.
dtmax=60.
savetime={cell.extra.get('savetime', 1800):g}
outputiter=20
adaptivestep=true
starttime=0
rkorder=4

[stats]
swstats=1
sampletime=300

[cross]
swcross=1
crosslist={','.join(n + '_path' for n in names)}
sampletime={cell.cross_dt}
"""
    with open(os.path.join(outdir, 'twin.ini'), 'w') as f:
        f.write(ini)
    return {'itot': itot, 'jtot': jtot, 'ktot': ktot, 'zsize': zsize, 'cells': itot * jtot * ktot}
