"""T4 LES tool (AS-1): case cells on an admissible lattice, asynchronous MicroHH runs, column snapshots.

- Model: MicroHH 2.0.2, 40 m / 16 m, smag2, convective class, domain and forcing of PF rows 1-10, 64, 68 (src/mapl_twin/les_case.py).
- Independent inputs (validation_route v2.1 §1): realised U10, surface heat flux H, boundary-layer height z_i, area-source extent.
- Admissible ranges: q05-q95 of convective 10-14 LST pre-cut-off overpasses (ERA5; data/interim/step0/era5_at_overpasses.csv, n = 918):
  U10 0.86-6.96 m/s, H 54.7-356.3 W/m2, BLH 448-2591 m (D). Extent 60-300 m (Gorroño area-tracer sizes; D). Outside -> 'out_of_envelope'.
- Lattice (C, labelled): U10 at the library targets and their midpoints; H and z_i at q05/q25/q50/q75/q95. Requests snap to the
  nearest lattice point, so repeated requests share one run (cache).
- v2.3 (lean): one case-cell run carries the point tracer and four area tracers of 60/120/180/300 m (EXTENTS); the requested
  footprint selects the tracer (nearest extent; 'pt' below 30 m, C). endtime 5400 s = 1 h spin-up (PF row 6) + 15 snapshots at 120 s.
- Geostrophic wind: Ug = U10 x (Ug/U10 ratio of the library precursor, interpolated in U10; D). The realised U10 of each case run is
  computed and returned, and is what enters the mapping (PF row 59 practice).
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time

import numpy as np

from mapl_twin.les_case import Cell, write_case

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE = os.environ.get('AS_LES_BASE', os.path.join(ROOT, 'data', 'les', 'case_cells'))
MICROHH = os.path.join(ROOT, 'tools', 'microhh', 'build_serial', 'microhh')
DESIGN = json.load(open(os.path.join(ROOT, 'data', 'interim', 'step0', 'library_design.json')))

RANGE = {'u10': (0.86, 6.96), 'H': (54.7, 356.3), 'zi': (448.0, 2591.0), 'extent': (0.0, 300.0)}
_TARGETS = [c['u10_target'] for c in DESIGN['cells']]
LATTICE = {
    'u10': sorted(_TARGETS),   # v2.3-night: the library wind targets only (C), so a case cell differs from the library in H, z_i, extent
    'H': [54.7, 116.0, 170.8, 240.5, 356.3],
    'zi': [448.0, 796.0, 1190.0, 1622.0, 2591.0],
}
EXTENTS = [60.0, 120.0, 180.0, 300.0]


def tracer_for(footprint_m: float) -> str:
    if footprint_m < 30.0:
        return 'pt'
    return f'a{int(min(EXTENTS, key=lambda e: abs(e - footprint_m))):03d}'


def _ug_ratio(u10: float) -> float:
    xs = [c['u10_realised_it0'] for c in DESIGN['cells']]
    ys = [c['ug_guess'] / c['u10_realised_it0'] for c in DESIGN['cells']]
    o = np.argsort(xs)
    return float(np.interp(u10, np.array(xs)[o], np.array(ys)[o]))


def snap(u10: float, H: float, zi: float) -> dict:
    """Admissibility check and nearest lattice point. Returns {'status': 'ok'|'out_of_envelope', 'point': {...}, 'reason': ...}."""
    req = {'u10': u10, 'H': H, 'zi': zi}
    bad = [k for k, v in req.items() if not (RANGE[k][0] <= v <= RANGE[k][1])]
    if bad:
        return {'status': 'out_of_envelope', 'reason': {k: [req[k], RANGE[k]] for k in bad}}
    pt = {k: min(LATTICE[k], key=lambda x: abs(x - v)) for k, v in req.items()}
    return {'status': 'ok', 'point': pt}


def case_name(pt: dict, seed: int = 1) -> str:
    return f"c_u{pt['u10']:.2f}_H{pt['H']:.0f}_z{pt['zi']:.0f}_s{seed}"


def submit(pt: dict, seed: int = 1, nice: int = 10, endtime: float = float(os.environ.get('AS_LES_ENDTIME', '5400')),
           base: str | None = None) -> dict:
    """Write and start a case cell (non-blocking). Idempotent: an existing case is not restarted.

    endtime (lean design, 2026-10-13): 1 h spin-up (PF row 6) + 30 min sampled = 15 snapshots at 120 s (PF row 7)."""
    name = case_name(pt, seed)
    d = os.path.join(base or BASE, name)
    if os.path.exists(os.path.join(d, 'done.flag')) or os.path.exists(os.path.join(d, 'running.flag')):
        return {'case': name, 'status': status(name)['status']}
    cell = Cell(name=name, ug=pt['u10'] * _ug_ratio(pt['u10']), heat_flux_wm2=pt['H'], zi=pt['zi'], seed=seed, dx=40.0, dz=16.0,
                ztop=max(2400.0, 2 * pt['zi']), endtime=endtime,
                extra={'savetime': 2 * endtime, 'extents': EXTENTS})  # no restart files: case cells are never continued (disk budget)
    info = write_case(cell, d)
    if not os.path.exists(os.path.join(d, 'microhh')):
        os.symlink(MICROHH, os.path.join(d, 'microhh'))
    open(os.path.join(d, 'running.flag'), 'w').close()
    subprocess.Popen(['bash', '-c', f'cd "{d}" && nice -n {nice} ./microhh init twin > init.log 2>&1 && '
                                    f'nice -n {nice} ./microhh run twin > run.log 2>&1 && touch done.flag; rm -f running.flag'],
                     start_new_session=True)
    return {'case': name, 'status': 'submitted', 'grid': info}


def status(name: str) -> dict:
    """done: done.flag or a finished run.log; running: running.flag with output written in the last 20 min; failed otherwise
    (a killed or stalled run must not leave callers waiting; night-run hardening 2026-10-13)."""
    d = os.path.join(BASE, name)
    if not os.path.isdir(d):
        return {'case': name, 'status': 'unknown'}
    outs = glob.glob(os.path.join(d, 'pt_path.xy.000.*'))
    t = sorted(int(f.rsplit('.', 1)[1]) for f in outs)
    log = os.path.join(d, 'run.log')
    finished = os.path.exists(log) and 'Finished run' in open(log).read()[-300:]
    if os.path.exists(os.path.join(d, 'done.flag')) or finished:
        st = 'done'
    elif os.path.exists(os.path.join(d, 'running.flag')):
        newest = max([os.path.getmtime(f) for f in outs + [os.path.join(d, 'running.flag')]])
        st = 'running' if time.time() - newest < 1200 else 'failed'
    else:
        st = 'failed'
    return {'case': name, 'status': st, 'simulated_s': t[-1] if t else 0}


def columns(case_dir: str, tracer: str = 'pt', spinup: float = 3600.0, every: float = 120.0) -> tuple[np.ndarray, list[int], float]:
    """Column-integrated tracer snapshots after spin-up: (n, ny, nx) kg m-2 per 1 kg/s source, times, dx.

    MicroHH cross-section files are raw float64 arrays of (jtot, itot)."""
    ini = open(os.path.join(case_dir, 'twin.ini')).read()
    g = lambda k: float(ini.split(f'\n{k}=')[1].split('\n')[0])
    itot, jtot, xsize = int(g('itot')), int(g('jtot')), g('xsize')
    files = sorted(glob.glob(os.path.join(case_dir, f'{tracer}_path.xy.000.*')), key=lambda f: int(f.rsplit('.', 1)[1]))
    sel = [f for f in files if int(f.rsplit('.', 1)[1]) >= spinup and (int(f.rsplit('.', 1)[1]) - spinup) % every == 0]
    arr = np.stack([np.fromfile(f, dtype=np.float64).reshape(jtot, itot) for f in sel]) if sel else np.zeros((0, jtot, itot))
    return arr, [int(f.rsplit('.', 1)[1]) for f in sel], xsize / itot


def source_index(case_dir: str) -> tuple[float, float]:
    """(row, col) of the point source in LES grid indices (cell centres)."""
    ini = open(os.path.join(case_dir, 'twin.ini')).read()
    g = lambda k: float(ini.split(f'\n{k}=')[1].split('\n')[0])
    dx = g('xsize') / g('itot')
    x0 = float(ini.split('\nsource_x0=')[1].split(',')[0]); y0 = float(ini.split('\nsource_y0=')[1].split(',')[0])
    return (y0 / dx - 0.5, x0 / dx - 0.5)
