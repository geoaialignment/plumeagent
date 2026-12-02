"""Response models for the estimator (AS-1): library tables, case-cell tables, POD fits, and the T6 call behind the `estimate` tool.

- Library-only response ('library:pt' or 'library:ar'): the five wind cells at z_i = 1200 m (seeds 1-2), log-likelihood interpolated
  linearly in U10 (PF row 59). The BLH pair is a paper-1 sensitivity and is not part of the library-only response.
- Case-cell response: the requested lattice cell's own table, with Q/U similarity inside the wind marginalisation.
- POD per table (C, labelled): Burr link with the scene precision as covariate and the wind fixed at the cell's realised U10:
  POD = eps_FP + (1 - eps_FP) (1 - (1 + x^2)^-1.5), x = a Q^b / sigma^c (Conrad 2023 / Ayasse 2024 form, PF row 57), MLE per table.
- eps_FP: rate of qualifying instances (cluster_size > 13) with origin within R in unmodified tool-calibration windows (PF row 57, AS-1).
"""
from __future__ import annotations

import glob
import json
import os
from functools import lru_cache

import numpy as np
from scipy import optimize

from mapl_twin.agent_tools import estimator as EST
from mapl_twin.agent_tools import les as LES
from mapl_twin.agent_tools import likelihood as LK

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AS_DATA = os.environ.get('AS_DATA', os.path.join(ROOT, 'data', 'interim', 'agent_study'))   # test runs use a separate root
TABLES = os.path.join(AS_DATA, 'tables')
QUEUE = os.path.join(AS_DATA, 'table_queue.jsonl')
N_BG = int(os.environ.get('AS_N_BG', '6'))  # lean design (2026-10-13): 2 backgrounds per sigma tertile (env: test hook)
LIB_DIR = os.path.join(ROOT, 'data', 'les', 'library_40m')


import threading
_NC_LOCK = threading.Lock()   # HDF5/netCDF4 is not thread-safe: parallel agent episodes crashed (segfault, night run 10-14)


@lru_cache(maxsize=512)
def realised_u10(case_dir: str) -> float:
    with _NC_LOCK:
        return _realised_u10(case_dir)


def _realised_u10(case_dir: str) -> float:
    import netCDF4
    f = glob.glob(os.path.join(case_dir, 'twin.default.*.nc'))[0]
    with netCDF4.Dataset(f) as d:
        t = d['time'][:]; z = d['z'][:]
        g = d.groups['default']; u = g.variables['u'][:]; v = g.variables['v'][:]
    sel = t >= 3600.0
    return float(np.interp(np.log(10.0), np.log(z), np.sqrt(u[sel] ** 2 + v[sel] ** 2).mean(0)))


def library_cells():
    """[(cell_id, case_dirs, tracer, u10_realised)] for the five wind cells, seeds 1-2, both tracers."""
    out = []
    from mapl_twin.agent_tools.les import DESIGN
    for c in DESIGN['cells']:
        dirs = [os.path.join(LIB_DIR, f"u{c['u10_target']:.2f}_s{s}") for s in (1, 2)]
        for tr in ('pt', 'ar'):
            out.append((f"lib_u{c['u10_target']:.2f}_{tr}", dirs, tr))
    return out


def _records(cell_id: str):
    recs = []
    for f in sorted(glob.glob(os.path.join(TABLES, f'{cell_id}__bg__*.jsonl'))):
        recs += [json.loads(l) for l in open(f)]
    return recs


def eps_fp(R: float) -> float:
    b = [json.load(open(f)) for f in glob.glob(os.path.join(TABLES, 'baseline__*.json'))]
    if not b:
        return 0.0
    return float(np.mean([any(h[0] <= R for h in x['hits']) for x in b]))


X50 = (2 ** (2 / 3) - 1) ** 0.5     # x at which the Burr link 1 - (1 + x^2)^-1.5 equals 0.5
SIG_REF = 300.0                     # reference scene precision (ppm m) for the location parameter (C; near the development median)


def _fit_pod(Q, sig, d, eps):
    """Burr-link POD (Conrad 2023 / Ayasse 2024 form) re-parameterised for identifiability (C, 2026-10-13):
    x = X50 * (Q / q50)^b * (sig / SIG_REF)^-c, so q50 is the rate at POD 0.5 for the reference scene. Bounded MLE:
    log q50 in [log 10, log 1e5] kg/h, b in [0.3, 6], c in [0, 3]. Returns pod(Q, sig) and the parameters."""
    Q, sig, d = np.asarray(Q, float), np.asarray(sig, float), np.asarray(d, float)

    def pod(q, s, th):
        x = X50 * (np.asarray(q, float) / np.exp(th[0])) ** th[1] * (np.asarray(s, float) / SIG_REF) ** (-th[2])
        return eps + (1 - eps) * (1 - (1 + x ** 2) ** -1.5)

    def nll(th):
        p = np.clip(pod(Q, sig, th), 1e-9, 1 - 1e-9)
        return -(d * np.log(p) + (1 - d) * np.log(1 - p)).sum()

    bounds = [(np.log(10.0), np.log(1e5)), (0.3, 6.0), (0.0, 3.0)]
    best = min((optimize.minimize(nll, [lq, b0, 1.0], method='L-BFGS-B', bounds=bounds)
                for lq in np.log([100.0, 500.0, 2000.0, 8000.0]) for b0 in (1.0, 2.5)), key=lambda r: r.fun)
    th = best.x
    par = {'q50_ref_kg_h': float(np.exp(th[0])), 'b': float(th[1]), 'c': float(th[2]), 'n': int(d.size), 'n_det': int(d.sum()),
           'at_bound': [bool(abs(v - lo) < 1e-6 or abs(v - hi) < 1e-6) for v, (lo, hi) in zip(th, bounds)]}
    return (lambda q, s: pod(q, s, th)), par


@lru_cache(maxsize=256)
def table(cell_id: str, u10: float, R: float):
    recs = _records(cell_id)
    if not recs:
        return None
    Q = np.array([r['Q'] for r in recs]); sig = np.array([r['sigma'] for r in recs])
    d, S = [], []
    for r in recs:
        h = [x for x in r['hits'] if x[0] <= R]
        d.append(int(bool(h)))
        S.append(max(h, key=lambda x: x[1])[1:] if h else [np.nan] * 3)
    d = np.array(d)
    eps = eps_fp(R)
    pod, par = _fit_pod(Q, sig, d, eps)
    t = LK.ResponseTable(cell_id, u10, Q, d, np.array(S, float), sig)
    # a monotone Burr link cannot describe POD that falls with Q (small association radius: the detector's origin moves downwind
    # with plume size); then the empirical POD per Q grid point is used instead (v2.3-night note; C)
    t.pod_fn = None if any(par['at_bound'][:2]) else pod
    t.pod_par = par
    return t


# ---- agent-triggered case cells ------------------------------------------------------------------------------------------------
def request_cell(point: dict, tracer: str) -> dict:
    sub = LES.submit(point)
    cell_id = f"{sub['case']}__{tracer}"
    os.makedirs(os.path.dirname(QUEUE), exist_ok=True)
    with open(QUEUE, 'a') as f:
        f.write(json.dumps({'cell_id': cell_id, 'case': sub['case'], 'tracer': tracer}) + '\n')
    return {'cell_id': cell_id, 'lattice_point': point, 'les': sub['status'], 'table': status(cell_id)['table']}


def status(cell_id: str) -> dict:
    case = cell_id.split('__')[0]
    les = LES.status(case)
    n = len(glob.glob(os.path.join(TABLES, f'{cell_id}__bg__*.jsonl')))
    return {'cell_id': cell_id, 'les': les['status'], 'simulated_s': les.get('simulated_s', 0),
            'table': 'ready' if n >= N_BG else (f'partial ({n}/{N_BG} backgrounds)' if n else 'not built')}


# ---- estimate tool -------------------------------------------------------------------------------------------------------------
def estimate(case: dict, response: dict, always_on: bool, observed: dict, no_pod: bool = False) -> dict:
    """no_pod (ablation A - POD, v2.1 F7/N12): POD removed from T5 and T6 - non-detections carry no likelihood and detections use
    the summary likelihood only (detection-only counting)."""
    r = posterior_for(case, response, always_on, observed, no_pod)
    if 'error' in r:
        return r
    out = EST.statements(r['res'], case['q_star_kg_h'])
    out['response_used'] = r['used']
    return out


def posterior_for(case: dict, response: dict, always_on: bool, observed: dict, no_pod: bool = False) -> dict:
    """The estimator posterior behind estimate() (factored out 2026-10-14 for the v4 sealed-year forecast; behaviour unchanged)."""
    R = case['radius_m']
    Qeval = np.exp(EST.LOGQ)
    lls, ds, used = [], [], {}
    lib = {}
    for op in case['overpasses']:
        choice = response.get(op['op_id'], 'exclude')
        if choice == 'exclude':
            continue
        if op['op_id'] not in observed:
            return {'error': f"run_detector has not been called for {op['op_id']}"}
        ob = observed[op['op_id']]
        s = [ob['s']['log_ime'], ob['s']['log_L'], ob['s']['log_peak']] if ob.get('s') else None
        u = op['ledger']['U10']; sig = ob['sigma_ppm_m']
        if choice.startswith('library:'):
            tr = choice.split(':')[1]
            if tr not in lib:
                lib[tr] = [table(cid, realised_u10(dirs[0]), R) for cid, dirs, t in library_cells() if t == tr]
                if any(x is None for x in lib[tr]):
                    return {'error': 'library tables not built'}
            ll = LK.overpass_loglik(Qeval, ob['d'], s, u, 'library', library=lib[tr], sig=sig, no_pod=no_pod)
        else:
            st = status(choice)
            if st['table'] != 'ready':
                return {'error': f'cell {choice} not ready: {st}'}
            t = table(choice, realised_u10(os.path.join(LES.BASE, choice.split('__')[0])), R)
            ll = LK.overpass_loglik(Qeval, ob['d'], s, u, 'case', case=t, sig=sig, no_pod=no_pod)
        lls.append(ll); ds.append(ob['d']); used[op['op_id']] = choice
    if not lls:
        return {'error': 'no overpass selected'}
    res = EST.posterior(lls, ds, eps_fp(R), always_on=always_on)
    return {'res': res, 'used': used}
