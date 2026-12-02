"""Synthetic-truth scenes (OSSE observations) for agent cases: real EMIT window + nature-run plume -> MAPL detector (AS-1).

The nature plume of an overpass (hidden truth: on/off, Q, nature run, tracer, snapshot, direction) is injected into the real
pre-cut-off pseudo-source window of that overpass with the same operator as the tools (T5), and the released detector is run.
Results are cached by the overpass id and truth hash, so every arm that runs the detector on an overpass sees the same observation.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from mapl_twin.agent_tools import observation as O, injection as I

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CACHE = os.path.join(os.environ.get('AS_DATA', os.path.join(ROOT, 'data', 'interim', 'agent_study')), 'cache', 'scenes')


def nature_column(nat: dict):
    """Return (column kg m-2 per 1 kg/s, source (row, col) in grid indices, dx) for a nature-run snapshot."""
    if nat['source'] in ('microhh', 'library'):
        # 'microhh': fraternal nature runs (data/les/nature_40m/...); 'library': seed-3 identical-twin noise-floor reference only
        from mapl_twin.agent_tools import les as L
        d = os.path.join(ROOT, nat['run_dir'])
        arr, t, dx = L.columns(d, nat['tracer'])
        return arr[nat['snapshot']], L.source_index(d), dx
    if nat['source'] == 'gorrono':
        from mapl_twin.agent_tools import gorrono as G
        return G.column(nat)
    raise ValueError(nat['source'])


def observe(case: dict, op: dict) -> dict:
    tr = op['truth']
    key = hashlib.sha256(json.dumps([op['op_id'], tr], sort_keys=True).encode()).hexdigest()[:20]
    p = os.path.join(CACHE, key + '.json')
    if os.path.exists(p):
        return json.load(open(p))
    w = O.fetch_window(op['l1b_asset'], op['crs'], op['transform'], op['lat'], op['lon'], key=op['op_id'])
    rad = w.rad
    if tr['on'] and tr['Q_kg_h'] > 0 and not tr.get('real_scene'):   # real-release anchor: the plume is in the scene already
        col, src, dx = nature_column(tr['nature'])
        enh = I.kg_m2_to_ppm_m(I.place_column(col * tr['Q_kg_h'] / 3600.0, dx, src, O.N, O.source_pixel(w), tr['nature']['dir_deg']))
        rad = I.inject(w.rad, w.valid, enh, w.sza, w.vza)
    from mapl_twin.matched_filter import unit_absorption, retrieval_and_sigma
    idx, k = unit_absorption()
    _, sig, _, _ = retrieval_and_sigma(rad, w.xtrack, w.valid, idx, k)   # scene precision as an analyst would compute it (two-pass 2-sigma exclusion)
    det = O.detect(w, case['radius_m'], rad=rad)
    out = {'d': det['d'], 's': det.get('s'), 'sigma_ppm_m': float(sig), 'valid_fraction': float(w.valid.mean()),
           'n_instances_any': len(det['instances'])}
    os.makedirs(CACHE, exist_ok=True)
    if tr.get('real_scene'):   # real windows (anchor, v4 real catalog): full instance list kept for analysis, never shown to the agent
        os.makedirs(CACHE + '_full', exist_ok=True)
        json.dump({'op_id': op['op_id'], 'radius_m': case['radius_m'], **out, 'instances': det['instances']},
                  open(os.path.join(CACHE + '_full', key + '.json'), 'w'))
    json.dump(out, open(p, 'w'))
    return out
