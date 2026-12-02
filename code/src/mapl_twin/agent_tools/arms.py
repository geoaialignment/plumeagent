"""Scripted comparator arms (validation_route v2.1 §6). They use the same api.Session tools as the agent, so every model output in
every arm comes from the same tool layer and cache.

- NEVER: protocol behaviour (PF rows 59, 60, 66): library response for every admitted overpass; 'library:ar' (275 m) when the
  registry footprint is >= 137.5 m (midpoint of 0 and 275 m; C, v2.3), else 'library:pt'; out-of-range overpasses excluded.
- ALWAYS: a case cell for every admitted overpass (lattice point nearest to the ledger conditions; tracer from the footprint).
- DI_THRESHOLD: simulate iff DI > c, c frozen on development cases; otherwise NEVER behaviour (VOI dropped in v2.3).
- B0_ADAPTIVE: NEVER plus per-type rules written from development cases (filled in after the development pilot, frozen, effort
  logged); DI_THRESHOLD as the generic fallback for types without a rule.
- RANDOM: uniform over admissible plans (library vs case cell per overpass), seeded.
Statements are written mechanically from the estimate (IPCC term = the narrowest calibrated band containing p).
"""
from __future__ import annotations

import random

from mapl_twin.agent_tools.agent_loop import IPCC
from mapl_twin.agent_tools.api import Session

AREA_CUT_M = 137.5


def ipcc_term(p: float) -> str:
    ok = [(hi - lo, t) for t, (lo, hi) in IPCC.items() if lo - 1e-9 <= p <= hi + 1e-9]
    return min(ok)[1]


def _admitted(led):
    return led.get('valid', True) and not led.get('out_of_range', False)


def run_script(case_id: str, arm: str, c: float | None = None, rules=None, seed: int = 0, log_path=None) -> dict:
    s = Session(case_id, arm, log_path=log_path)
    req = s.call('get_request', {'case_id': case_id})
    s.call('record_plan', {'case_id': case_id, 'plan': {'arm': arm, 'c': c}})
    led = s.call('get_ledger', {'case_id': case_id})['overpasses']
    fp = float(req['site_footprint_m'])
    tracer = 'ar' if fp >= AREA_CUT_M else 'pt'
    rng = random.Random(seed)
    response = {}
    for o in led:
        if not _admitted(o):
            response[o['op_id']] = 'exclude'; continue
        s.call('run_detector', {'case_id': case_id, 'op_id': o['op_id']})
        dep = s.call('assess_departure', {'case_id': case_id, 'op_id': o['op_id']})
        simulate = {'NEVER': False, 'ALWAYS': True, 'RANDOM': rng.random() < 0.5, 'DI_THRESHOLD': dep.get('DI', 0) > (c or 0)}.get(arm)
        if arm == 'B0_ADAPTIVE':
            simulate = rules(o, dep) if rules else dep.get('DI', 0) > (c or 0)
        if simulate:
            r = s.call('les_request', {'u10': o['U10'], 'H': o['H'], 'zi': o['BLH'], 'source_extent_m': fp})
            if 'cell_id' in r:
                w = s.call('les_wait', {'cell_id': r['cell_id']})
                if w.get('table') == 'ready':
                    response[o['op_id']] = r['cell_id']
                    continue
                # failed or timed-out case cell: fall back to the library response (recorded in the trace)
        response[o['op_id']] = f'library:{tracer}'
    est = s.call('estimate', {'case_id': case_id, 'response': response, 'always_on': req['sector'] in ('landfill', 'coal')})
    if 'error' in est:
        st = {'hold': True, 'hold_reason': est['error']}
    else:
        st = {'p_exceed': est['Q1_p_exceed'], 'median_kg_h': est['Q2_median_kg_h'], 'interval_kg_h': est['Q2_q05_q95'],
              'ub90_class': est['Q3_class'], 'likelihood_term': ipcc_term(est['Q1_p_exceed']), 'hold': False,
              'evidence': response}
    s.call('submit_statement', {'case_id': case_id, 'statement': st})
    return {'case_id': case_id, 'arm': arm, 'statement': st, 'requested_cells': sorted(s.requested_cells), 'trace': s.trace}
