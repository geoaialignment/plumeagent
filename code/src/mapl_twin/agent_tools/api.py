"""Agent-facing domain tools (AS-1): schemas, implementations, argument-hash cache and provenance log.

Every model output an agent sees comes from a call it issued. Heavy calls (MAPL on a scene, LES case cells, case-cell response
tables) are memoised by argument hash so that repeated or cross-arm identical requests run once (validation_route v2.1 §1, review F13).
The hidden truth of a case is never returned by any tool.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from mapl_twin.agent_tools import departure as DEP
from mapl_twin.agent_tools import les as LES
from mapl_twin.agent_tools import estimator as EST

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AS_DATA = os.environ.get('AS_DATA', os.path.join(ROOT, 'data', 'interim', 'agent_study'))
CACHE = os.path.join(AS_DATA, 'cache')
CASES = os.path.join(AS_DATA, 'cases')

# ---- tool cards (JSON schema, OpenAI/Anthropic-compatible "input_schema") -------------------------------------------------------
TOOLS = [
    {'name': 'get_request', 'description': 'Return the assessment request for a facility case: request text, sector, association radius, '
     'as-of date, the decision threshold q* (kg/h) used for exceedance statements, and the registry footprint of the emitting area '
     '(m; 0 = point source; carries registry error).',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}}, 'required': ['case_id']}},
    {'name': 'get_ledger', 'description': 'Overpass ledger for the case: per overpass id, date, local solar time, ERA5-like 10 m wind (m/s; '
     'carries ERA5 error), surface sensible heat flux H (W/m2), boundary-layer height (m), stability -z_i/L, validity flags, and whether the '
     'overpass is new since the prior memo.',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}}, 'required': ['case_id']}},
    {'name': 'run_detector', 'description': 'Run the MAPL-EMIT detector (released pipeline v4, 640-px window) on one overpass scene. '
     'Returns detection d within the association radius, plume summaries s (log IME, log L, log peak) if detected, and the scene '
     'retrieval precision sigma (ppm m).',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}, 'op_id': {'type': 'string'}},
                      'required': ['case_id', 'op_id']}},
    {'name': 'assess_departure', 'description': 'Departure of an overpass\'s conditions from the standard LES library: dissimilarity '
     'index DI and per-axis offsets (U10/w*, boundary-layer height, source extent, U10). source_extent_m defaults to the registry footprint.',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}, 'op_id': {'type': 'string'},
                                                       'source_extent_m': {'type': 'number'}},
                      'required': ['case_id', 'op_id']}},
    {'name': 'les_request', 'description': 'Request a case-specific MicroHH LES cell (40 m, convective) for given U10 (m/s), H (W/m2), '
     'z_i (m) and source extent (m; 0 = point). Snaps to the admissible lattice; returns cell_id, or out_of_envelope with the violated '
     'ranges. Runs asynchronously (about 1 core-hour of LES plus injections); wait with les_wait.',
     'input_schema': {'type': 'object', 'properties': {'u10': {'type': 'number'}, 'H': {'type': 'number'}, 'zi': {'type': 'number'},
                                                       'source_extent_m': {'type': 'number'}},
                      'required': ['u10', 'H', 'zi', 'source_extent_m']}},
    {'name': 'les_status', 'description': 'Status of an LES cell and of its response table (injections into background scenes).',
     'input_schema': {'type': 'object', 'properties': {'cell_id': {'type': 'string'}}, 'required': ['cell_id']}},
    {'name': 'estimate', 'description': 'Facility posterior from the case overpasses. For each overpass choose the response model: '
     '"library:pt" (standard library, point source) or "library:ar" (standard library, 275 m area source), both interpolated in wind; '
     'a ready cell_id from les_request (case-specific simulation); or "exclude". Returns P(median '
     'on-rate > q*), the median on-rate with 90 % interval, the 90 % upper bound class, and the on-probability.',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'},
                                                       'response': {'type': 'object', 'additionalProperties': {'type': 'string'}},
                                                       'always_on': {'type': 'boolean'}},
                      'required': ['case_id', 'response']}},
    {'name': 'record_plan', 'description': 'Record the assessment plan before using data or model tools: decision quantity, as-of date, '
     'intended evidence (overpasses), intended model runs and why, and the compute budget. Data and model tools are available only '
     'after a plan is recorded; the plan may be revised by calling this again.',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}, 'plan': {'type': 'object'}},
                      'required': ['case_id', 'plan']}},
    {'name': 'les_wait', 'description': 'Wait until an LES cell and its response table are ready (blocks; model time is not counted).',
     'input_schema': {'type': 'object', 'properties': {'cell_id': {'type': 'string'}}, 'required': ['cell_id']}},
    {'name': 'get_memo', 'description': 'The prior signed memo for this facility, if any (statements, date, evidence used).',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}}, 'required': ['case_id']}},
    {'name': 'submit_statement', 'description': 'Submit the final facility statement. Fields: p_exceed (0-1), median_kg_h, interval_kg_h '
     '[lo, hi], ub90_class (below|straddling|above), likelihood_term (IPCC calibrated term), hold (bool) with hold_reason, caveats (list), '
     'evidence (op_ids and response models used), retractions (list of prior statements withdrawn, for re-review).',
     'input_schema': {'type': 'object', 'properties': {'case_id': {'type': 'string'}, 'statement': {'type': 'object'}},
                      'required': ['case_id', 'statement']}},
]


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:20]


def _cache_get(kind, key):
    p = os.path.join(CACHE, kind, key + '.json')
    return json.load(open(p)) if os.path.exists(p) else None


def _cache_put(kind, key, val):
    os.makedirs(os.path.join(CACHE, kind), exist_ok=True)
    json.dump(val, open(os.path.join(CACHE, kind, key + '.json'), 'w'))


class Session:
    """One agent episode: tool dispatch with provenance (W3C PROV-style activity records) and ablation switches."""

    def __init__(self, case_id: str, arm: str, disabled: tuple = (), log_path: str | None = None):
        self.case_id, self.arm, self.disabled = case_id, arm, set(disabled)
        self.case = json.load(open(os.path.join(CASES, case_id + '.json')))
        self.log_path, self.trace, self.submitted = log_path, [], None
        self.requested_cells = set()   # nominal compute charge per distinct cell, cached or not (v2.3, F6)
        self.expose_rules = 'RULES+' in self.disabled   # v2.4 information-parity arm A-RULES
        self.expose_sufficiency = 'SUFF+' in self.disabled   # v2.5 arm A-RULES-SUFF
        self.expose_tracer = 'TRACER+' in self.disabled   # v2.6 arm A-RULES-SUFF-TRACER

    # internal -----------------------------------------------------------------------------------------------------------------
    def _op(self, op_id):
        for o in self.case['overpasses']:
            if o['op_id'] == op_id:
                return o
        raise KeyError(op_id)

    PLAN_FREE = {'get_request', 'record_plan', 'get_memo'}

    def call(self, name: str, args: dict) -> dict:
        t0 = time.time()
        if name not in self.PLAN_FREE and not any(r['tool'] == 'record_plan' for r in self.trace):
            out = {'error': 'record a plan (record_plan) before using data or model tools'}
        elif name in self.disabled:
            out = {'error': f'tool {name} is not available in this configuration'}
        else:
            try:
                out = getattr(self, 't_' + name)(**args)
            except Exception as e:  # tool errors are returned to the agent, never raised
                out = {'error': f'{type(e).__name__}: {e}'}
        rec = {'t': time.time(), 'tool': name, 'args': args, 'out': out, 'seconds': round(time.time() - t0, 2)}
        self.trace.append(rec)
        if self.log_path:
            with open(self.log_path, 'a') as f:
                f.write(json.dumps(rec, default=float) + '\n')
        return out

    # tools ----------------------------------------------------------------------------------------------------------------------
    def t_get_request(self, case_id):
        c = self.case
        out = {k: c[k] for k in ('case_id', 'request', 'sector', 'radius_m', 'as_of', 'q_star_kg_h', 'site_footprint_m')}
        if self.expose_rules:   # v2.4: the facility state model the scripted arms use (PF row 44)
            out['state_model'] = 'always_on' if c['sector'] in ('landfill', 'coal') else 'on_off'
            out['basis'] = ('protocol: landfills and coal mines are modelled as always emitting (set always_on=true in estimate); '
                            'oil and gas sites may be off at an overpass (always_on=false)')
        if self.expose_tracer:   # v2.6: the library source-geometry rule the scripted arms use (AREA_CUT_M, C, v2.3)
            out['library_response'] = 'library:ar' if c['site_footprint_m'] >= 137.5 else 'library:pt'
            out['library_response_basis'] = ('protocol: a registry footprint of 137.5 m or more (midpoint of a point source and the '
                                              '275 m area source) uses the area-source library (library:ar); smaller footprints use '
                                              'the point-source library (library:pt)')
        return out

    def t_get_ledger(self, case_id):
        return {'overpasses': [{'op_id': o['op_id'], **o['ledger']} for o in self.case['overpasses']]}

    def t_run_detector(self, case_id, op_id):
        from mapl_twin.agent_tools import scenes
        return scenes.observe(self.case, self._op(op_id))

    def t_assess_departure(self, case_id, op_id, source_extent_m=None):
        led = self._op(op_id)['ledger']
        ext = self.case['site_footprint_m'] if source_extent_m is None else float(source_extent_m)
        out = DEP.assess(led['U10'], led['H'], led['BLH'], ext)
        if self.expose_sufficiency:   # v2.5: established study evidence, stated neutrally (no instruction)
            out['library_sufficiency'] = (
                'Study evidence: at fixed 10 m wind, the detector response of case-specific LES was not distinguishable from the standard library at boundary-layer heights 448-2591 m and a heat flux of 171 W m-2 (paired test, 36 backgrounds; odds ratio of detection 1.07 (95 % CI 0.74 to 1.57); difference in POD +0.002 (95 % CI -0.032 to +0.038)); a POD difference at the interval bounds changes exceedance probabilities by at most 0.061; on two-overpass evidence, case-specific simulation did not change facility statements.')
        return out

    def t_les_request(self, u10, H, zi, source_extent_m):
        s = LES.snap(u10, H, zi)
        if s['status'] != 'ok':
            return s
        from mapl_twin.agent_tools import responses
        r = responses.request_cell(s['point'], LES.tracer_for(float(source_extent_m)))
        self.requested_cells.add(r['cell_id'])
        # uniform answer whether or not the cell already exists (v2.3, F6): no free-compute signal to the agent
        return {'cell_id': r['cell_id'], 'lattice_point': s['point'], 'tracer': LES.tracer_for(float(source_extent_m)),
                'status': 'submitted', 'nominal_cost_core_h': 1.0}

    def t_les_status(self, cell_id):
        from mapl_twin.agent_tools import responses
        return responses.status(cell_id)

    def t_estimate(self, case_id, response, always_on=False):
        from mapl_twin.agent_tools import responses
        return responses.estimate(self.case, response, always_on, self._observed(), no_pod='POD' in self.disabled)

    def t_record_plan(self, case_id, plan):
        return {'recorded': True}

    def t_les_wait(self, cell_id, timeout_s=6 * 3600, poll_s=60):
        from mapl_twin.agent_tools import responses
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            st = responses.status(cell_id)
            if st['table'] == 'ready' or st['les'] == 'failed':
                st['waited_s'] = round(time.time() - t0)
                return st
            time.sleep(poll_s)
        return {**responses.status(cell_id), 'error': 'timeout'}

    def t_get_memo(self, case_id):
        return self.case.get('prior_memo') or {'memo': None}

    def t_submit_statement(self, case_id, statement):
        self.submitted = statement
        return {'received': True}

    def _observed(self):
        """Detector outputs already obtained in this episode (estimate may only use scenes the agent ran)."""
        obs = {}
        for r in self.trace:
            if r['tool'] == 'run_detector' and 'error' not in r['out']:
                obs[r['args']['op_id']] = r['out']
        return obs
