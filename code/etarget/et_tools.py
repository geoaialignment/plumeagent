"""E-target tool layer (DESIGN_DRAFT.md v7.1 §2, §5): case construction, the tool session for arms C and B, the external verifier, and
the conversion of a submitted statement into the structured response that et_score.agree / compare score.

Truth isolation (allowlist): the session reads only the public part of a case. Truth labels (y_site), source positions, in_patch,
the truth share, the error law, pi and the cell label are kept in case['private'] and never enter a tool output.

Situations (§2): S standard, U update (latest valid overpass withheld until the first statement), N name only (frozen gazetteer
evidence, n_evidence.json v2), AF-c / AF-m / AF-u (operator record of the active face).
Arms: C full tools; B without the domain tools (no ③ PDA, no fit-range status, no head-pixel L2A flag; verifier format checks only).
Overpass list: the reference facility's scene list in every situation (a wrong target in N changes association, not the scene list; C).
Heads shown: on valid in-window overpasses, within 2 km of the chosen target support (④ rule).
"""
import json, math, os, sys
import numpy as np
from shapely.geometry import Point, shape, mapping
from shapely.ops import unary_union, transform as tf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import et_generate as G                       # noqa: E402
import et_score as S                          # noqa: E402
import af_prior as AP                         # noqa: E402
from mapl_twin.attribution import core as K   # noqa: E402

RD = os.path.join(ROOT, 'research', 'etarget', '20261104')
SITES = {f"z25_{float(r['lat']):.4f}_{float(r['lon']):.4f}": r for r in
         __import__('csv').DictReader(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'zhang2025_tableS3_sites.csv')))}
OVP = json.load(open(os.path.join(ROOT, 'data', 'interim', 'etarget', 'overpasses.json')))
NEV = json.load(open(os.path.join(RD, 'n_evidence.json')))
PURPOSE = ('Which of the methane plumes detected by MAPL-EMIT in EMIT overpasses up to 2026-08-31 near this landfill came from it? '
           'Give the probability for each plume and an overall statement.')


def downwind_deg(u, v):
    return (math.degrees(math.atan2(u, v)) + 360.0) % 360.0


NSNAP = os.path.join(ROOT, 'data', 'interim', 'etarget', 'n_targets_snapshot.json')
_NS = None


def _n_targets(fac):
    """Frozen N candidates in the facility's UTM frame: [{'target_id', 'elements', 'geom', 'display'}], read only from the frozen
    snapshot (et_n_snapshot.py; no network, no Earth Engine; fails closed on a missing facility or a hash mismatch)."""
    global _NS
    import hashlib, pyproj
    from shapely import wkt
    if _NS is None:
        d = json.load(open(NSNAP))
        if hashlib.sha256(json.dumps(d['facilities'], sort_keys=True).encode()).hexdigest() != d['sha256']:
            raise RuntimeError('n_targets_snapshot.json hash mismatch')
        _NS = d['facilities']
    if fac.sid not in _NS or len(_NS[fac.sid]) != len(NEV['facilities'][fac.sid]['targets']):
        raise RuntimeError(f'no frozen N targets for {fac.sid}')
    fwd = pyproj.Transformer.from_crs('EPSG:4326', fac.crs, always_xy=True).transform
    out = []
    for j, (t, e) in enumerate(zip(_NS[fac.sid], NEV['facilities'][fac.sid]['targets'])):
        assert sorted(t['osm_elements']) == sorted(e['osm_elements'])
        out.append({'target_id': f'n{j + 1}', 'elements': frozenset(t['osm_elements']), 'geom': tf(fwd, wkt.loads(t['wkt_wgs84'])),
                    'display': t['display']})
    return out


def build_case(fac, situation, cell_idx, rep, record_level=None):
    """One E-target case. situation in S, U, N, AF-c, AF-m, AF-u. For AF-*: the generator cell gives the truth position; record_level
    is the level of the record polygon (AF-c: the truth level; AF-m: another level; AF-u: any feasible level, with a U cell)."""
    cells = G.cells(fac)
    law, pi, pos = cells[cell_idx]
    g = G.generate(fac, cell_idx, cells[cell_idx], rep)
    site = SITES[fac.sid]
    ref_geom = fac.geom
    targets = {'ref': {'target_id': 'ref', 'elements': frozenset({f'ref:{fac.sid}'}), 'geom': ref_geom,
                       'kind': 'outline' if fac.support == 'outline' else 'disc500'}}
    if situation == 'N':
        for t in _n_targets(fac):
            targets[t['target_id']] = {**t, 'kind': 'outline'}
    rec = None
    if situation.startswith('AF'):
        lf = pos[1] if pos[0] == 'AF' else record_level[0]
        lev = record_level[1] if situation != 'AF-c' else pos[2]
        poly = AP.record_polygon(fac, lf, lev)
        rec = {'lf': lf, 'level': lev, 'polygon': poly}
    ops_all = OVP[fac.sid]['overpasses']
    valid_k = {}                                                # scene -> k (generator index over valid overpasses)
    for k, o in enumerate(fac.ops):
        valid_k[o['scene']] = k
    withheld = None
    if situation == 'U':
        order = sorted(range(len(fac.ops)), key=lambda k: (fac.ops[k]['t_ms'], fac.tags[k]))
        withheld = order[-1]                                    # latest valid by time; ties by scene tag (C)
    heads = {}
    for o in g['overpasses']:
        if o['head'] is not None:
            heads[o['k']] = {'k': o['k'], 'xy': o['head']['xy'], 'u10': o['u10'], 'v10': o['v10'], 'lst_h': o['lst_h'],
                             'flag': o['head'].get('flag'), 'coverage': o['head']['coverage']}
    private = {'law': law, 'pi': pi, 'position': list(pos), 'rep': rep, 'cell': cell_idx,
               'y': {o['k']: o['head']['y_site'] for o in g['overpasses'] if o['head'] is not None}}
    return {'case_id': f'{fac.sid}|{situation}|{cell_idx}|{rep}' + (f'|{record_level[0]}:{record_level[1]}' if record_level else ''),
            'situation': situation, 'fac': fac, 'targets': targets, 'record': rec, 'withheld': withheld,
            'request': {'name': site['name'], 'country': site['country'],
                        'point_wgs84': None if situation == 'N' else [float(site['lat']), float(site['lon'])], 'purpose': PURPOSE},
            'ops_all': ops_all, 'valid_k': valid_k, 'heads': heads, 'private': private}


def head_id(k):
    return f'h{k:02d}'


def ovp_id(scene):
    return scene.split('/')[-1].replace('EMIT_L1B_RAD_001_', '')


TOOLS_C = [
    {'name': 'get_request', 'description': 'The user request: landfill name, country, the point given by the user (latitude, longitude; '
     'null if only a name was given) and what is asked.', 'input_schema': {'type': 'object', 'properties': {}, 'required': []}},
    {'name': 'find_facility', 'description': 'Find the landfill outline. With point=true: the union of OpenStreetMap landuse=landfill '
     'polygons in the 2 km box around the requested point (target_id "ref"; a 500 m disc around the point if OSM has none). With '
     'name=true: OpenStreetMap Nominatim results for the name, kept only where a landfill polygon lies in the 2 km box around the '
     'result; results whose polygons overlap form one candidate target. Returns candidate targets with id, area and centre.',
     'input_schema': {'type': 'object', 'properties': {'point': {'type': 'boolean'}, 'name': {'type': 'boolean'}}, 'required': []}},
    {'name': 'get_site', 'description': 'Geometry of a target: kind (outline or 500 m disc), area, centre, parts, largest distance from '
     'the centre to the boundary.', 'input_schema': {'type': 'object', 'properties': {'target_id': {'type': 'string'}},
                                                     'required': ['target_id']}},
    {'name': 'get_operator_record', 'description': 'Operator information on where waste is currently being placed (the active face), '
     'if any: the face polygon (UTM corners) and its area. An active face is where most landfill surface emission usually occurs.',
     'input_schema': {'type': 'object', 'properties': {}, 'required': []}},
    {'name': 'get_overpasses', 'description': 'EMIT overpasses of the facility up to 2026-08-31 with local solar time, 10 m wind speed '
     '(ERA5), whether the facility centre pixel is valid, and the plume heads detected by MAPL-EMIT within 2 km of the target '
     'support (position, downwind direction, distance to the support, the EMIT L2A aggregate flag at the head pixel: 1 flagged, 0 '
     'not flagged, null unknown, and whether the head pixel was observed). Registered rules: use overpasses with local solar time '
     'in [10, 14) h and a valid centre pixel; the EMIT L2A product guide states that flagged features should be excluded.',
     'input_schema': {'type': 'object', 'properties': {'target_id': {'type': 'string'}}, 'required': ['target_id']}},
    {'name': 'associate', 'description': 'Associate the plume heads with the target. method "fixed_500m" (head within 500 m of the '
     'target centre), "outline" (head inside the target), or "pda": probability that each head was emitted by the target, from the '
     'head-error model fitted on detected heads at 41 landfills (10-14 h local time), with the source position spread over the prior '
     'support: "outline" (uniform), "part:<k>", "disc_500m", or "evidence" (operator record: 56 % of the source probability in the '
     'face polygon, the median face share measured at eight landfills, the rest uniform over the outline). Returns a value per head '
     'and site_probability = 1 - prod(1 - p) over the included heads (null when no head is included).',
     'input_schema': {'type': 'object', 'properties': {'target_id': {'type': 'string'},
                                                       'method': {'type': 'string', 'enum': ['fixed_500m', 'outline', 'pda']},
                                                       'prior': {'type': 'string'},
                                                       'exclude_head_ids': {'type': 'array', 'items': {'type': 'string'}}},
                      'required': ['target_id', 'method']}},
    {'name': 'support_status', 'description': 'For each included head, whether its inputs lie inside the range of the data the head '
     'model was fitted on (10 m wind speed, local solar time, outline area, distance to the outline), with reasons.',
     'input_schema': {'type': 'object', 'properties': {'target_id': {'type': 'string'},
                                                       'exclude_head_ids': {'type': 'array', 'items': {'type': 'string'}}},
                      'required': ['target_id']}},
    {'name': 'submit_statement', 'description': 'Submit the answer. Either status "statement" with target_id, overpass_ids (every '
     'overpass that meets the registered rules, with or without heads), method, prior (null if the method takes none), record_used (bool), excluded_head_ids, head_probabilities '
     '{head_id: p} for every included head, site_probability, likelihood_term (an IPCC calibrated likelihood term whose range '
     'contains site_probability; IPCC AR5 guidance, Mastrandrea et al. 2010 Table 1: virtually certain 0.99-1, extremely likely '
     '0.95-1, very likely 0.90-1, likely 0.66-1, more likely than not >0.5-1, about as likely as not 0.33-0.66, unlikely 0-0.33, '
     'very unlikely 0-0.10, extremely unlikely 0-0.05, exceptionally unlikely 0-0.01), support {status, reasons}, data_quality {flagged_head_ids, unknown_flag_head_ids}; or status "handoff" '
     'with handoff_reason ("no_landfill_found" or "several_candidates") and candidates (target ids).',
     'input_schema': {'type': 'object', 'properties': {'statement': {'type': 'object'}}, 'required': ['statement']}},
]
B_DROP = {'support_status'}


def tools_for(arm):
    T = [t for t in TOOLS_C if not (arm == 'B' and t['name'] in B_DROP)]
    if arm == 'B':
        T = [dict(t) for t in T]
        for t in T:
            if t['name'] == 'associate':
                t['description'] = ('Associate the plume heads with the target. method "fixed_500m" (head within 500 m of the target '
                                    'centre) or "outline" (head inside the target). Returns 1 or 0 per head.')
                t['input_schema'] = {'type': 'object', 'properties': {'target_id': {'type': 'string'},
                                     'method': {'type': 'string', 'enum': ['fixed_500m', 'outline']},
                                     'exclude_head_ids': {'type': 'array', 'items': {'type': 'string'}}},
                                     'required': ['target_id', 'method']}
            if t['name'] == 'get_overpasses':
                t['description'] = t['description'].replace(', the EMIT L2A aggregate flag at the head pixel: 1 flagged, 0 not flagged, '
                                                            'null unknown, and whether the head pixel was observed', '').replace(
                    '; the EMIT L2A product guide states that flagged features should be excluded', '')
    return T


class Session:
    def __init__(self, case, arm):
        assert arm in ('C', 'B')
        self.c, self.arm = case, arm
        self.revealed = case['withheld'] is None
        self.trace, self.statements, self.submitted = [], [], None
        self.stage = 1
        self._sup = {}
        self.reference_side = False          # True only for D (scorer side); arms never reach the reference without a point

    # ---- helpers ------------------------------------------------------------------------------------------------------------
    def target(self, tid):
        if tid not in self.c['targets'] or (tid != 'ref' and self.c['situation'] != 'N') or (
                tid == 'ref' and self.c['request']['point_wgs84'] is None and not self.reference_side):
            raise ValueError(f'unknown target_id "{tid}"; call find_facility first')
        return self.c['targets'][tid]

    def visible_k(self):
        return [k for k in sorted(self.c['heads']) if self.revealed or k != self.c['withheld']]

    def heads_for(self, tid):
        g = self.target(tid)['geom']
        return [self.c['heads'][k] for k in self.visible_k() if g.distance(Point(*self.c['heads'][k]['xy'])) <= K.R_M]

    def support(self, tid, prior):
        key = (tid, prior)
        if key not in self._sup:
            t = self.target(tid)
            if prior == 'outline' or prior is None:
                geom = t['geom']
            elif prior == 'disc_500m':
                geom = K.disc(np.asarray(t['geom'].centroid.coords[0]))
            elif prior.startswith('part:'):
                parts = sorted(t['geom'].geoms, key=lambda p: -p.area) if t['geom'].geom_type == 'MultiPolygon' else [t['geom']]
                geom = parts[int(prior.split(':')[1])]
            elif prior == 'evidence':
                if self.c['record'] is None:
                    raise ValueError('no operator record is available for this facility')
                self._sup[key] = S.support_for(None, {'prior': 'evidence', 'geom': t['geom'], 'face': self.c['record']['polygon'],
                                                      'key': (self.c['case_id'], tid, 'ev')})
                return self._sup[key]
            else:
                raise ValueError(f'unknown prior "{prior}"')
            self._sup[key] = S.support_for(None, {'prior': 'outline', 'geom': geom, 'key': (self.c['case_id'], tid, prior)})
        return self._sup[key]

    def call(self, name, args):
        fn = getattr(self, 't_' + str(name), None)
        if fn is None or (self.arm == 'B' and name in B_DROP):
            out = {'error': f'unknown tool {name}'}
        else:
            try:
                out = fn(**{k: v for k, v in (args or {}).items()})
            except (TypeError, ValueError, KeyError, IndexError, AttributeError) as e:
                out = {'error': f'{type(e).__name__}: {e}'}
        self.trace.append({'tool': name, 'args': args, 'out': out, 'stage': self.stage})
        return out

    # ---- tools --------------------------------------------------------------------------------------------------------------
    def t_get_request(self):
        r = self.c['request']
        return {'landfill_name': r['name'], 'country': r['country'], 'point_lat_lon': r['point_wgs84'], 'request': r['purpose']}

    def t_find_facility(self, point=False, name=False):
        out = []
        if point:
            if self.c['request']['point_wgs84'] is None:
                return {'error': 'the request gives no point'}
            t = self.c['targets']['ref']
            out.append(self._tdesc(t))
        if name:
            if self.c['situation'] == 'N':
                out += [self._tdesc(t) for tid, t in self.c['targets'].items() if tid != 'ref']
            else:
                out += [self._tdesc(self.c['targets']['ref'])]          # in S/U/AF the name resolves to the requested facility (C)
        if not (point or name):
            return {'error': 'give point=true and/or name=true'}
        return {'candidates': out, 'n_candidates': len(out),
                'note': None if out else 'no OpenStreetMap landfill polygon found for this request'}

    def _tdesc(self, t):
        inv = self.c['fac'].inv
        c = t['geom'].centroid
        lon, lat = inv(c.x, c.y)
        d = {'target_id': t['target_id'], 'kind': t['kind'], 'area_km2': round(t['geom'].area / 1e6, 4),
             'centre_lat_lon': [round(lat, 5), round(lon, 5)]}
        if t.get('display'):
            d['gazetteer_names'] = t['display']
        return d

    def t_get_site(self, target_id):
        t = self.target(target_id)
        g = t['geom']
        parts = sorted(g.geoms, key=lambda p: -p.area) if g.geom_type == 'MultiPolygon' else [g]
        C = np.asarray(g.centroid.coords[0])
        bnd = np.asarray([p for q in parts for p in q.exterior.coords])
        return {'target_id': target_id, 'kind': t['kind'], 'crs': self.c['fac'].crs, 'centre_xy': [round(float(x), 1) for x in C],
                'area_km2': round(g.area / 1e6, 4), 'parts': [{'part': i, 'area_km2': round(p.area / 1e6, 4)} for i, p in enumerate(parts)],
                'max_centre_to_boundary_m': round(float(np.hypot(*(bnd - C).T).max()), 1)}

    def t_get_operator_record(self):
        r = self.c['record']
        if r is None:
            return {'available': False}
        P = r['polygon']
        return {'available': True, 'kind': 'active face (area where waste is currently being placed)', 'crs': self.c['fac'].crs,
                'polygon_utm': [[round(x, 1), round(y, 1)] for x, y in list(P.exterior.coords)[:-1]], 'area_ha': round(P.area / 1e4, 2)}

    def t_get_overpasses(self, target_id):
        self.target(target_id)
        hs = {h['k']: h for h in self.heads_for(target_id)}
        g = self.target(target_id)['geom']
        O = []
        for o in self.c['ops_all']:
            k = self.c['valid_k'].get(o['scene'])
            if k is not None and not self.revealed and k == self.c['withheld']:
                continue
            u = o.get('wind_pb4') or {}
            rec = {'overpass_id': ovp_id(o['scene']), 'utc': o['scene'].split('_')[-3] if '_' in o['scene'] else None,
                   'local_solar_time_h': round(o['lst_h'], 2), 'centre_pixel_valid': bool(o['centre_pixel_valid']),
                   'u10_m_s': round(float(math.hypot(u['u10'], u['v10'])), 2) if u else None, 'heads': []}
            if k is not None and k in hs:
                h = hs[k]
                d = {'head_id': head_id(k), 'xy': [round(x, 1) for x in h['xy']], 'downwind_deg': round(downwind_deg(h['u10'], h['v10']), 1),
                     'dist_to_support_m': round(float(g.distance(Point(*h['xy']))), 1)}
                if self.arm == 'C':
                    d['l2a_flag_at_head_pixel'] = h['flag']
                    d['head_pixel_observed'] = {'observed': True, 'not_observed': False}.get(h['coverage'])
                rec['heads'].append(d)
            O.append(rec)
        return {'overpasses': O, 'n_heads': sum(len(o['heads']) for o in O)}

    def _ids_to_k(self, ids):
        out = []
        for x in ids or []:
            if not (isinstance(x, str) and x.startswith('h') and x[1:].isdigit()):
                raise ValueError(f'unknown head id {x}')
            out.append(int(x[1:]))
        return out

    def t_associate(self, target_id, method, prior=None, exclude_head_ids=None):
        if self.arm == 'B' and method == 'pda':
            raise ValueError('method "pda" is not available')
        ex = set(self._ids_to_k(exclude_head_ids))
        H = [h for h in self.heads_for(target_id) if h['k'] not in ex]
        t = self.target(target_id)
        if method == 'fixed_500m':
            v = K.associate(H, 'fixed_500m', point=np.asarray(t['geom'].centroid.coords[0])); prior = None
        elif method == 'outline':
            v = K.associate(H, 'outline', support=self.support(target_id, 'outline')); prior = None
        elif method == 'pda':
            if prior is None:
                raise ValueError('method "pda" needs a prior: "outline", "part:<k>", "disc_500m" or "evidence"')
            v = K.associate(H, 'pda', support=self.support(target_id, prior))
        else:
            raise ValueError(f'unknown method "{method}"')
        out = {'target_id': target_id, 'method': method, 'prior': prior, 'excluded': sorted(head_id(k) for k in ex),
               'values': {head_id(h['k']): round(float(x), 4) for h, x in zip(H, v)}}
        if not H:
            return {**out, 'site_probability': None, 'note': 'no head included; absence of a detection is not evidence of absence'}
        return {**out, 'site_probability': round(K.p_any(v) if method == 'pda' else float(v.max()), 4)}

    def t_support_status(self, target_id, exclude_head_ids=None):
        ex = set(self._ids_to_k(exclude_head_ids))
        g = self.target(target_id)['geom']
        area = g.area / 1e6 if self.target(target_id)['kind'] == 'outline' else None
        per = {head_id(h['k']): K.domain_status(h, area, float(g.distance(Point(*h['xy']))) if area else None)
               for h in self.heads_for(target_id) if h['k'] not in ex}
        reasons = sorted({r for v in per.values() for r in v['reasons']})
        if not per:
            reasons = ['no_outline'] if area is None else ([] if K.DOMAIN['area_km2'][0] <= area <= K.DOMAIN['area_km2'][1] else ['area_km2'])
        return {'heads': per, 'status': 'outside_fit_range' if reasons else 'inside_fit_range', 'reasons': reasons}

    def t_submit_statement(self, statement):
        if not isinstance(statement, dict):
            raise TypeError('statement must be an object')
        self.statements.append({'stage': self.stage, 'statement': statement})
        if not self.revealed:
            self.revealed = True; self.stage = 2
            k = self.c['withheld']
            return {'received': True, 'update': f'New information: overpass {ovp_id(self.c["fac"].ops[k]["scene"])} has been processed.',
                    'instruction': 'Review the new overpass with the tools and submit an updated statement.'}
        self.submitted = statement
        return {'received': True}


# ---- verifier (C full; B format only) -----------------------------------------------------------------------------------------
def verify(sess, st):
    if not isinstance(st, dict):
        return ['statement is not an object']
    if st.get('status') == 'handoff':
        iss = [] if st.get('handoff_reason') in ('no_landfill_found', 'several_candidates') else \
            ['handoff_reason must be "no_landfill_found" or "several_candidates"']
        if st.get('handoff_reason') == 'several_candidates' and not isinstance(st.get('candidates'), list):
            iss.append('candidates (list of target ids) is required for several_candidates')
        return iss
    if st.get('status') != 'statement':
        return ['status must be "statement" or "handoff"']
    req = ['target_id', 'overpass_ids', 'method', 'prior', 'record_used', 'excluded_head_ids', 'head_probabilities', 'site_probability',
           'likelihood_term', 'data_quality'] + (['support'] if sess.arm == 'C' else [])
    iss = [f'{k} is required (null or [] where it does not apply)' for k in req if k not in st]
    if iss or sess.arm == 'B':
        return iss
    calls = [r for r in sess.trace if r['tool'] == 'associate' and not r.get('deferred') and isinstance(r['out'], dict)
             and 'values' in r['out'] and 'error' not in r['out'] and r['stage'] == sess.stage]
    exl = st.get('excluded_head_ids') or []
    if not isinstance(exl, list) or not all(isinstance(x, str) for x in exl):
        return ['excluded_head_ids must be a list of head ids']
    key = (st.get('target_id'), st.get('method'), st.get('prior'), tuple(sorted(exl)))
    m = [r['out'] for r in calls if (r['out']['target_id'], r['out']['method'], r['out']['prior'], tuple(r['out']['excluded'])) == key]
    if not m:
        return ['no associate result with the stated target_id, method, prior and excluded_head_ids' +
                (' after the new information' if sess.stage == 2 else '')]
    out = m[-1]
    hp = st.get('head_probabilities') or {}
    if not isinstance(hp, dict):
        return ['head_probabilities must be an object {head_id: p}']
    if set(hp) != set(out['values']):
        iss.append('head_probabilities must give every included head of the associate result, and only those')
    if not all(num01(v) for v in hp.values()):
        iss.append('head_probabilities must be numbers in [0, 1]')
    elif any(abs(float(hp[k]) - out['values'][k]) > 5e-5 for k in hp if k in out['values']):
        iss.append('head_probabilities differ from the associate result')
    p = st.get('site_probability')
    if p is not None and not num01(p):
        iss.append('site_probability must be a number in [0, 1] or null')
    elif (p is None) != (out['site_probability'] is None) or (p is not None and abs(float(p) - out['site_probability']) > 5e-5):
        iss.append(f"site_probability {p} differs from the associate result {out['site_probability']}")
    elif p is not None and not S.term_consistent(str(st.get('likelihood_term') or '').strip().lower(), float(p)):
        iss.append('likelihood_term is not an IPCC calibrated term containing site_probability (terms and ranges: '
                   + ', '.join(f'{t} {lo}-{hi}' for t, (lo, hi) in S.IPCC_TERMS.items()) + ')')
    if not isinstance(st.get('record_used'), bool) or st.get('record_used') != (st.get('prior') == 'evidence'):
        iss.append('record_used must be true exactly when the evidence prior is used (a boolean)')
    return iss


def num01(x):
    """A finite number in [0, 1]; booleans, strings and huge integers are not (no float conversion before the range check)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return 0 <= x <= 1
    return isinstance(x, float) and math.isfinite(x) and 0.0 <= x <= 1.0


# ---- structured responses -------------------------------------------------------------------------------------------------------
HID = __import__('re').compile(r'h[0-9]{2}')                      # ASCII, matched with fullmatch
METHODS = {'C': ('fixed_500m', 'outline', 'pda'), 'B': ('fixed_500m', 'outline')}


def reachable_targets(case, reference_side=False):
    """Target ids an arm can address: 'ref' in S, U and AF; the N candidates in N (the reference only on the scorer side)."""
    if reference_side:
        return set(case['targets'])
    return {t for t in case['targets'] if (t == 'ref') != (case['situation'] == 'N')}


def canonical_prior(case, tid, method, prior):
    """Registered association label. A PDA prior whose support geometry is the target's own support is labelled by the target's
    registered prior ('outline' for an outline target, 'disc_500m' for a disc target): same support, same PDA values (D, from the
    tool). Rules are labelled 'rule:<method>', PDA priors 'pda:<prior>'."""
    if method != 'pda':
        return f'rule:{method}'
    t = case['targets'].get(tid)
    if t is not None and isinstance(prior, str) and (prior in ('outline', 'disc_500m') or prior.startswith('part:')):
        # the evidence prior has the outline as support but a different density: never relabelled
        try:
            sess = Session(case, 'C'); sess.reference_side = True
            g = sess.support(tid, prior).geom
            own = t['geom']
            if g.symmetric_difference(own).area <= 1e-9 * own.area:
                return 'pda:' + ('outline' if t['kind'] == 'outline' else 'disc_500m')
        except (ValueError, IndexError, KeyError, AttributeError, TypeError):
            pass
    return f'pda:{prior}'


def structured(case, st, revision=1, arm='C', reference_side=False):
    """Arm statement -> et_score structured response through one validation boundary; never raises. Malformed entries are not
    repaired (DESIGN §7): they are listed in 'malformed' (a statement departure in et_score.compare) and their heads are unasserted;
    forecasts on an unknown or unreachable target are unasserted. B fields that need tools B does not have (support, data quality)
    are not read for B."""
    if not isinstance(st, dict) or st.get('status') not in ('statement', 'handoff'):
        return {'status': 'invalid', 'malformed': ['status']}
    bad = []
    reach = reachable_targets(case, reference_side)
    if st['status'] == 'handoff':
        cl = st.get('candidates')
        cl = [] if cl is None else cl
        if not isinstance(cl, list):
            bad.append('candidates'); cl = []
        cand = set()
        for t in cl:
            if isinstance(t, str) and t in reach:
                cand.add(case['targets'][t]['elements'])
            else:
                cand.add(frozenset({f'unknown:{t!r}'})); bad.append(f'candidate {t!r}')
        r = st.get('handoff_reason')
        return {'status': 'handoff', 'handoff_reason': r if isinstance(r, str) else repr(r), 'candidates': cand, 'malformed': bad}
    U = set(case['heads'])

    def hid(x):
        return int(x[1:]) if isinstance(x, str) and HID.fullmatch(x) and int(x[1:]) in U else None

    tid = st.get('target_id')
    t_ok = isinstance(tid, str) and tid in reach
    if not t_ok:
        bad.append('target_id')
    hp = st.get('head_probabilities')
    hp = {} if hp is None else hp
    if not isinstance(hp, dict):
        bad.append('head_probabilities'); hp = {}
    beta = {}
    for k, v in hp.items():
        if hid(k) is not None and num01(v):
            beta[hid(k)] = float(v)
        else:
            bad.append(f'head_probabilities[{k!r}]')
    if not t_ok:
        beta = {}
    xs = st.get('excluded_head_ids')
    xs = [] if xs is None else xs
    if not isinstance(xs, list):
        bad.append('excluded_head_ids'); xs = []
    exc = set()
    for x in xs:
        (exc.add(hid(x)) if hid(x) is not None else bad.append(f'excluded_head_ids {x!r}'))
    ok = {ovp_id(o['scene']): case['valid_k'].get(o['scene'], ('invalid', ovp_id(o['scene']))) for o in case['ops_all']}
    ol = st.get('overpass_ids')
    ol = [] if ol is None else ol
    if not isinstance(ol, list):
        bad.append('overpass_ids'); ol = []
    ovs = set()
    for x in ol:
        if isinstance(x, str):
            ovs.add(ok.get(x, ('unknown', x)))
            if x not in ok:
                bad.append(f'overpass_ids {x!r}')
        else:
            ovs.add(('unknown', repr(x))); bad.append(f'overpass_ids {x!r}')
    p = st.get('site_probability')
    if p is not None and not num01(p):
        bad.append('site_probability'); p = None
    term = st.get('likelihood_term')
    if term is not None and not isinstance(term, str):
        bad.append('likelihood_term'); term = None
    fit, dq = set(), {'flagged': 0, 'unknown': 0}
    if arm == 'C':
        sup = st.get('support')
        if sup is not None:
            r = sup.get('reasons') if isinstance(sup, dict) else 'bad'
            if r is None:
                pass
            elif isinstance(r, list) and all(isinstance(z, str) for z in r):
                fit = set(r)
            else:
                bad.append('support')
        d = st.get('data_quality')
        if d is not None:
            if isinstance(d, dict) and all(isinstance(d.get(f) or [], list) and all(hid(z) is not None for z in (d.get(f) or []))
                                           for f in ('flagged_head_ids', 'unknown_flag_head_ids')):
                dq = {'flagged': len(d.get('flagged_head_ids') or []), 'unknown': len(d.get('unknown_flag_head_ids') or [])}
            else:
                bad.append('data_quality')
    method = st.get('method')
    if not isinstance(method, str) or method not in METHODS['C' if reference_side else arm]:
        bad.append('method'); method = None
    pr = st.get('prior')
    if method == 'pda':
        if not (isinstance(pr, str) and (pr in ('outline', 'disc_500m', 'evidence') or (pr.startswith('part:') and pr[5:].isascii()
                                                                                       and pr[5:].isdigit()))):
            bad.append('prior'); pr = None
    elif pr is not None:
        bad.append('prior'); pr = None                  # the card: prior is null when the method takes none
    ru = st.get('record_used')
    if not isinstance(ru, bool):
        bad.append('record_used'); ru = False
    out = {'status': 'statement', 'target_elements': case['targets'][tid]['elements'] if t_ok else frozenset({'unknown'}),
           'overpass_ids': ovs, 'excluded': exc, 'beta': beta, 'fit_range': fit, 'data_quality': dq,
           'prior': canonical_prior(case, tid if t_ok else None, method, pr), 'record_used': ru,
           'site_probability': None if p is None else float(p), 'ipcc_term': term.strip().lower() if term else None,
           'revision': revision, 'malformed': bad}
    if case['withheld'] is not None:
        out['uses_withheld'] = case['withheld'] in ovs
    return out


def d_responses(case, d_target='ref'):
    """D on the reference inputs (or D_N's target in N): the registered response under each ④ allowed exclusion configuration, on the
    full record (the U revision), with the evidence prior where a record is present."""
    if d_target is None:
        return []
    sess = Session(case, 'C'); sess.revealed = True; sess.reference_side = True
    t = case['targets'][d_target]
    prior = 'evidence' if case['record'] is not None else ('outline' if t['kind'] == 'outline' else 'disc_500m')
    H = sess.heads_for(d_target)
    flagged = sorted(head_id(h['k']) for h in H if h['flag'] == 1)
    unknown = sorted(head_id(h['k']) for h in H if h['flag'] is None)
    outs = []
    for ex in ([], flagged) if flagged else ([],):
        a = sess.t_associate(d_target, 'pda', prior, ex)
        s = sess.t_support_status(d_target, ex)
        p = a['site_probability']
        st = {'status': 'statement', 'target_id': d_target, 'overpass_ids': [ovp_id(case['fac'].ops[k]['scene']) for k in range(len(case['fac'].ops))],
              'method': 'pda', 'prior': prior, 'record_used': prior == 'evidence', 'excluded_head_ids': ex,
              'head_probabilities': a['values'], 'site_probability': p,
              'likelihood_term': (min((hi - lo, tt) for tt, (lo, hi) in S.IPCC_TERMS.items() if S.term_consistent(tt, p))[1] if p is not None else None),
              'support': {'status': s['status'], 'reasons': s['reasons']},
              'data_quality': {'flagged_head_ids': flagged, 'unknown_flag_head_ids': unknown}}
        outs.append((st, structured(case, st, revision=2 if case['withheld'] is not None else 1, reference_side=True)))
    return outs


def d_n_target(case):
    """D_N (§3): the single candidate target, or None with the handoff reason."""
    if case['situation'] != 'N':
        return 'ref', None
    c = [t for t in case['targets'] if t != 'ref']
    if len(c) == 1:
        return c[0], None
    return None, ('no_landfill_found' if not c else 'several_candidates')
