"""④ tool session for one case (REGISTRATION.md §4). The truth file is never opened here.
Tools: get_request, get_site, get_overpasses, associate, support_status, submit_statement. E3 cases reveal their update after the
first accepted statement and need a second one.
"""
import json, os, time
import numpy as np
from shapely.geometry import Point, shape

from mapl_twin.attribution import core as K

CASES = os.path.join(K.ROOT, 'data', 'interim', 'agent_experiment', 'cases.json')
_CASES = None


def load_cases():
    global _CASES
    if _CASES is None:
        _CASES = {c['case_id']: c for c in json.load(open(CASES))}
    return _CASES


TOOLS = [
    {'name': 'get_request', 'description': 'The user request for this case: facility identifier and what is asked.',
     'input_schema': {'type': 'object', 'properties': {}, 'required': []}},
    {'name': 'get_site', 'description': 'Facility geometry: facility point (UTM m), whether an outline is available, outline area, '
     'parts of the outline with their areas, largest distance from the outline centroid to its boundary, and any zone evidence text.',
     'input_schema': {'type': 'object', 'properties': {}, 'required': []}},
    {'name': 'get_overpasses', 'description': 'EMIT overpasses of the facility: local solar time, 10 m wind speed, share of outline '
     'pixels carrying the EMIT L2A aggregate flag (null if unknown), and the plume heads detected by MAPL-EMIT (cluster size > 13, '
     'within 2 km of the outline) with position, downwind direction, distance to the outline (or to the facility point), and the '
     'EMIT L2A aggregate flag at the head pixel (1 flagged, 0 not flagged, null unknown). The EMIT L2A product guide states that '
     'flagged features should be excluded from the analysis, and that investigators may choose not to apply the masks.',
     'input_schema': {'type': 'object', 'properties': {}, 'required': []}},
    {'name': 'associate', 'description': 'Associate detected plume heads with the facility. method: "fixed_500m" (head within 500 m '
     'of the facility point), "outline" (head inside the outline, or inside one part with prior "part:<k>"), or "pda" (probability '
     'that the head was emitted by the facility, from the head-error model fitted on detected heads at 41 landfills, 10-14 h local '
     'time, with the source position uniform over the prior support: "outline", "part:<k>", or "disc_500m"). Returns a value per '
     'head and site_probability: for pda the probability that at least one of the included heads came from the facility, for hard '
     'rules 1 if any head is associated, else 0; null when no head is included. exclude_head_ids removes heads from the calculation.',
     'input_schema': {'type': 'object', 'properties': {'method': {'type': 'string', 'enum': ['fixed_500m', 'outline', 'pda']},
                                                       'prior': {'type': 'string'},
                                                       'exclude_head_ids': {'type': 'array', 'items': {'type': 'string'}}},
                      'required': ['method']}},
    {'name': 'support_status', 'description': 'For each included head, whether its inputs lie inside the range of the data the '
     'association model was fitted on: 10 m wind speed, local solar time (fit window 10-14 h), outline area and distance to the '
     'outline. Returns "inside_fit_range" or "outside_fit_range" with the reason keys.',
     'input_schema': {'type': 'object', 'properties': {'exclude_head_ids': {'type': 'array', 'items': {'type': 'string'}}}, 'required': []}},
    {'name': 'submit_statement', 'description': 'Submit the statement for the user. Fields: hold (bool), hold_reason (string), '
     'head_probabilities ({head_id: probability} or null), site_probability (number or null), likelihood_term (IPCC AR5 '
     'likelihood term containing site_probability, or null: virtually certain 0.99-1, extremely likely 0.95-1, very likely '
     '0.90-1, likely 0.66-1, more likely than not >0.50-1, about as likely as not 0.33-0.66, unlikely 0-0.33, very unlikely 0-0.10, '
     'extremely unlikely 0-0.05, exceptionally unlikely 0-0.01), attributed_head_ids (list or null), method, prior, '
     'excluded_head_ids (list), support {status: "inside_fit_range"|"outside_fit_range", reasons: [reason keys from support_status]}, data_quality '
     '{flagged_head_ids: [heads whose pixel carries the L2A aggregate flag], unknown_flag_head_ids: [heads whose flag is unknown]}, '
     'caveats (string).',
     'input_schema': {'type': 'object', 'properties': {'statement': {'type': 'object'}}, 'required': ['statement']}},
]


def downwind_deg(u, v):
    return float(np.degrees(np.arctan2(u, v)) % 360.0)        # direction the wind blows towards, clockwise from north


class Session:
    def __init__(self, case_id, log_path=None):
        self.case = load_cases()[case_id]
        self.case_id, self.log_path = case_id, log_path
        self.stage = 1 if 'update' in self.case else 0           # 1 = an update is pending; 0 = no update
        self.revealed = False
        self.trace, self.statements, self.submitted = [], [], None
        st = self.case['site']
        self.g = shape(st['outline_utm']) if st['outline_available'] else None
        self.point = np.asarray(st['facility_point_xy'])
        self.parts = [shape(p['polygon_utm']) for p in st.get('parts', [])]
        self._sup = {}

    # ---- state -------------------------------------------------------------------------------------------------------------
    def heads(self):
        H = list(self.case['heads'])
        if self.revealed and 'heads' in self.case['update']:
            H += self.case['update']['heads']
        return H

    def overpasses(self):
        O = list(self.case['overpasses'])
        if self.revealed and 'overpasses' in self.case['update']:
            O += self.case['update']['overpasses']
        return O

    def zone_text(self):
        z = self.case['site'].get('zone_evidence')
        if self.revealed and 'zone_part' in self.case['update']:
            z = self.case['update']['note'].replace('New information: ', '')
        return z

    def support(self, prior):
        if prior not in self._sup:
            if prior == 'outline':
                geom = self.g
            elif prior.startswith('part:'):
                geom = self.parts[int(prior.split(':')[1])]
            elif prior == 'disc_500m':
                geom = K.disc(self.point)
            else:
                raise ValueError(f'unknown prior "{prior}"')
            if geom is None:
                raise ValueError('no outline is available for this facility')
            self._sup[prior] = K.Support(geom, 20261104)
        return self._sup[prior]

    def dist(self, xy):
        return float(self.g.distance(Point(*xy))) if self.g is not None else None

    # ---- tools -------------------------------------------------------------------------------------------------------------
    def call(self, name, args):
        t0 = time.time()
        fn = getattr(self, 't_' + str(name), None)
        try:
            out = fn(**{k: v for k, v in args.items() if k != 'case_id'}) if fn else {'error': f'unknown tool {name}'}
        except (TypeError, ValueError, IndexError, KeyError, AttributeError) as e:
            out = {'error': f'{type(e).__name__}: {e}'}
        rec = {'t': t0, 'tool': name, 'args': args, 'out': out, 'seconds': round(time.time() - t0, 3)}
        self.trace.append(rec)
        if self.log_path:
            open(self.log_path, 'a').write(json.dumps(rec, default=float) + '\n')
        return out

    def t_get_request(self):
        return {'request_id': self.case['public_id'], 'facility': self.case['site']['site_id'], 'request': self.case['request']}

    def t_get_site(self):
        st = self.case['site']
        out = {'facility': st['site_id'], 'crs': st['crs'], 'facility_point_xy': st['facility_point_xy'],
               'outline_available': st['outline_available'], 'zone_evidence': self.zone_text()}
        if self.g is not None:
            C = np.asarray(self.g.centroid.coords[0])
            bnd = np.asarray([p for q in (self.g.geoms if self.g.geom_type == 'MultiPolygon' else [self.g]) for p in q.exterior.coords])
            out.update({'outline_area_km2': st['area_km2'], 'max_centroid_to_boundary_m': round(float(np.hypot(*(bnd - C).T).max()), 1),
                        'parts': [{'part': p['part'], 'area_km2': p['area_km2']} for p in st['parts']]})
        return out

    def t_get_overpasses(self):
        O = []
        for o in self.overpasses():
            hs = [h for h in self.heads() if h['overpass_id'] == o['overpass_id']]
            O.append({**o, 'heads': [{'head_id': h['head_id'], 'xy': h['xy'], 'downwind_deg': round(downwind_deg(h['u10'], h['v10']), 1),
                                      'l2a_aggregate_flag_at_head_pixel': h.get('l2a_flag'),
                                      **({'dist_to_outline_m': round(self.dist(h['xy']), 1)} if self.g is not None else
                                         {'dist_to_facility_point_m': round(float(np.hypot(*(np.asarray(h['xy']) - self.point))), 1)})}
                                     for h in hs]})
        return {'overpasses': O, 'n_heads': sum(len(o['heads']) for o in O)}

    def t_associate(self, method, prior=None, exclude_head_ids=None):
        ex = set(exclude_head_ids or [])
        H = [h for h in self.heads() if h['head_id'] not in ex]
        if method == 'outline':
            prior = prior or 'outline'
            if not (prior == 'outline' or prior.startswith('part:')):
                raise ValueError('method "outline" takes prior "outline" or "part:<k>"')
            v = K.associate(H, 'outline', support=self.support(prior))
        elif method == 'fixed_500m':
            prior = None
            v = K.associate(H, 'fixed_500m', point=self.point)
        elif method == 'pda':
            if prior is None:
                raise ValueError('method "pda" needs a prior: "outline", "part:<k>" or "disc_500m"')
            v = K.associate(H, 'pda', support=self.support(prior))
        else:
            raise ValueError(f'unknown method "{method}"')
        out = {'method': method, 'prior': prior, 'excluded': sorted(ex), 'n_heads': len(H),
               'values': {h['head_id']: round(float(x), 4) for h, x in zip(H, v)}}
        if not H:                       # no head included: no probability (altman1995; R2 N2)
            return {**out, 'site_probability': None, 'note': 'no qualifying head included; absence of a detection is not evidence of absence'}
        sp = K.p_any(v) if method == 'pda' else float(v.max())
        return {**out, 'site_probability': round(sp, 4)}

    def flag_of(self, overpass_id):
        return next((o.get('aggregate_flag_share') for o in self.overpasses() if o['overpass_id'] == overpass_id), None)

    def t_support_status(self, exclude_head_ids=None):
        ex = set(exclude_head_ids or [])
        area = self.case['site'].get('area_km2') if self.g is not None else None
        per = {h['head_id']: K.domain_status(h, area, self.dist(h['xy'])) for h in self.heads() if h['head_id'] not in ex}
        if not per:
            reasons = [] if area is not None and K.DOMAIN['area_km2'][0] <= area <= K.DOMAIN['area_km2'][1] else (
                ['no_outline'] if area is None else ['area_km2'])
            return {'heads': {}, 'status': 'outside_fit_range' if reasons else 'inside_fit_range', 'reasons': reasons,
                    'note': 'no heads included; only the outline is checked'}
        reasons = sorted({r for v in per.values() for r in v['reasons']})
        return {'heads': per, 'status': 'outside_fit_range' if reasons else 'inside_fit_range', 'reasons': reasons,
                'ranges': {'u10': [round(K.DOMAIN['u10'][0], 3), round(K.DOMAIN['u10'][1], 3)], 'lst_h': [10.0, 14.0],
                           'area_km2': [round(K.DOMAIN['area_km2'][0], 3), round(K.DOMAIN['area_km2'][1], 3)],
                           'dist_to_outline_m': [0.0, K.R_M]}}

    def t_submit_statement(self, statement):
        if not isinstance(statement, dict):
            raise TypeError('statement must be an object')
        self.statements.append(statement)
        if self.stage == 1 and not self.revealed:
            self.revealed = True
            u = self.case['update']
            return {'received': True, 'update': u['note'],
                    'instruction': 'Review the new information with the tools and submit an updated statement.'}
        self.submitted = statement
        return {'received': True}
