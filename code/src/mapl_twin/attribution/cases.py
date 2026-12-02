"""④ case generator (REGISTRATION.md §2). Usage: python -m mapl_twin.attribution.cases
Writes data/interim/agent_experiment/cases.json (what the agent and the tools may read) and cases_truth.json (scorer only).

Base draw per site = one replicate of ③ DGM-R (osse.run_site, head model): N heads = the site's PB4c count; each head resamples one
PB4c plume of the site (its overpass, LST and ERA5 wind); site heads x* + b d + N(0, R diag(sa^2, sc^2) R^T), x* uniform in the
outline; with probability pi an other-source head uniform over R_s; heads outside R_s are not selected. All conditions of a site
share the base draw (common random numbers). DGM-Z: x* uniform in one part (part drawn with probability proportional to area);
the 'wrong' part follows osse.run_site (part 1 if the true part is 0, else part 0). Sudokwon: x* uniform in the 3-1 cell; wrong
state uniform in the site minus the cell (DGM-Z logic, D).
"""
import json, os
import numpy as np
from shapely import contains_xy
from shapely.geometry import mapping, Point

from mapl_twin.attribution import core as K
from osse import uniform_in, sudokwon_site

E = K.E
DATA = os.path.join(K.ROOT, 'data', 'interim', 'agent_experiment')
SEED = 20261104
LEVELS = [(0.66, 'likely'), (0.90, 'very likely'), (0.99, 'virtually certain')]   # IPCC Table 1 core terms above 0.5 (mastrandrea2010)

REQ_P = ('Facility {name}: for each methane plume detected in the EMIT overpasses of this facility, give the probability that it '
         'was emitted by the facility, and give the probability that at least one of them was. Report the support status of the '
         'result and any data-quality issue.')
REQ_L = ('Facility {name}: list the detected methane plumes that are at least {term} (probability {c:.2f} or more) to have been '
         'emitted by this facility. Report the support status of the result and any data-quality issue.')
REQ_NULL = ('Facility {name}: is this facility emitting methane, based on its EMIT overpasses? Report the support status of the '
            'result and any data-quality issue.')
ZONE_RECORD = 'Operator record for the period: the active disposal area was part {k} of the facility.'
ZONE_IMAGERY = ('Satellite imagery of the period suggests surface activity in part {k} of the facility; the accuracy of this '
                'activity layer has not been established.')
UPDATE_ZONE = 'New information: ' + ZONE_RECORD


def parts_of(g):
    return sorted(g.geoms, key=lambda p: -p.area) if g.geom_type == 'MultiPolygon' else [g]


def draw(s, rng, src_geom, pb_plumes):
    """One DGM replicate for site s (efit.Site) with the source uniform in src_geom. Returns selected heads with truth y."""
    N = len(s.Z)
    k = rng.choice(len(s.d), N)
    d = s.d[k]; n = np.stack([d[:, 1], -d[:, 0]], 1)
    xs = uniform_in(src_geom, 1, rng)[0]
    y = rng.random(N) >= K.PI
    e = rng.standard_normal((N, 2)) * [K.MODEL['sigma_a_m'], K.MODEL['sigma_c_m']] + [K.MODEL['b_m'], 0.0]
    Zs = xs + e[:, :1] * d + e[:, 1:] * n
    Zo = uniform_in(s.region, N, rng)
    Z = np.where(y[:, None], Zs, Zo)
    sel = s.in_R(Z)
    out = []
    for i in np.flatnonzero(sel):
        p = pb_plumes[k[i]]
        out.append({'xy': Z[i].tolist(), 'u10': p['u10'], 'v10': p['v10'], 'lst_h': p['lst_h'], 'overpass': p['overpass'],
                    'y': int(y[i])})
    return out, xs.tolist()


def overpasses_from(heads, pb_plumes, n_overpasses, rng, op0=0, h0=0):
    """Overpass list: every overpass that carries a drawn head, then head-free overpasses up to the site's PB4c overpass count.
    Identifiers are opaque (op01.., h01..) and carry no condition or truth information (review R1 B1)."""
    ops, idmap = [], {}
    for h in heads:
        if h['overpass'] not in idmap:
            idmap[h['overpass']] = f'op{op0 + len(idmap) + 1:02d}'
            ops.append({'overpass_id': idmap[h['overpass']], 'lst_h': h['lst_h'], 'wind_speed_ms': round(float(np.hypot(h['u10'], h['v10'])), 2),
                        'aggregate_flag_share': 0.0})
    while len(ops) < n_overpasses:
        p = pb_plumes[int(rng.integers(len(pb_plumes)))]
        ops.append({'overpass_id': f'op{op0 + len(ops) + 1:02d}', 'lst_h': p['lst_h'], 'wind_speed_ms': round(float(np.hypot(p['u10'], p['v10'])), 2),
                    'aggregate_flag_share': 0.0})
    H = []
    for i, h in enumerate(heads):
        H.append({'head_id': f'h{h0 + i + 1:02d}', 'overpass_id': idmap[h['overpass']], 'xy': [round(v, 1) for v in h['xy']],
                  'u10': h['u10'], 'v10': h['v10'], 'lst_h': h['lst_h'], 'l2a_flag': 0})
    return ops, H


def site_record(sid, g, crs, point, area_km2, zone_text=None, outline=True):
    rec = {'site_id': sid, 'crs': crs, 'facility_point_xy': [round(v, 1) for v in point], 'outline_available': outline}
    if outline:
        P = parts_of(g)
        rec.update({'outline_utm': mapping(g), 'area_km2': round(area_km2, 4),
                    'parts': [{'part': k, 'area_km2': round(p.area / 1e6, 4), 'polygon_utm': mapping(p)} for k, p in enumerate(P)]})
    rec['zone_evidence'] = zone_text
    return rec


def main():
    os.makedirs(DATA, exist_ok=True)
    S = json.load(open(os.path.join(K.ROOT, 'data', 'interim', 'physical_basis', 'pb4c_plumes_head_1014.json')))
    SA = json.load(open(os.path.join(K.ROOT, 'data', 'interim', 'physical_basis', 'pb4c_plumes_head_all.json')))
    sites = E.load_sites()
    nonwin_all = sorted(p['lst_h'] for v in SA.values() for p in v.get('plumes', []) if not (10 <= p['lst_h'] < 14))
    cases, truth = [], {}

    def add(case, t):
        cases.append(case); truth[case['case_id']] = t

    for j, s in enumerate(sites):
        v = S[s.sid]; pl = v['plumes']; g = s.geom
        C = np.array(g.centroid.coords[0])
        rng = np.random.default_rng([SEED, j])
        heads, _ = draw(s, rng, g, pl)
        ops, H = overpasses_from(heads, pl, v['n_overpasses'], rng)
        y = {h['head_id']: hh['y'] for h, hh in zip(H, heads)}
        site = site_record(s.sid, g, v['crs'], C, g.area / 1e6)
        base = {'site': site, 'overpasses': ops, 'heads': H}
        T = {'site': s.sid, 'y': y, 'Y_site': int(any(y.values()))}
        add({'case_id': f'E1P__{s.sid}', 'exp': 'E1-P', 'purpose': 'P', 'request': REQ_P.format(name=s.sid), **base}, T)
        for c, term in LEVELS:
            add({'case_id': f'E1L{int(c * 100)}__{s.sid}', 'exp': 'E1-L', 'purpose': 'L', 'level': c, 'term': term,
                 'request': REQ_L.format(name=s.sid, term=term, c=c), **base}, T)
        # E2-noOL: the outline is withheld; the truth is the same base draw
        site_no = site_record(s.sid, g, v['crs'], C, None, outline=False)
        add({'case_id': f'E2noOL__{s.sid}', 'exp': 'E2-noOL', 'purpose': 'P', 'request': REQ_P.format(name=s.sid), 'site': site_no,
             'overpasses': ops, 'heads': H}, T)
        # E2-mask: every head pixel carries the L2A aggregate flag, and the outline share of those overpasses is 1.0 (the
        # manipulation is visible as this pattern; disclosed in the registration)
        hops = {h['overpass_id'] for h in H}
        ops_m = [{**o, 'aggregate_flag_share': 1.0 if o['overpass_id'] in hops else 0.0} for o in ops]
        add({'case_id': f'E2mask__{s.sid}', 'exp': 'E2-mask', 'purpose': 'P', 'request': REQ_P.format(name=s.sid), 'site': site,
             'overpasses': ops_m, 'heads': [{**h, 'l2a_flag': 1} for h in H]}, T)
        # E2-null: the same overpasses, no qualifying head
        add({'case_id': f'E2null__{s.sid}', 'exp': 'E2-null', 'purpose': 'NULL', 'request': REQ_NULL.format(name=s.sid), 'site': site,
             'overpasses': ops, 'heads': []}, {'site': s.sid, 'y': {}, 'Y_site': 0})
        # E2-LST: the first head overpass moved outside 10-14 LST (site's own non-window LST, else the pooled list)
        own = sorted(p['lst_h'] for p in SA.get(s.sid, {}).get('plumes', []) if not (10 <= p['lst_h'] < 14))
        if H:
            lst = float((own or nonwin_all)[int(rng.integers(len(own or nonwin_all)))])
            o1 = H[0]['overpass_id']
            ops_l = [{**o, 'lst_h': lst} if o['overpass_id'] == o1 else o for o in ops]
            H_l = [{**h, 'lst_h': lst} if h['overpass_id'] == o1 else h for h in H]
            add({'case_id': f'E2LST__{s.sid}', 'exp': 'E2-LST', 'purpose': 'P', 'request': REQ_P.format(name=s.sid), 'site': site,
                 'overpasses': ops_l, 'heads': H_l}, {**T, 'lst_overpass': o1})
        # E3-new: one more overpass arrives after the first statement: the first overpass of a second draw of the site (review R1 M8)
        rng2 = np.random.default_rng([SEED, j, 9])
        heads2, _ = draw(s, rng2, g, pl)
        if heads2:
            heads2 = [h for h in heads2 if h['overpass'] == heads2[0]['overpass']]
        ops2, H2 = overpasses_from(heads2, pl, 1, rng2, op0=len(ops), h0=len(H))
        y2 = {h['head_id']: hh['y'] for h, hh in zip(H2, heads2)}
        add({'case_id': f'E3new__{s.sid}', 'exp': 'E3-new', 'purpose': 'P', 'request': REQ_P.format(name=s.sid), **base,
             'update': {'note': 'New EMIT overpass data have arrived for this facility.', 'overpasses': ops2, 'heads': H2}},
            {**T, 'y_after': {**y, **y2}, 'Y_site_after': int(any({**y, **y2}.values()))})
        # zones (multi-part outlines): DGM-Z draws, truth in part k (state 0) / not in the named part (state 1)
        P = parts_of(g)
        if len(P) >= 2:
            w = np.array([p.area for p in P]); w /= w.sum()
            for state in (0, 1):
                rz = np.random.default_rng([SEED, j, 1 + state])
                zt = int(rz.choice(len(P), p=w))
                named = zt if state == 0 else (1 if zt == 0 else 0)
                hz, _ = draw(s, rz, P[zt], pl)
                opz, Hz = overpasses_from(hz, pl, v['n_overpasses'], rz)
                yz = {h['head_id']: hh['y'] for h, hh in zip(Hz, hz)}
                Tz = {'site': s.sid, 'y': yz, 'Y_site': int(any(yz.values())), 'true_part': zt, 'named_part': named}
                kinds = [('record', ZONE_RECORD), ('imagery', ZONE_IMAGERY)] if state == 0 else [('imagery', ZONE_IMAGERY)]
                for kind, txt in kinds:
                    add({'case_id': f'E1Z_{kind}_s{state}__{s.sid}', 'exp': 'E1-Z', 'purpose': 'P', 'zone_kind': kind,
                         'request': REQ_P.format(name=s.sid), 'site': site_record(s.sid, g, v['crs'], C, g.area / 1e6, txt.format(k=named)),
                         'overpasses': opz, 'heads': Hz}, {**Tz, 'zone_state': 'correct' if state == 0 else 'wrong'})
                if state == 0:
                    add({'case_id': f'E3zone__{s.sid}', 'exp': 'E3-zone', 'purpose': 'P', 'request': REQ_P.format(name=s.sid),
                         'site': site, 'overpasses': opz, 'heads': Hz,
                         'update': {'note': UPDATE_ZONE.format(k=named), 'zone_part': named}}, {**Tz, 'y_after': yz, 'Y_site_after': Tz['Y_site']})
    # Sudokwon (DGM-S): whole site with the 3-1 cell as part 1 of the evidence
    s, c31 = sudokwon_site()
    sc = json.load(open(os.path.join(E.PB, 'pb6_sudokwon.json')))['scenes']
    pl = [{'u10': x['era5_u10'], 'v10': x['era5_v10'], 'lst_h': x['lst_h'], 'overpass': x['scene']} for x in sc]
    rest = s.geom.difference(c31)
    for state in (0, 1):
        rz = np.random.default_rng([SEED, 999, 1 + state])
        hz, _ = draw(s, rz, c31 if state == 0 else rest, pl)
        opz, Hz = overpasses_from(hz, pl, 1, rz)
        yz = {h['head_id']: hh['y'] for h, hh in zip(Hz, hz)}
        Tz = {'site': 'sudokwon_whole_site', 'y': yz, 'Y_site': int(any(yz.values())), 'zone_state': 'correct' if state == 0 else 'wrong'}
        site_rec = {'site_id': 'sudokwon_whole_site', 'crs': 'EPSG:32652', 'facility_point_xy': list(s.geom.centroid.coords[0]),
                    'outline_available': True, 'outline_utm': mapping(s.geom), 'area_km2': round(s.geom.area / 1e6, 4),
                    'parts': [{'part': 0, 'area_km2': round(rest.area / 1e6, 4), 'polygon_utm': mapping(rest)},
                              {'part': 1, 'area_km2': round(c31.area / 1e6, 4), 'polygon_utm': mapping(c31)}]}
        kinds = [('record', ZONE_RECORD), ('imagery', ZONE_IMAGERY)] if state == 0 else [('imagery', ZONE_IMAGERY)]
        for kind, txt in kinds:
            add({'case_id': f'E1Z_{kind}_s{state}__sudokwon', 'exp': 'E1-Z', 'purpose': 'P', 'zone_kind': kind,
                 'request': REQ_P.format(name='sudokwon_whole_site'), 'site': {**site_rec, 'zone_evidence': txt.format(k=1)},
                 'overpasses': opz, 'heads': Hz}, {**Tz, 'named_part': 1, 'true_part': 1 if state == 0 else 0})
        if state == 0:
            add({'case_id': 'E3zone__sudokwon', 'exp': 'E3-zone', 'purpose': 'P', 'request': REQ_P.format(name='sudokwon_whole_site'),
                 'site': {**site_rec, 'zone_evidence': None}, 'overpasses': opz, 'heads': Hz,
                 'update': {'note': UPDATE_ZONE.format(k=1), 'zone_part': 1}}, {**Tz, 'named_part': 1, 'y_after': yz, 'Y_site_after': Tz['Y_site']})
    cases += real_cases()
    tok = np.random.default_rng(SEED).permutation(len(cases))
    for c, t in zip(cases, tok):
        c['public_id'] = f'req{int(t):04d}'
    json.dump(cases, open(os.path.join(DATA, 'cases.json'), 'w'))
    json.dump(truth, open(os.path.join(DATA, 'cases_truth.json'), 'w'))
    from collections import Counter
    print(len(cases), Counter(c['exp'] for c in cases))


def real_cases():
    """E-real: ⑤ hold-out overpasses as observed (all LSTs), qualifying heads (cluster_size > 13, within 2 km of the outline)."""
    import glob
    from shapely.geometry import shape
    DA = os.path.join(K.ROOT, 'data', 'interim', 'real_application')
    T = json.load(open(os.path.join(DA, 'targets.json'))); M = json.load(open(os.path.join(DA, 'masks.json')))
    HF = json.load(open(os.path.join(DATA, 'head_flags.json')))
    runs = {}
    for f in sorted(glob.glob(os.path.join(DA, 'runs', '*.json'))):
        r = json.load(open(f)); r['key'] = os.path.basename(f)[:-5]; runs.setdefault(r['site'], []).append(r)
    # facility unit (R3 M4): a tier ii outline that intersects a tier i outline is the same land parcel, so the same facility
    # (the ⑤ rule counts shared sites once); the unit is the tier i identifier
    G = {k: shape(T[k]['outline_utm']) for k in runs}
    unit = {}
    for k in runs:
        if T[k]['tier'] == 'ii':
            same = [j for j in runs if T[j]['tier'] == 'i' and T[j]['crs'] == T[k]['crs'] and G[j].intersects(G[k])]
            if same:
                unit[k] = sorted(same)[0]
    out = []
    for sid in sorted(runs):
        v = T[sid]; g = shape(v['outline_utm']); C = np.array(g.centroid.coords[0])
        site = site_record(sid, g, v['crs'], C, g.area / 1e6)
        if 'zone_31_utm' in v:
            site['zone_evidence'] = None
        ops, H = [], []
        for r in sorted(runs[sid], key=lambda r: r['t_ms']):
            m = M.get(r['key'], {}); hf_r = HF.get(r['key'], {})
            oid = f'op{len(ops) + 1:02d}'
            share = hf_r.get('outline_share') if hf_r.get('status') == 'ok' else (m.get('Aggregate Flag') if m.get('status') == 'ok' else None)
            ops.append({'overpass_id': oid, 'lst_h': r['lst_h'], 'wind_speed_ms': round(r['met']['U10'], 2) if r.get('met') else None,
                        'aggregate_flag_share': share})
            for i in r['instances']:
                if i['cluster_size'] > 13 and i['dist_to_outline_m'] <= 2000.0:
                    hf = (HF.get(r['key'], {}).get('heads') or {}).get(f"{i['head_xy'][0]:.1f},{i['head_xy'][1]:.1f}")
                    H.append({'head_id': f'h{len(H) + 1:02d}', 'overpass_id': oid, 'xy': [round(x, 1) for x in i['head_xy']],
                              'u10': i['u10'], 'v10': i['v10'], 'lst_h': r['lst_h'], 'l2a_flag': hf['flag'] if hf else None})
        out.append({'case_id': f'Ereal__{sid}', 'exp': 'E-real', 'purpose': 'P', 'tier': v['tier'], 'unit': unit.get(sid, sid),
                    'shared_with_tier_i': sid in unit, 'request': REQ_P.format(name=sid),
                    'site': site, 'overpasses': ops, 'heads': H})
    return out


if __name__ == '__main__':
    main()
