"""⑤ real-data application, stages S5-S7 and the registered measures (research/real_application/20261103/REGISTRATION.md).
Usage: python ra_assoc.py
Inputs: targets.json, runs/*.json (S2, S4, S6 meteorology), masks.json (S3), the ③ fitted models efit_pb4c_<est>_1014.json (pooled).
S5  per qualifying head (cluster_size > 13, corrected head within 2 km of the outline) of an S2 overpass:
    M-fixed (500 m of the outline centroid), M-outline (inside), M-PDA for est in head, up_m with its own fitted model
    (osse.beta: uniform-outline prior, selection mass in R_s, clutter density pi/|R_s|; barshalom2009_pdaf Eqs. 37-38);
    Sudokwon also M-fixed / M-outline on the 3-1 cell and M-PDA-zone (prior on the 3-1 cell).
    up_m = vertex of the full-mask hull with the smallest projection on the ERA5 downwind direction (PB4 rule).
S6  support.support_status with ERA5 U10, H, z_i at the scene; extent = largest centroid-to-boundary distance of the outline (upper
    bound, emitting extent unknown); offset = 95 % centroid-to-uniform-point distance in the outline.
R2  (③ amendment A2) the up_m model is applied to its own sample: qualifying instances (head distance free) whose up_m point lies
    within 2 km of the outline, with ERA5 wind at the head (fetched when the run did not store it). Heads outside that sample carry
    no up_m beta (NaN); site statements for up_m use the up_m sample.
S7  per site and per overpass: associated-head counts per hard method; for M-PDA sum(beta) and 1 - prod(1 - beta). No thresholds.
"""
import glob, json, os, sys
from collections import Counter, defaultdict
import numpy as np
from shapely import contains_xy
from shapely.geometry import shape
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
import efit as E
from osse import beta, uniform_in
from support import support_status
DA = os.path.join(ROOT, 'data', 'interim', 'real_application')
OUT = os.path.join(ROOT, 'research', 'real_application', '20261103')
ESTS = ('head', 'up_m')


def qualifying(r):
    return [i for i in r['instances'] if i['cluster_size'] > 13 and i['dist_to_outline_m'] <= 2000.0]


WIND = {}


def up_m_sample(r, g, crs):
    """qualifying instances of overpass r whose up_m point is within 2 km of outline g (R2)."""
    from shapely.geometry import Point, Polygon
    out = []
    for i in r['instances']:
        if i['cluster_size'] <= 13 or not len(i['hull_mask_xy']):
            continue
        if i['dist_to_outline_m'] > 2000.0 and (len(i['hull_mask_xy']) < 3 or g.distance(Polygon(i['hull_mask_xy'])) > 2000.0):
            continue
        if 'u10' not in i:
            k = (r['key'], tuple(np.round(i['head_xy'], 1)))
            if k not in WIND:
                import pyproj
                from pb4_real_plumes import era5_uv
                lon, lat = pyproj.Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(*i['head_xy'])
                WIND[k] = era5_uv(lat, lon, float(r['t_ms']))
            i['u10'], i['v10'] = WIND[k]
        if g.distance(Point(*point(i, 'up_m'))) <= 2000.0:
            out.append(i)
    return out


def point(i, est):
    if est == 'head':
        return i['head_xy']
    d = np.array([i['u10'], i['v10']]); d /= np.hypot(*d)
    H = np.asarray(i['hull_mask_xy'])
    return H[np.argmin(H @ d)].tolist() if len(H) else i['head_xy']


def main():
    T = json.load(open(os.path.join(DA, 'targets.json')))
    M = json.load(open(os.path.join(DA, 'masks.json'))) if os.path.exists(os.path.join(DA, 'masks.json')) else {}
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(DA, 'runs', '*.json'))):
        r = json.load(open(f)); r['key'] = os.path.basename(f)[:-5]; runs[r['site']].append(r)
    MOD = {e: json.load(open(os.path.join(E.OUT, f'efit_pb4c_{e}_1014.json')))['pooled'] for e in ESTS}
    eps = E.EPS[:2000]
    heads, overpasses, sites = [], [], {}
    for sid in sorted(T):
        v = T[sid]
        if v.get('status', 'ok') != 'ok':
            sites[sid] = {'tier': v['tier'], 'stage': 'no outline', 'name': v.get('name')}
            continue
        g = shape(v['outline_utm']); C = np.array(g.centroid.coords[0])
        Xu = uniform_in(g, E.NX, np.random.default_rng(20261103))
        offset95 = float(np.percentile(np.hypot(*(Xu - C).T), 95))
        bnd = np.asarray(g.exterior.coords if g.geom_type == 'Polygon' else [p for q in g.geoms for p in q.exterior.coords])
        extent = float(np.hypot(*(bnd - C).T).max())
        zone = shape(v['zone_31_utm']) if 'zone_31_utm' in v else None
        R = sorted(runs.get(sid, []), key=lambda r: r['t_ms'])
        S2 = [r for r in R if r['S2_in_window']]
        site_heads = [(r, i) for r in S2 for i in qualifying(r)]
        st = {'tier': v['tier'], 'name': v.get('name'), 'also_tier_i': v.get('also_tier_i', []), 'area_km2': g.area / 1e6,
              'extent_m': extent, 'offset95_m': offset95,
              'n_overpasses': len(R), 'n_S2': len(S2), 'n_S2_centre_valid': sum(r['centre_pixel_valid'] for r in S2),
              'n_S2_with_heads': len({r['key'] for r, _ in site_heads}), 'n_heads': len(site_heads),
              'n_heads_outside_S2': sum(len(qualifying(r)) for r in R if not r['S2_in_window'])}
        # S5: association, one Site object per estimator (the heads of this site; prior and R_s from the outline)
        B = {}
        if site_heads:
            for e in ('head',):
                pl = [{'head_xy': point(i, e), 'u10': i['u10'], 'v10': i['v10']} for _, i in site_heads]
                s = E.Site(sid, {'outline_utm': v['outline_utm'], 'plumes': pl}, np.random.default_rng(20261103))
                P = MOD[e]; mu, S = np.array([P['b_m'], 0.0]), np.diag([P['sigma_a_m'] ** 2, P['sigma_c_m'] ** 2])
                B[f'pda_{e}'] = beta(s, s.Z, s.d, s.X[:2000], mu, S, P['pi'], eps)
                if zone is not None:
                    B[f'pda_zone_{e}'] = beta(s, s.Z, s.d, uniform_in(zone, 2000, np.random.default_rng(31)), mu, S, P['pi'], eps)
            Z = np.asarray([i['head_xy'] for _, i in site_heads])
            B['fixed'] = (np.hypot(*(Z - C).T) <= 500.0).astype(float)
            B['outline'] = contains_xy(g, Z[:, 0], Z[:, 1]).astype(float)
            if zone is not None:
                B['fixed_31'] = (np.hypot(*(Z - np.array(zone.centroid.coords[0])).T) <= 500.0).astype(float)
                B['outline_31'] = contains_xy(zone, Z[:, 0], Z[:, 1]).astype(float)
        # up_m on its own sample (R2)
        U = [(r, i) for r in S2 for i in up_m_sample(r, g, v['crs'])]
        st['n_up_m_samples'] = len(U)
        BU = {}
        if U:
            pl = [{'head_xy': point(i, 'up_m'), 'u10': i['u10'], 'v10': i['v10']} for _, i in U]
            s = E.Site(sid, {'outline_utm': v['outline_utm'], 'plumes': pl}, np.random.default_rng(20261103))
            P = MOD['up_m']; mu, S = np.array([P['b_m'], 0.0]), np.diag([P['sigma_a_m'] ** 2, P['sigma_c_m'] ** 2])
            BU['pda_up_m'] = beta(s, s.Z, s.d, s.X[:2000], mu, S, P['pi'], eps)
            if zone is not None:
                BU['pda_zone_up_m'] = beta(s, s.Z, s.d, uniform_in(zone, 2000, np.random.default_rng(31)), mu, S, P['pi'], eps)
        ukey = {(r['key'], tuple(np.round(i['head_xy'], 1))): k for k, (r, i) in enumerate(U)}
        if site_heads:
            for k, (r, i) in enumerate(site_heads):
                ku = ukey.get((r['key'], tuple(np.round(i['head_xy'], 1))))
                for m, x in BU.items():
                    B.setdefault(m, np.full(len(site_heads), np.nan))[k] = x[ku] if ku is not None else np.nan
            for k, (r, i) in enumerate(site_heads):
                heads.append({'site': sid, 'tier': v['tier'], 'overpass': r['key'], 'head_xy': i['head_xy'], 'up_m_xy': point(i, 'up_m'),
                              'u10': i['u10'], 'v10': i['v10'], 'cluster_size': i['cluster_size'],
                              'dist_to_outline_m': i['dist_to_outline_m'], **{m: float(x[k]) for m, x in B.items()}})
        st['methods'] = {m: ({'n_assoc': int(x.sum())} if not m.startswith('pda') else
                             {'sum_beta': float(x.sum()), 'p_any': float(1 - np.prod(1 - x))}) for m, x in B.items() if 'up_m' not in m}
        st['methods'].update({m: {'sum_beta': float(x.sum()), 'p_any': float(1 - np.prod(1 - x)), 'n': len(x)} for m, x in BU.items()})
        st['up_m_samples'] = [{'overpass': r['key'], 'head_xy': i['head_xy'], 'up_m_xy': point(i, 'up_m'), 'u10': i['u10'], 'v10': i['v10'],
                               'dist_head_to_outline_m': i['dist_to_outline_m'], **{m: float(x[k]) for m, x in BU.items()}}
                              for k, (r, i) in enumerate(U)]
        # per overpass: S3, S6, S7
        for r in R:
            q = [h for h in heads if h['overpass'] == r['key']]
            sup = support_status(extent, offset95, r['met']['U10'], r['met']['H'], r['met']['zi'])
            o = {'site': sid, 'tier': v['tier'], 'overpass': r['key'], 'lst_h': r['lst_h'], 'S2': r['S2_in_window'],
                 'centre_valid': r['centre_pixel_valid'], 'valid_fraction_window': r['valid_fraction_window'],
                 'S3_mask': M.get(r['key'], {'status': 'not_S2' if not r['S2_in_window'] else 'missing'}),
                 'met': r['met'], 'support': {k: (x['status'] if isinstance(x, dict) else x) for k, x in sup.items()},
                 'n_heads': len(q) if r['S2_in_window'] else 0}
            if r['S2_in_window']:
                for m in list(B) + [m for m in BU if m not in B]:
                    if 'up_m' in m:
                        x = np.array([u[m] for u in st['up_m_samples'] if u['overpass'] == r['key']])
                    else:
                        x = np.array([h[m] for h in q])
                    o[m] = int(x.sum()) if not m.startswith('pda') else [float(x.sum()), float(1 - np.prod(1 - x))]
            overpasses.append(o)
        sites[sid] = st
    # registered measures, by tier
    res = {'by_tier': {}}
    for t in ('i', 'ii', 'iii'):
        Ss = {k: s for k, s in sites.items() if s['tier'] == t}
        H = [h for h in heads if h['tier'] == t]
        O = [o for o in overpasses if o['tier'] == t]
        y = {'n_sites': len(Ss), 'n_no_outline': sum(s.get('stage') == 'no outline' for s in Ss.values()),
             'stages': {k: sum(s.get(k, 0) for s in Ss.values()) for k in
                        ('n_overpasses', 'n_S2', 'n_S2_centre_valid', 'n_S2_with_heads', 'n_heads', 'n_heads_outside_S2')},
             'n_sites_with_overpass': sum(s.get('n_overpasses', 0) > 0 for s in Ss.values()),
             'n_sites_with_heads': sum(s.get('n_heads', 0) > 0 for s in Ss.values())}
        if H:
            fx, ol = np.array([h['fixed'] for h in H]), np.array([h['outline'] for h in H])
            y['assoc_heads'] = {m: int(sum(h[m] for h in H)) for m in ('fixed', 'outline')}
            y['assoc_heads']['sum_beta_head'] = float(sum(h['pda_head'] for h in H))
            y['assoc_heads']['sum_beta_up_m_own_sample'] = float(sum(s.get('methods', {}).get('pda_up_m', {}).get('sum_beta', 0.0) for s in Ss.values()))
            y['n_up_m_samples'] = int(sum(s.get('n_up_m_samples', 0) for s in Ss.values()))
            y['n_heads_with_up_m_beta'] = int(sum(np.isfinite(h['pda_up_m']) for h in H))
            y['fixed_vs_outline'] = {'both': int((fx * ol).sum()), 'fixed_only': int((fx * (1 - ol)).sum()),
                                     'outline_only': int(((1 - fx) * ol).sum()), 'neither': int(((1 - fx) * (1 - ol)).sum())}
            y['beta_within_hard_label'] = {
                f'{e}|{m}={lab}': (np.percentile([h[f'pda_{e}'] for h in H if h[m] == lab and np.isfinite(h[f'pda_{e}'])], [5, 25, 50, 75, 95]).round(3).tolist()
                                   + [sum(h[m] == lab and np.isfinite(h[f'pda_{e}']) for h in H)])
                for e in ESTS for m in ('fixed', 'outline') for lab in (0.0, 1.0) if any(h[m] == lab and np.isfinite(h[f'pda_{e}']) for h in H)}
            sh = [s for s in Ss.values() if s.get('n_heads', 0) > 0]
            y['n_sites_up_m_sample_without_head'] = sum(s.get('n_up_m_samples', 0) > 0 and s.get('n_heads', 0) == 0 for s in Ss.values())
            y['site_level'] = {'n_sites_fixed_ne_outline': sum((s['methods']['fixed']['n_assoc'] > 0) != (s['methods']['outline']['n_assoc'] > 0) for s in sh),
                               'rows': [{'site': k, 'fixed_any': s['methods']['fixed']['n_assoc'] > 0, 'outline_any': s['methods']['outline']['n_assoc'] > 0,
                                         **{f'p_any_{e}': round(s['methods'][f'pda_{e}']['p_any'], 3) if f'pda_{e}' in s['methods'] else None for e in ESTS}}
                                        for k, s in Ss.items() if s.get('n_heads', 0) > 0]}
        S2o = [o for o in O if o['S2']]
        y['support_overall_S2'] = dict(Counter(o['support']['overall'] for o in S2o))
        y['support_by_item_S2'] = {k: dict(Counter(o['support'][k] for o in S2o)) for k in ('u10', 'H', 'zi', 'extent', 'offset')}
        y['S3_mask_status_S2'] = dict(Counter(o['S3_mask'].get('status') for o in S2o))
        res['by_tier'][t] = y
    res['models'] = {e: {k: MOD[e][k] for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi')} for e in ESTS}
    os.makedirs(OUT, exist_ok=True)
    json.dump({'summary': res, 'sites': sites, 'overpasses': overpasses, 'heads': heads}, open(os.path.join(OUT, 'ra_result.json'), 'w'), indent=1, default=lambda o: o.item())
    print(json.dumps(res, indent=1, default=lambda o: o.item()))


if __name__ == '__main__':
    main()
