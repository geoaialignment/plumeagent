"""P1 analysis, frozen before any detection (research/etarget/20261104/P1_REGISTRATION_DRAFT.md v3 §5). It reads only the detection
records written by p1_run.py and computes every registered output; nothing is chosen after the records are seen.
Heads: every qualifying instance (cluster_size > 13, corrected head within 2 km of the support) in the sampled overpasses; several heads
in one window are all kept (PB4c / ⑤ rule). Supports: the ⑤ OSM outline, or the 500 m disc (C) for facilities without one.
Strata: PRIMARY = facilities with an outline; SECONDARY = disc facilities; sensitivities: primary without the four facilities already
evaluated in FREEZE §5 (Norte III, Dudaim, Lakhodair, Pinto); all facilities without the two with a v5 catalogue source (Kachara,
Relleno Sanitario Bicentenario); all facilities without 2022-2023 scenes (they overlap the 2020-2023 detections behind
Table S3); primary pooled with the six FREEZE §5 B heads.
(1b) forward, per stratum: oof_validation.score (③ pooled head model vs twin; support-membership Brier; 20 repetitions; MCSE),
  pit_report.directional_full (along/cross-wind PIT, deciles, individual values, twin with fitted pi), site-cluster bootstrap of the
  head-weighted Brier difference from mean probabilities (oof_intervals.site_boot, B = 5,000, seed 20261108), and the selection mass
  of the fitted model at each new head (osse.sel_mass with the efit fixed draws; reported, no threshold).
(1b) reverse, primary stratum only: efit.fit on the new heads, started at the pooled ③ estimate (as oof_validation.py), every fit
  scored: Brier of its P(inside) on the 155 fit heads (single draw, as FREEZE §5), beside the registered LOSO and twin values.
Terminal states: a stratum with no head reports 'no_heads'; a fit that raises, or whose parameters or objective are non-finite, reports
'fit_failed'; a non-finite output is kept and reported as 'nonfinite_output'; boundary fits are scored. A head whose ERA5 wind is
missing, non-finite or exactly zero has no downwind frame and is excluded from every endpoint, listed and counted. The registered model
(pb4c / head / 1014) is enforced, the frozen manifest verified, and every detection record checked against it. Missing detection
records stop the analysis. Per-head outputs: identity (facility | scene | instance), membership, probabilities, selection mass, PIT,
and covariate flags (U10 against the fit and twin ranges, overpass LST, outline area).
Usage: envs/mapl/bin/python experiments/etarget/p1_analysis.py -> research/etarget/20261104/p1_result.json
"""
import json, os, sys, glob
import numpy as np
from shapely import contains_xy
from shapely.geometry import shape, Point, mapping
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(ROOT, 'experiments', 'stage1'), os.path.join(ROOT, 'experiments', 'rule_arm_osse')):
    sys.path.insert(0, p)
for _k, _v in (('EFIT_SRC', 'pb4c'), ('EFIT_EST', 'head'), ('EFIT_LST', '1014')):    # the registered model, not the caller's choice
    if os.environ.get(_k, _v) != _v:
        raise SystemExit(f'{_k}={os.environ[_k]} conflicts with the registered model ({_v})')
    os.environ[_k] = _v
import efit as E                      # noqa: E402
import p1_manifest as MF              # noqa: E402
import oof_validation as V            # noqa: E402
import pit_report as PR               # noqa: E402
from oof_intervals import site_boot   # noqa: E402
from osse import sel_mass             # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mapl_twin.attribution import core   # noqa: E402
TWIN_U = (0.86, 6.96)

RD = os.path.join(ROOT, 'research', 'etarget', '20261104')
RUNS = os.path.join(ROOT, 'data', 'interim', 'etarget', 'p1_runs')
SEEN_B = {'z25_-34.5272_-58.6259', 'z25_31.3217_34.7392', 'z25_31.6248_74.4176', 'z25_40.2636_-3.6316'}   # FREEZE §5 set B
V5_CATALOGUE = {'Kachara', 'Relleno Sanitario Bicentenario'}


def sites():
    S = json.load(open(os.path.join(RD, 'p1_sample.json')))['facilities']
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    D = json.load(open(os.path.join(ROOT, 'data', 'interim', 'etarget', 'overpasses.json')))
    out, missing = {}, []
    for sid, v in S.items():
        t = T[sid]
        geom = shape(t['outline_utm']) if t.get('outline_utm') else Point(*D[sid]['centre_xy']).buffer(500.0, quad_segs=64)
        rec = {'status': 'ok', 'outline_utm': mapping(geom), 'plumes': [], 'undefined_wind': [], 'acquisition_failed': [], 'name': v['name'],
               'disc': not t.get('outline_utm'), 'area_km2': geom.area / 1e6}
        for o in v['overpasses']:
            p = os.path.join(RUNS, f"{sid}__{o['scene'].split('/')[-1]}.json")
            if not os.path.exists(p):
                missing.append(p); continue
            r = json.load(open(p))
            MF.check_record(r, sid, o['scene'])
            if r.get('status') == 'acquisition_failed':          # registered terminal state: no heads from this overpass, counted
                if r.get('attempts', 1) < 2:
                    raise SystemExit(f'acquisition retry pending for {p}: run p1_run.py again before the analysis')
                rec['acquisition_failed'].append(o['scene']); continue
            for j, i in enumerate(r['instances']):
                if i['cluster_size'] > 13 and i['dist_to_support_m'] <= 2000.0:
                    u, v_ = i.get('u10'), i.get('v10')
                    hid = f"{sid}|{o['scene'].split('/')[-1]}|{j}"
                    if u is None or v_ is None or not np.isfinite([u, v_]).all() or np.hypot(u, v_) == 0:
                        rec['undefined_wind'].append(hid); continue      # no downwind frame: excluded from every endpoint, counted
                    rec['plumes'].append({'head_xy': i['head_xy'], 'u10': u, 'v10': v_, 'scene': r['scene'], 'id': hid,
                                          'lst_h': r.get('lst_h')})
        out[sid] = rec
    return out, missing


def strata(S):
    with_heads = lambda d: {k: v for k, v in d.items() if v['plumes']}
    prim = {k: v for k, v in S.items() if not v['disc']}
    out = {'primary_outlined': with_heads(prim), 'secondary_disc': with_heads({k: v for k, v in S.items() if v['disc']}),
           'sens_primary_without_seen_B': with_heads({k: v for k, v in prim.items() if k not in SEEN_B}),
           'sens_all_without_v5_catalogue': with_heads({k: v for k, v in S.items() if v['name'] not in V5_CATALOGUE})}
    late = lambda d: {k: {**v, 'plumes': [q for q in v['plumes'] if q['scene'].split('_')[-3][:4] >= '2024']} for k, v in d.items()}
    out['sens_all_from_2024'] = with_heads(late(S))          # without 2022-2023 scenes (overlap with the Table S3 detection period)
    B = V.b_sites()
    def b_lst(k, q):                                              # the ⑤ run record of that overpass carries its LST
        f = os.path.join(ROOT, 'data', 'interim', 'real_application', 'runs', f"{q['overpass']}.json")   # overpass = ⑤ run key
        return json.load(open(f)).get('lst_h') if os.path.exists(f) else None
    B = {k: {**v, 'area_km2': shape(v['outline_utm']).area / 1e6,
             'plumes': [{**q, 'id': f"B|{q['overpass']}|{j}", 'lst_h': b_lst(k, q)} for j, q in enumerate(v['plumes'])]}
         for k, v in B.items()}                                   # stable ids with the historical scene; covariates as for new heads
    pooled = dict(with_heads(prim))
    for k, v in B.items():
        if k in pooled:
            pooled[k] = {**pooled[k], 'plumes': pooled[k]['plumes'] + v['plumes']}
        else:
            pooled[k + '__B'] = v
    out['sens_primary_pooled_with_B'] = pooled
    return out


def finite(x):
    if isinstance(x, dict):
        return all(finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(finite(v) for v in x)
    return not isinstance(x, float) or np.isfinite(x)


def forward(S, t):
    counts = {'n_facilities': len(S), 'n_heads': sum(len(v['plumes']) for v in S.values())}
    if not S:
        return {'status': 'no_heads', **counts}
    sc = V.score(S, t, nrep=20)
    heads = sc.pop('heads')
    ids = [p['id'] for k in sorted(S) for p in S[k]['plumes']]                 # V.build orders sites by key, plumes as given
    idmap = {p['id']: (k, p) for k in S for p in S[k]['plumes']}
    built = V.build(S, 20261103)
    mu, cov = np.array([E.unpack(t)[0], 0.0]), np.diag([E.unpack(t)[1] ** 2, E.unpack(t)[2] ** 2])
    ms = [float(m) for s in built for m in sel_mass(s, s.d, s.X[:2000], mu, cov, E.EPS[:2000])]   # 2,000 fixed efit draws
    pit = PR.directional_full(S, t, individual=True)
    dom = core.DOMAIN
    per_head = []
    for hid, h, m, pa, pc in zip(ids, heads, ms, pit['fitted']['pit_along'], pit['fitted']['pit_cross']):
        sid, p = idmap[hid]
        per_head.append({'id': hid, 'inside': h['inside'], 'p_fitted': h['p_fitted'], 'p_twin': h['p_twin'], 'u10': h['U10'],
                         'selection_mass': m, 'pit_along': pa, 'pit_cross': pc,
                         'u10_in_fit_range': dom['u10'][0] <= h['U10'] <= dom['u10'][1],
                         'u10_in_twin_range': TWIN_U[0] <= h['U10'] <= TWIN_U[1],
                         'lst_in_fit_range': None if p.get('lst_h') is None else bool(10 <= p['lst_h'] < 14),
                         'area_in_fit_range': dom['area_km2'][0] <= S[sid].get('area_km2', np.nan) <= dom['area_km2'][1]})
    out = {'status': 'ok', **counts, 'brier': sc, 'pit': pit, 'interval': site_boot(heads), 'per_head': per_head,
           'selection_mass_min': min(ms), 'selection_mass_below_1': int(sum(m < 1 for m in ms)),
           'heads_outside_fit_u10': int(sum(not x['u10_in_fit_range'] for x in per_head)),
           'heads_outside_twin_u10': int(sum(not x['u10_in_twin_range'] for x in per_head)),
           'heads_outside_fit_lst': int(sum(x['lst_in_fit_range'] is False for x in per_head)),
           'heads_lst_unknown': int(sum(x['lst_in_fit_range'] is None for x in per_head)),
           'heads_outside_fit_area': int(sum(not x['area_in_fit_range'] for x in per_head))}
    if not finite({k: v for k, v in out.items() if k != 'per_head'}):
        out['status'] = 'nonfinite_output'                                        # kept and reported, never repaired
    return out


def reverse(S, tA):
    counts = {'n_facilities_fit': len(S), 'n_heads_fit': sum(len(v['plumes']) for v in S.values())}
    if not S:
        return {'status': 'no_heads', **counts}
    try:
        r = E.fit(V.build(S, 20261103), t0=tuple(tA))
        tB = np.asarray(r['t'])
        fit = {k: r[k] for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi', 'nll', 'converged')}
        if not (np.all(np.isfinite(tB)) and finite(fit)):
            return {'status': 'fit_failed', 'message': 'non-finite parameters or objective', 'fit': fit, **counts}
        A = E.load_sites()
        pA = np.concatenate([E.p_inside(s, tB) for s in A]); oA = np.concatenate([contains_xy(s.geom, s.Z[:, 0], s.Z[:, 1]) for s in A])
        b = V.brier(pA, oA)
        if not np.isfinite(b):
            return {'status': 'nonfinite_output', 'fit': fit, 'brier_on_A_single_draw': str(b), **counts}
    except Exception as e:
        return {'status': 'fit_failed', 'message': f'{type(e).__name__}: {e}', **counts}
    L = json.load(open(os.path.join(E.OUT, f'efit_{E.TAG}.json')))['loso']
    twin = json.load(open(os.path.join(ROOT, 'research', 'physical_basis', '20261102', 'pb4c_result_1014.json')))
    return {'status': 'ok', **counts, 'fit': fit, 'brier_on_A_single_draw': b, 'n_heads_A': int(len(oA)),
            'brier_LOSO_A_registered': V.brier([x['p_inside'] for x in L], [x['inside'] for x in L]),
            'brier_twin_A_registered': twin['summary']['head']['brier_exact']['brier']}


def main():
    MF.verify()                                                     # every frozen input and code file as registered
    S, missing = sites()
    if missing:
        raise SystemExit(f'{len(missing)} sampled overpasses lack a detection record; run p1_run.py first')
    tA = np.asarray(json.load(open(os.path.join(E.OUT, f'efit_{E.TAG}.json')))['pooled']['t'])
    out = {'manifest_sha256': MF.digest(), 'resolved_model': {k: os.environ[k] for k in ('EFIT_SRC', 'EFIT_EST', 'EFIT_LST')},
           'n_sampled_overpasses': sum(len(v['overpasses']) for v in json.load(open(os.path.join(RD, 'p1_sample.json')))['facilities'].values()), 'n_facilities_with_heads': sum(bool(v['plumes']) for v in S.values()),
           'n_heads_total': sum(len(v['plumes']) for v in S.values()),
           'heads_undefined_wind': sorted(h for v in S.values() for h in v['undefined_wind']),
           'n_heads_undefined_wind': sum(len(v['undefined_wind']) for v in S.values()),
           'overpasses_acquisition_failed': sorted(x for v in S.values() for x in v['acquisition_failed']),
           'n_overpasses_acquisition_failed': sum(len(v['acquisition_failed']) for v in S.values()),
           'forward': {}, 'reverse_primary': None}
    for name, st in strata(S).items():
        out['forward'][name] = forward(st, tA)
    out['reverse_primary'] = reverse(strata(S)['primary_outlined'], tA)
    json.dump(out, open(os.path.join(RD, 'p1_result.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'forward'}, indent=1))


if __name__ == '__main__':
    main()
