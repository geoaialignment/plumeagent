"""P1 proxy-basin hold-out (research/etarget/20261104/P1_REGISTRATION_DRAFT.md). Two commands:
  sample  draw the registered sample before any detection: for each non-fit Table S3 facility (targets.json 'also_tier_i' empty), three
          valid in-window overpasses before 2026-06-12 (overpasses.json), without replacement, numpy Generator([20261106, facility
          index]) over the facility's eligible overpasses sorted by time -> research/etarget/20261104/p1_sample.json (with sha256)
  run     ⑤ stages S4 on each sampled overpass, the code of ra_run.run: the released detector on the 640-px window on the 60 m UTM grid
          centred on the support centroid (outline centroid, or the Table S3 point for disc facilities); qualifying instances:
          cluster_size > 13 and corrected head within 2 km of the support; ERA5 wind at the head by the PB4 rule. Radiance is never
          written to disk (observation.py); one JSON record per overpass -> data/interim/etarget/p1_runs/; transferred bytes estimated
          as the window size (640 x 640 x 288 x 4 bytes) and logged.
Usage: envs/mapl/bin/python experiments/etarget/p1_run.py sample | run [worker nworkers]
"""
import hashlib, json, os, sys, time
import numpy as np
import pyproj
from shapely.geometry import shape, Point
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OD = os.path.join(ROOT, 'data', 'interim', 'etarget')
RD = os.path.join(ROOT, 'research', 'etarget', '20261104')
HOLDOUT_START_MS = 1781222400000          # 2026-06-12T00:00:00Z (⑤ hold-out start)
PER_FACILITY = 3
CORR = np.array([30.0, -30.0])            # ⑤ ra_run head-pixel correction (D)
WINDOW_BYTES = 640 * 640 * 288 * 4       # 285 radiance + 3 auxiliary bands, float32 (nominal; fetch retries are not measured)
SAMPLE_SHA256 = '0fc6072ad82f4f586b5ac3b63cd608963c22b4e13ce4b3e4fc757b98d73e2233'
MAX_ATTEMPTS = 2                          # a failed acquisition is retried once on a later pass, then final (registered)


def sample():
    D = json.load(open(os.path.join(OD, 'overpasses.json')))
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    out = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'rule': __doc__.split('run ')[0].strip(), 'facilities': {}}
    for i, sid in enumerate(sorted(D)):
        if T[sid].get('also_tier_i'):
            continue
        el = sorted([o for o in D[sid]['overpasses'] if o['S2_in_window'] and o['centre_pixel_valid'] and o['t_ms'] < HOLDOUT_START_MS],
                    key=lambda o: o['t_ms'])
        k = min(PER_FACILITY, len(el))
        pick = np.random.default_rng([20261106, i]).choice(len(el), k, replace=False)
        out['facilities'][sid] = {'name': D[sid]['name'], 'facility_index': i, 'n_eligible': len(el),
                                  'overpasses': [{'scene': el[j]['scene'], 't_ms': el[j]['t_ms'], 'orbit': el[j]['orbit']} for j in sorted(pick)]}
    p = os.path.join(RD, 'p1_sample.json')
    json.dump(out, open(p, 'w'), indent=1)
    print('facilities', len(out['facilities']), 'overpasses', sum(len(v['overpasses']) for v in out['facilities'].values()),
          'sha256', hashlib.sha256(open(p, 'rb').read()).hexdigest())


def run(wk=0, nw=1):
    sp = os.path.join(RD, 'p1_sample.json')
    if hashlib.sha256(open(sp, 'rb').read()).hexdigest() != SAMPLE_SHA256:      # before any import that opens a network service
        raise SystemExit('p1_sample.json differs from the registered sample')
    import p1_manifest as MF
    MF.verify(); MD = MF.digest()
    from pb1_origin_vectors import detect_full, inst_rec, O
    from pb4_real_plumes import era5_uv
    from et_overpasses import facilities
    S = json.load(open(sp))['facilities']
    F = facilities()
    od = os.path.join(OD, 'p1_runs'); os.makedirs(od, exist_ok=True)
    jobs = sorted((sid, o['scene'], o['t_ms']) for sid, v in S.items() for o in v['overpasses'])
    transform = 'PARAM_MT["Affine",' + ','.join(f'PARAMETER["elt_{i}_{j}", {x}]' for (i, j), x in
                                                  zip([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], [60.0, 0.0, 0.0, 0.0, -60.0, 0.0])) + ']'
    for sid, scene, t_ms in [j for _ in range(MAX_ATTEMPTS) for j in jobs[wk::nw]]:   # pass 2 retries failed acquisitions once
        tag = scene.split('/')[-1]; p = os.path.join(od, f'{sid}__{tag}.json')
        if os.path.exists(p):                                 # resume: an existing record must belong to this manifest and sample
            old = json.load(open(p)); MF.check_record(old, sid, scene)
            if old.get('status') != 'acquisition_failed' or old.get('attempts', 1) >= MAX_ATTEMPTS:
                continue                                      # final; a failed overpass is retried once on a later pass, then final
            attempts = old.get('attempts', 1) + 1
        else:
            attempts = 1
        f = F[sid]
        sup = shape(json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))[sid]['outline_utm']) \
            if f['support'] == 'outline' else Point(*f['centre_xy']).buffer(500.0, quad_segs=64)
        lon, lat = f['centre_ll']; t0 = time.time()
        try:
            w = O.fetch_window(scene, f['crs'], transform, lat, lon, key='p1_' + sid + '_' + tag)
        except Exception as e:                                # registered terminal state after fetch_window's own retries
            fail = {'facility': sid, 'scene': scene, 't_ms': t_ms, 'status': 'acquisition_failed', 'attempts': attempts,
                    'message': f'{type(e).__name__}: {str(e)[:300]}', 'manifest_sha256': MD, 'instances': []}
            json.dump(fail, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
            print(time.strftime('%H:%M:%S'), sid, tag, 'acquisition_failed', attempts, flush=True); continue
        # centre validity was established by the single-pixel ⑤ computation at sampling; a disagreement here is recorded and the
        # overpass is kept (registered policy, P1_REGISTRATION_DRAFT §3)
        rec = {'status': 'ok', 'attempts': attempts, 'facility': sid, 'scene': scene, 't_ms': t_ms, 'support': f['support'], 'valid_fraction_window': float(w.valid.mean()),
               'centre_pixel_valid': bool(w.valid[O.N // 2, O.N // 2]), 'transfer_bytes_nominal': WINDOW_BYTES,
               'utc_processed': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'manifest_sha256': MD,
               'lst_h': round((time.gmtime(t_ms / 1e3).tm_hour + time.gmtime(t_ms / 1e3).tm_min / 60
                               + time.gmtime(t_ms / 1e3).tm_sec / 3600 + lon / 15.0) % 24, 3)}
        xs, ys = w.centre_xy; inst = []
        inv = pyproj.Transformer.from_crs(f['crs'], 'EPSG:4326', always_xy=True).transform
        for i in detect_full(w, w.rad):
            r = inst_rec(i)
            H = np.array([xs + i['origin_dx_m'] + CORR[0], ys + i['origin_dy_m'] + CORR[1]])
            r['head_xy'] = H.tolist(); r['dist_to_support_m'] = float(sup.distance(Point(*H)))
            if i['cluster_size'] > 13 and r['dist_to_support_m'] <= 2000.0:
                hl = inv(*H)
                try:
                    r['u10'], r['v10'] = era5_uv(hl[1], hl[0], float(t_ms))
                except Exception as e:                        # no wind: the head is kept in the record and excluded by the analysis
                    r['u10'] = r['v10'] = None; r['wind_error'] = f'{type(e).__name__}: {str(e)[:200]}'
            inst.append(r)
        rec['instances'] = inst; rec['seconds'] = round(time.time() - t0, 1)
        del w
        json.dump(rec, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
        n = sum(1 for x in inst if x['cluster_size'] > 13 and x['dist_to_support_m'] <= 2000)
        print(time.strftime('%H:%M:%S'), sid, tag, 'qualifying', n, rec['seconds'], 's', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'sample':
        sample()
    else:
        run(*(int(x) for x in sys.argv[2:4]))
