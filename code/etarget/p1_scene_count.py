"""P1 feasibility (DESIGN_DRAFT v3 §6): EMIT L1B scenes after the ⑤ cut-off (time_start >= 2026-09-01) at the Table S3 facilities, by
the et_overpasses rules (S1 support intersection, S2 10-14 LST, ⑤ centre-pixel validity, one overpass per orbit). Metadata and one
pixel per granule only (Earth Engine); no window is fetched. Detector windows would be 640 x 640 px x 285 radiance bands float32 plus
3 auxiliary bands (observation.fetch_window), i.e. about 0.47 GB each; the estimated transfer is reported.
Fit facilities: targets.json 'also_tier_i' non-empty (the ③ fit sites, FREEZE §6); the others are the proxy-basin set B.
Usage: envs/mapl/bin/python experiments/etarget/p1_scene_count.py -> research/etarget/20261104/p1_scene_count.json
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import et_overpasses as X   # noqa: E402

START = '2026-09-01T00:00:00Z'
WINDOW_BYTES = 640 * 640 * (285 + 3) * 4


def main():
    ee = X._ee(); F = X.facilities()
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    end = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    X.END = end

    def job(sid):
        f = F[sid]
        col = ee.ImageCollection('NASA/EMIT/L1B/RAD').filterDate(START, end).filterBounds(ee.Geometry(f['support_ll']))
        ids = X.retry(lambda: col.aggregate_array('system:index').getInfo())
        ts = X.retry(lambda: col.aggregate_array('system:time_start').getInfo())
        lon, lat = f['centre_ll']; xs, ys = f['centre_xy']
        orb = {}
        for a, t in zip(ids, ts):
            g = time.gmtime(t / 1e3); lst = (g.tm_hour + g.tm_min / 60 + g.tm_sec / 3600 + lon / 15.0) % 24
            o = orb.setdefault(a.split('_')[-2], {'in_window': False, 'valid': False, 'granules': 0, 't_ms': t})
            o['granules'] += 1
            if 10 <= lst <= 14:
                o['in_window'] = True
                if X.centre_valid(ee, 'NASA/EMIT/L1B/RAD/' + a, f['crs'], xs, ys)[0]:
                    o['valid'] = True
        return sid, orb

    out = {'queried_utc': end, 'start': START, 'facilities': {}}
    with ThreadPoolExecutor(6) as ex:
        for sid, orb in ex.map(job, sorted(F)):
            out['facilities'][sid] = {'name': F[sid]['name'], 'fit_site': bool(T[sid].get('also_tier_i')), 'support': F[sid]['support'],
                                      'orbits': len(orb), 'in_window': sum(o['in_window'] for o in orb.values()),
                                      'valid': sum(o['valid'] for o in orb.values()), 'detail': orb}
    fa = out['facilities']
    for grp, cond in (('non_fit', lambda r: not r['fit_site']), ('fit', lambda r: r['fit_site'])):
        R = [r for r in fa.values() if cond(r)]
        out[grp] = {'facilities': len(R), 'with_valid_overpass': sum(r['valid'] > 0 for r in R), 'valid_overpasses': sum(r['valid'] for r in R),
                    'est_transfer_GB_if_all_valid_windows': round(sum(r['valid'] for r in R) * WINDOW_BYTES / 1e9, 1)}
    json.dump(out, open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'p1_scene_count.json'), 'w'), indent=1)
    print({k: v for k, v in out.items() if k in ('queried_utc', 'non_fit', 'fit')})


if __name__ == '__main__':
    main()
