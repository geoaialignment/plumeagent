"""E-target step 1: overpass list for the 38 facilities of zhang2025 Table S3 (PHYSICAL_BASIS_FREEZE v10 §4, "Overpasses per facility").
All computation runs in Earth Engine; nothing is downloaded.
- Support: the ⑤ OSM outline (targets.json), or for the 9 facilities without one the 500 m disc around the Table S3 point (C).
- S1: EMIT L1B v001 scenes (NASA/EMIT/L1B/RAD) intersecting the support, time_start before 2026-09-01 (⑤ cut-off 2026-08-31, D).
- S2: 10 <= LST <= 14 h, LST = UTC + lon/15 at the outline centroid or the Table S3 point (⑤ ra_run.run rule, D).
- Orbit merge (C): granules of one orbit (the orbit number in the scene id) form one overpass. Its granule is the one whose centre
  pixel is valid; if several are, the lowest scene number; the overpass is valid if any granule's centre pixel is valid.
- Centre pixel valid (⑤ rule, D, reproduced exactly): on the 60 m UTM grid with origin at multiples of 60 m in the facility's UTM zone
  (observation.fetch_window), the cell containing the centroid; valid iff every radiance band is finite and > -9000. Computed with
  ee.data.computePixels on that single cell, the call fetch_window makes for the whole window.
- ERA5 hourly at the nearest hour (⑤ era5_met convention, D), at the centroid / point: u10, v10, U10, H (sign as era5_met), z_i.
Usage: envs/mapl/bin/python experiments/etarget/et_overpasses.py [nthreads] -> data/interim/etarget/overpasses.json
"""
import json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyproj
from shapely.geometry import shape, mapping, Point
from shapely.ops import transform as tf
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DA = os.path.join(ROOT, 'data', 'interim', 'real_application')
OD = os.path.join(ROOT, 'data', 'interim', 'etarget')
END = '2026-09-01T00:00:00Z'
DISC_M = 500.0


def _ee():
    import ee
    ee.Initialize(project=json.load(open(os.path.expanduser('~/.config/earthengine/credentials')))['project'])
    return ee


def retry(f, n=5):
    for k in range(n):
        try:
            return f()
        except Exception:
            if k == n - 1:
                raise
            time.sleep(5 * (k + 1))


def facilities():
    T = json.load(open(os.path.join(DA, 'targets.json')))
    out = {}
    for sid, v in sorted(T.items()):
        if not sid.startswith('z25_'):
            continue
        fwd = pyproj.Transformer.from_crs('EPSG:4326', v['crs'], always_xy=True).transform
        inv = pyproj.Transformer.from_crs(v['crs'], 'EPSG:4326', always_xy=True).transform
        if v.get('outline_utm'):
            g = shape(v['outline_utm']); support = 'outline'
        else:
            g = Point(*fwd(v['paper_lon'], v['paper_lat'])).buffer(DISC_M, quad_segs=64); support = 'disc500'
        c = g.centroid if support == 'outline' else Point(*fwd(v['paper_lon'], v['paper_lat']))
        lon, lat = inv(c.x, c.y)
        out[sid] = {'name': v.get('name'), 'crs': v['crs'], 'support': support, 'support_ll': mapping(tf(inv, g)),
                    'centre_xy': [c.x, c.y], 'centre_ll': [lon, lat]}
    return out


def centre_valid(ee, scene, crs, xs, ys):
    ci, cj = math.floor(xs / 60.0), math.floor(ys / -60.0)
    grid = {'crsCode': crs, 'affineTransform': {'scaleX': 60.0, 'shearX': 0, 'translateX': ci * 60.0, 'shearY': 0, 'scaleY': -60.0,
                                                'translateY': cj * -60.0}, 'dimensions': {'width': 1, 'height': 1}}
    img = ee.Image(scene).select('radiance_.*')
    arr = retry(lambda: ee.data.computePixels({'expression': img, 'fileFormat': 'NUMPY_NDARRAY', 'grid': grid}))
    v = np.array([arr[b][0, 0] for b in arr.dtype.names], dtype=np.float64)
    return bool(np.isfinite(v).all() and (v > -9000).all()), len(v)


def era5(ee, lon, lat, t_ms):
    pt = ee.Geometry.Point([lon, lat]); h = ee.Date(round(t_ms / 3.6e6) * 3.6e6)
    q = retry(lambda: ee.ImageCollection('ECMWF/ERA5/HOURLY').filterDate(h, h.advance(1, 'hour')).first().select(
        ['u_component_of_wind_10m', 'v_component_of_wind_10m', 'boundary_layer_height', 'instantaneous_surface_sensible_heat_flux']
    ).reduceRegion(ee.Reducer.first(), pt, 1000).getInfo())
    u, v = q['u_component_of_wind_10m'], q['v_component_of_wind_10m']
    return {'u10': u, 'v10': v, 'U10': math.hypot(u, v), 'H': -q['instantaneous_surface_sensible_heat_flux'],
            'zi': q['boundary_layer_height'], 'era5_hour_ms': round(t_ms / 3.6e6) * 3.6e6}


def one(ee, sid, f):
    col = ee.ImageCollection('NASA/EMIT/L1B/RAD').filterDate('2022-01-01', END).filterBounds(ee.Geometry(f['support_ll']))
    ids = retry(lambda: col.aggregate_array('system:index').getInfo())
    ts = retry(lambda: col.aggregate_array('system:time_start').getInfo())
    lon, lat = f['centre_ll']; xs, ys = f['centre_xy']
    gran = []
    for a, t in sorted(zip(ids, ts), key=lambda z: z[1]):
        g = time.gmtime(t / 1e3)
        lst = (g.tm_hour + g.tm_min / 60 + g.tm_sec / 3600 + lon / 15.0) % 24
        m = re.search(r'_(\d{8}T\d{6})_(\d+)_(\d+)$', a)
        rec = {'scene': 'NASA/EMIT/L1B/RAD/' + a, 't_ms': t, 'orbit': m.group(2), 'scene_no': int(m.group(3)), 'lst_h': round(lst, 3),
               'S2_in_window': bool(10 <= lst <= 14)}
        if rec['S2_in_window']:
            rec['centre_pixel_valid'], rec['n_bands'] = centre_valid(ee, rec['scene'], f['crs'], xs, ys)
        gran.append(rec)
    ops = {}
    for r in gran:
        ops.setdefault(r['orbit'], []).append(r)
    overpasses = []
    for orb, G in sorted(ops.items(), key=lambda z: z[1][0]['t_ms']):
        inw = [r for r in G if r['S2_in_window']]
        val = sorted([r for r in inw if r.get('centre_pixel_valid')], key=lambda r: r['scene_no'])
        rep = val[0] if val else (sorted(inw, key=lambda r: r['scene_no'])[0] if inw else sorted(G, key=lambda r: r['scene_no'])[0])
        op = {'orbit': orb, 'n_granules': len(G), 'scene': rep['scene'], 't_ms': rep['t_ms'], 'lst_h': rep['lst_h'],
              'S2_in_window': bool(inw), 'centre_pixel_valid': bool(val)}
        if op['S2_in_window'] and op['centre_pixel_valid']:
            op['met'] = era5(ee, lon, lat, rep['t_ms'])
        overpasses.append(op)
    return {'granules': gran, 'overpasses': overpasses}


def main():
    nth = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(OD, exist_ok=True)
    ee = _ee(); F = facilities()
    p = os.path.join(OD, 'overpasses.json')
    res = json.load(open(p)) if os.path.exists(p) else {}
    todo = [s for s in F if s not in res]

    def job(sid):
        r = one(ee, sid, F[sid]); return sid, r

    with ThreadPoolExecutor(nth) as ex:
        for sid, r in ex.map(job, todo):
            res[sid] = {**{k: F[sid][k] for k in ('name', 'crs', 'support', 'centre_xy', 'centre_ll')}, **r}
            json.dump(res, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
            o = r['overpasses']
            print(time.strftime('%H:%M:%S'), sid, F[sid]['name'], 'granules', len(r['granules']), 'orbits', len(o), 'in window',
                  sum(x['S2_in_window'] for x in o), 'valid', sum(x['S2_in_window'] and x['centre_pixel_valid'] for x in o), flush=True)
    o = [x for r in res.values() for x in r['overpasses']]
    print('facilities', len(res), 'orbits', len(o), 'in window', sum(x['S2_in_window'] for x in o),
          'valid', sum(x['S2_in_window'] and x['centre_pixel_valid'] for x in o))


if __name__ == '__main__':
    main()
