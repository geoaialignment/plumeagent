"""⑤ real-data application (research/real_application/20261103/REGISTRATION.md).
Usage: python ra_run.py outlines | scenes | run <worker> <nworkers> | masks
  outlines  tier ii OSM outlines by the PB4 rule (pb4_osm_outlines: landuse=landfill ways and multipolygon relations in the box around
            the 2 km circle of the paper point); tier i = the PB4c sites; tier iii = Sudokwon whole site (3-1 cell as zone)
  scenes    EMIT L1B v001 scenes in Earth Engine with time_start >= 2026-06-10 intersecting each outline (opens the hold-out)
  run       stages S2, S4 and the S6 meteorology per (site, scene): window on the D4 grid centred on the outline centroid, released
            detector (pb1_origin_vectors.detect_full), qualifying instances within 2 km of the outline with ERA5 wind; ERA5 U10, H, z_i
            at the nearest hour (v5 make_real_cases convention)
  masks     stage S3: EMIT L2A mask v001 band shares over the outline (pb6_sudokwon.cmr_mask_url/download/mask_stats)
"""
import csv, glob, json, math, os, sys, time
import numpy as np
import pyproj
from shapely.geometry import shape, mapping, Point
from shapely.ops import transform as tf
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
DA = os.path.join(ROOT, 'data', 'interim', 'real_application')
CUT = '2026-06-10T00:00:00Z'
CORR = np.array([30.0, -30.0])


def outlines():
    import xml.etree.ElementTree as ET
    from pb4_osm_outlines import get_map, get, rings_from, join_ways, API
    from pb4_real_plumes import site_geometry, utm_for
    od = os.path.join(DA, 'osm'); os.makedirs(od, exist_ok=True)
    T = {}
    # tier i: the PB4c sites (outline as in PB4)
    S = json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'pb4_plumes.json')))
    v5 = {r['source_id'] for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'interim', 'rerun', 'overpasses_v2.csv')))}
    c = [k for k, v in S.items() if v['status'] == 'ok' and v['plumes'] and 'landfill_' + k[3:] in v5]    # the PB4c sites (A3)
    for sid in sorted(c):
        s = S[sid]
        T[sid] = {'tier': 'i', 'crs': s['crs'], 'outline_utm': s['outline_utm']}
    # tier ii
    for r in csv.DictReader(open(os.path.join(DA, 'zhang2025_tableS3_sites.csv'))):
        lat, lon = float(r['lat']), float(r['lon'])
        sid = f"z25_{lat:.4f}_{lon:.4f}"
        dlat = 2000.0 / 111320.0; dlon = 2000.0 / (111320.0 * math.cos(math.radians(lat)))
        nodes, ways, rels = rings_from(get_map(lon - dlon, lat - dlat, lon + dlon, lat + dlat, os.path.join(od, sid + '.osm')))
        polys = []
        for wid, (nds, tags) in ways.items():
            if tags.get('landuse') == 'landfill' and nds and nds[0] == nds[-1] and all(n in nodes for n in nds):
                polys.append({'osm': f'way/{wid}', 'outer': [[nodes[n] for n in nds]], 'inner': [], 'tags': tags})
        for rid, (mem, tags) in rels.items():
            if tags.get('landuse') != 'landfill' or tags.get('type') != 'multipolygon':
                continue
            full = ET.fromstring(get(f"{API}/relation/{rid}/full", os.path.join(od, f'rel_{rid}.osm')))
            n2, w2, _ = rings_from(full)
            outer = join_ways([w2[ref][0] for t, ref, role in mem if t == 'way' and role in ('outer', '') and ref in w2])
            inner = join_ways([w2[ref][0] for t, ref, role in mem if t == 'way' and role == 'inner' and ref in w2])
            polys.append({'osm': f'relation/{rid}', 'outer': [[n2[n] for n in ring] for ring in outer],
                          'inner': [[n2[n] for n in ring] for ring in inner], 'tags': tags})
        g = site_geometry({'polygons': polys})
        crs = utm_for(lat, lon)
        rec = {'tier': 'ii', 'name': r['name'], 'country': r['country'], 'paper_lat': lat, 'paper_lon': lon, 'crs': crs,
               'n_osm_polygons': len(polys)}
        if g is None or g.is_empty:
            rec['status'] = 'no_osm_outline'
        else:
            gu = tf(pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform, g)
            rec['outline_utm'] = mapping(gu); rec['status'] = 'ok'
        T[sid] = rec
        print(sid, r['name'], rec['status'], len(polys), flush=True)
    # tier iii
    from pb6_sudokwon import osm_poly
    LF = os.path.join(ROOT, 'data', 'interim', 'landfill_followup')
    fwd = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:32652', always_xy=True).transform
    T['sudokwon_whole_site'] = {'tier': 'iii', 'crs': 'EPSG:32652', 'outline_utm': mapping(tf(fwd, osm_poly(os.path.join(LF, 'osm_rel_16657951_full.json')))),
                                'zone_31_utm': mapping(tf(fwd, osm_poly(os.path.join(LF, 'osm_way_1056143810.json'))))}
    # overlap flag tier ii vs tier i (outline centroids within 2 km)
    cen = {k: shape(v['outline_utm']).centroid for k, v in T.items() if v.get('outline_utm')}
    ll = {k: pyproj.Transformer.from_crs(T[k]['crs'], 'EPSG:4326', always_xy=True).transform(p.x, p.y) for k, p in cen.items()}
    geod = pyproj.Geod(ellps='WGS84')
    for k, v in T.items():
        if v['tier'] == 'ii' and k in ll:
            v['also_tier_i'] = [j for j in ll if T[j]['tier'] == 'i' and geod.inv(*ll[k], *ll[j])[2] <= 2000.0]
    json.dump(T, open(os.path.join(DA, 'targets.json'), 'w'))
    print('targets', {t: sum(v['tier'] == t for v in T.values()) for t in ('i', 'ii', 'iii')},
          'tier ii without outline', sum(v.get('status') == 'no_osm_outline' for v in T.values()))


def scenes():
    import ee
    ee.Initialize(project=json.load(open(os.path.expanduser('~/.config/earthengine/credentials')))['project'])
    T = json.load(open(os.path.join(DA, 'targets.json')))
    col = ee.ImageCollection('NASA/EMIT/L1B/RAD').filterDate(CUT, ee.Date(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    out = {'opened_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'sites': {}}
    for sid, v in T.items():
        if not v.get('outline_utm'):
            out['sites'][sid] = []; continue
        g = shape(v['outline_utm'])
        inv = pyproj.Transformer.from_crs(v['crs'], 'EPSG:4326', always_xy=True).transform
        gl = tf(inv, g)
        L = col.filterBounds(ee.Geometry(mapping(gl))).aggregate_array('system:index').getInfo()
        T0 = col.filterBounds(ee.Geometry(mapping(gl))).aggregate_array('system:time_start').getInfo()
        out['sites'][sid] = [{'scene': 'NASA/EMIT/L1B/RAD/' + a, 't_ms': t} for a, t in zip(L, T0)]
        print(sid, len(L), flush=True)
    json.dump(out, open(os.path.join(DA, 'scenes.json'), 'w'), indent=1)
    print('scenes', sum(len(x) for x in out['sites'].values()))


def era5_met(lat, lon, t_ms):
    import ee
    pt = ee.Geometry.Point([lon, lat]); h = ee.Date(round(t_ms / 3.6e6) * 3.6e6)
    q = ee.ImageCollection('ECMWF/ERA5/HOURLY').filterDate(h, h.advance(1, 'hour')).first().select(
        ['u_component_of_wind_10m', 'v_component_of_wind_10m', 'boundary_layer_height', 'instantaneous_surface_sensible_heat_flux']
    ).reduceRegion(ee.Reducer.first(), pt, 1000).getInfo()
    return {'U10': math.hypot(q['u_component_of_wind_10m'], q['v_component_of_wind_10m']), 'H': -q['instantaneous_surface_sensible_heat_flux'],
            'zi': q['boundary_layer_height']}


def run(wk, nw):
    from pb1_origin_vectors import detect_full, inst_rec, O
    from pb4_real_plumes import era5_uv
    T = json.load(open(os.path.join(DA, 'targets.json'))); SC = json.load(open(os.path.join(DA, 'scenes.json')))['sites']
    od = os.path.join(DA, 'runs'); os.makedirs(od, exist_ok=True)
    jobs = sorted((sid, s['scene'], s['t_ms']) for sid, L in SC.items() for s in L)
    for sid, scene, t_ms in jobs[wk::nw]:
        tag = scene.split('/')[-1]
        p = os.path.join(od, f'{sid}__{tag}.json')
        if os.path.exists(p):
            continue
        v = T[sid]; g = shape(v['outline_utm']); c = g.centroid
        lon, lat = pyproj.Transformer.from_crs(v['crs'], 'EPSG:4326', always_xy=True).transform(c.x, c.y)
        lst = (time.gmtime(t_ms / 1e3).tm_hour + time.gmtime(t_ms / 1e3).tm_min / 60 + time.gmtime(t_ms / 1e3).tm_sec / 3600 + lon / 15.0) % 24
        rec = {'site': sid, 'tier': v['tier'], 'scene': scene, 't_ms': t_ms, 'lst_h': round(lst, 2), 'S2_in_window': bool(10 <= lst <= 14)}
        t0 = time.time()
        # window grid: v5 D4 / PB6 rule, 60 m UTM grid with origin at multiples of 60 m in the site's UTM zone
        transform = 'PARAM_MT["Affine",' + ','.join(f'PARAMETER["elt_{i}_{j}", {x}]' for (i, j), x in
                                                      zip([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], [60.0, 0.0, 0.0, 0.0, -60.0, 0.0])) + ']'
        w = O.fetch_window(scene, v['crs'], transform, lat, lon, key='ra_' + sid + '_' + tag)
        rec['valid_fraction_window'] = float(w.valid.mean()); rec['centre_pixel_valid'] = bool(w.valid[O.N // 2, O.N // 2])
        xs, ys = w.centre_xy
        inst = []
        for i in detect_full(w, w.rad):
            r = inst_rec(i)
            H = np.array([xs + i['origin_dx_m'] + CORR[0], ys + i['origin_dy_m'] + CORR[1]])
            r['head_xy'] = H.tolist(); r['dist_to_outline_m'] = float(g.distance(Point(*H)))
            r['hull_mask_xy'] = [[xs + a, ys + b] for a, b in i['hull_mask']]; r['hull_oc_xy'] = [[xs + a, ys + b] for a, b in i['hull_oc']]
            if i['cluster_size'] > 13 and r['dist_to_outline_m'] <= 2000.0:
                hl = pyproj.Transformer.from_crs(v['crs'], 'EPSG:4326', always_xy=True).transform(*H)
                r['u10'], r['v10'] = era5_uv(hl[1], hl[0], float(t_ms))
            inst.append(r)
        rec['instances'] = inst
        rec['met'] = era5_met(lat, lon, t_ms)
        rec['seconds'] = round(time.time() - t0, 1)
        json.dump(rec, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
        n = sum(1 for x in inst if x['cluster_size'] > 13 and x['dist_to_outline_m'] <= 2000)
        print(time.strftime('%H:%M:%S'), sid, tag, 'qualifying within 2 km', n, rec['seconds'], 's', flush=True)


def mask_urls(poly_ll):
    """scene tag -> EMIT L2A mask v001 URL, from one CMR bounding-box query (the pb6b_masks lookup)."""
    import urllib.request
    x0, y0, x1, y1 = poly_ll.bounds
    q = (f"https://cmr.earthdata.nasa.gov/search/granules.json?short_name=EMITL2ARFL&version=001"
         f"&bounding_box={x0:.4f},{y0:.4f},{x1:.4f},{y1:.4f}&temporal={CUT},&page_size=200")
    out = {}
    for e in json.load(urllib.request.urlopen(q, timeout=60))['feed']['entry']:
        for l in e.get('links', []):
            h = l['href']
            if h.startswith('https') and h.endswith('.nc') and 'EMIT_L2A_MASK_001_' in h:
                out[h.split('EMIT_L2A_MASK_001_')[1][:-3]] = h
    return out


def masks():
    from pb6_sudokwon import download, mask_stats
    T = json.load(open(os.path.join(DA, 'targets.json')))
    cache = {}
    out_p = os.path.join(DA, 'masks.json'); res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    vol = 0
    for f in sorted(glob.glob(os.path.join(DA, 'runs', '*.json'))):
        r = json.load(open(f)); k = os.path.basename(f)[:-5]
        if k in res or not r['S2_in_window']:
            continue
        tag = r['scene'].split('/')[-1].replace('EMIT_L1B_RAD_001_', '')
        v = T[r['site']]
        poly_ll = tf(pyproj.Transformer.from_crs(v['crs'], 'EPSG:4326', always_xy=True).transform, shape(v['outline_utm']))
        if r['site'] not in cache:
            cache[r['site']] = mask_urls(poly_ll)
        url = cache[r['site']].get(tag)
        if not url:
            res[k] = {'status': 'no_mask_in_cmr'}; json.dump(res, open(out_p, 'w')); continue
        path = download(url); vol += os.path.getsize(path)
        res[k] = {'status': 'ok', 'url': url, **mask_stats(path, poly_ll)}
        json.dump(res, open(out_p, 'w'))
        print(k, 'aggregate share', res[k].get('Aggregate Flag'), 'volume GB', round(vol / 1e9, 2), flush=True)


if __name__ == '__main__':
    m = sys.argv[1]
    {'outlines': outlines, 'scenes': scenes, 'masks': masks}.get(m, lambda: run(int(sys.argv[2]), int(sys.argv[3])))()
