"""PB6: Sudokwon stage table (research/physical_basis/20261102/REGISTRATION.md, PB6). Separate deliverable for the professor's
question; reported as stages, not as a test.

Stages per EMIT scene over the active 3-1 cell (OSM way 1056143810, ODbL):
 S1 scene in the processing archive (Earth Engine NASA/EMIT/L1B/RAD) / only in CMR
 S2 local solar time within 10-14 h (the v5 convective window, PF row 55)
 S3 EMIT L2A mask (EMIT_L2A_MASK, the mission's standard cloud/water product) over the 3-1 outline: share of pixels flagged by the
    aggregate flag and by the cloud and cirrus flags (reported as measured, no threshold)
 S4 released MAPL-EMIT detector on the 640-px window centred on the 3-1 centroid (the v5 window rule): all qualifying instances
    (cluster_size > 13) within 2 km of the whole-site outline, with head point and mask-hull upwind end, ERA5 wind
 S5 position of each instance relative to the 3-1 outline and the whole site; compared with the PB1 origin-error distribution
Output: research/physical_basis/20261102/pb6_sudokwon.json (stage records) and data/raw/emit_l2a_mask/ (mask files, ignored)
"""
import json, math, os, subprocess, sys, time
import numpy as np
import pyproj
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ee
from shapely.geometry import Polygon, Point, shape
from shapely.ops import unary_union
from mapl_twin.agent_tools import observation as O
from pb1_origin_vectors import detect_full, inst_rec
from pb4_real_plumes import era5_uv
LF = os.path.join(ROOT, 'data', 'interim', 'landfill_followup')
MASKDIR = os.path.join(ROOT, 'data', 'raw', 'emit_l2a_mask')
OUT = os.path.join(ROOT, 'research', 'physical_basis', '20261102')
CRS = 'EPSG:32652'


def osm_poly(path):
    d = json.load(open(path))
    els = d['elements'] if 'elements' in d else d
    nodes = {e['id']: (e['lon'], e['lat']) for e in els if e['type'] == 'node'}
    ways = {e['id']: e['nodes'] for e in els if e['type'] == 'way'}
    rels = [e for e in els if e['type'] == 'relation']
    if rels:
        from pb4_osm_outlines import join_ways
        outer = join_ways([ways[m['ref']] for m in rels[0]['members'] if m['type'] == 'way' and m['role'] in ('outer', '') and m['ref'] in ways])
        return unary_union([Polygon([nodes[n] for n in r]) for r in outer])
    w = list(ways.values())[0]
    return Polygon([nodes[n] for n in w])


def cmr_mask_url(scene_tag):
    import urllib.request
    q = f"https://cmr.earthdata.nasa.gov/search/granules.json?short_name=EMITL2ARFL&readable_granule_name=*{scene_tag}*&page_size=10"
    for e in json.load(urllib.request.urlopen(q, timeout=60))['feed']['entry']:
        for l in e.get('links', []):
            if l['href'].startswith('https') and l['href'].endswith('.nc') and 'EMIT_L2A_MASK' in l['href']:
                return l['href']
    return None


def download(url):
    os.makedirs(MASKDIR, exist_ok=True)
    p = os.path.join(MASKDIR, os.path.basename(url))
    if not os.path.exists(p):
        subprocess.run(['curl', '-s', '-n', '-L', '-c', os.path.join(MASKDIR, '.cookies'), '-b', os.path.join(MASKDIR, '.cookies'),
                        '-o', p + '.part', url], check=True)
        os.replace(p + '.part', p)
    return p


def mask_stats(path, poly_ll):
    import netCDF4
    with netCDF4.Dataset(path) as d:
        names = [str(x) for x in d.groups['sensor_band_parameters'].variables['mask_bands'][:]] \
            if 'sensor_band_parameters' in d.groups else None
        m = np.asarray(d.variables['mask'][:])
        lat = np.asarray(d.groups['location'].variables['lat'][:]); lon = np.asarray(d.groups['location'].variables['lon'][:])
    minx, miny, maxx, maxy = poly_ll.bounds
    box = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
    rr, cc = np.nonzero(box)
    inside = np.array([poly_ll.contains(Point(lon[r, c], lat[r, c])) for r, c in zip(rr, cc)], bool)
    rr, cc = rr[inside], cc[inside]
    vals = m[rr, cc, :]
    out = {'n_pixels': int(len(rr)), 'bands': names}
    if names:
        for k, nme in enumerate(names):
            v = vals[:, k]
            out[nme] = float(np.mean(v > 0)) if 'flag' in nme.lower() else float(np.nanmean(np.where(v < -9000, np.nan, v)))
    return out


def main():
    ee.Initialize(project=json.load(open(os.path.expanduser('~/.config/earthengine/credentials')))['project'])
    c31 = osm_poly(os.path.join(LF, 'osm_way_1056143810.json'))
    site = osm_poly(os.path.join(LF, 'osm_rel_16657951_full.json'))
    fwd = pyproj.Transformer.from_crs('EPSG:4326', CRS, always_xy=True).transform
    from shapely.ops import transform as tf
    c31u, siteu = tf(fwd, c31), tf(fwd, site)
    cen = c31.centroid
    col = ee.ImageCollection('NASA/EMIT/L1B/RAD').filterBounds(ee.Geometry.Point([cen.x, cen.y]))
    ids = col.aggregate_array('system:id').getInfo()
    recs = []
    for sid in ids:
        img = ee.Image(sid)
        info = img.select(0).getInfo()
        t_ms = info['properties']['system:time_start']
        utc = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t_ms / 1000))
        lst = (time.gmtime(t_ms / 1000).tm_hour + time.gmtime(t_ms / 1000).tm_min / 60 + cen.x / 15.0) % 24
        # window grid as v5 D4 / anchor cases: 60 m UTM grid with origin at multiples of 60 m, zone 52N (the L1B asset itself is
        # stored in EPSG:4326)
        b = {'crs': CRS}
        transform = 'PARAM_MT["Affine",' + ','.join(f'PARAMETER["elt_{i}_{j}", {v}]' for (i, j), v in
                                                      zip([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], [60.0, 0.0, 0.0, 0.0, -60.0, 0.0])) + ']'
        tag = sid.split('RAD_001_')[1]
        rec = {'scene': sid, 'utc': utc, 'lst_h': round(lst, 2), 'S2_in_window': bool(10 <= lst <= 14)}
        url = cmr_mask_url(tag)
        rec['mask_url'] = url
        if url:
            rec['S3_mask'] = mask_stats(download(url), c31)
        w = O.fetch_window(sid, b['crs'], transform, cen.y, cen.x, key='pb6_' + tag)
        to_site = pyproj.Transformer.from_crs(b['crs'], CRS, always_xy=True).transform
        xs, ys = w.centre_xy
        sr, sc = O.source_pixel(w)
        rec['valid_fraction_window'] = float(w.valid.mean())
        rec['centre_pixel_valid'] = bool(w.valid[int(round(sr)), int(round(sc))])
        inst = []
        for i in detect_full(w, w.rad):
            if i['cluster_size'] <= 13:
                continue
            hx, hy = xs + i['origin_dx_m'] + 30.0, ys + i['origin_dy_m'] - 30.0       # MAPL +0.5 px convention
            p = Point(*to_site(hx, hy))
            dsite = 0.0 if siteu.contains(p) else siteu.distance(p)
            if dsite > 2000.0:
                continue
            j = inst_rec(i)
            j.update({'head_site_xy': [p.x, p.y], 'in_3_1': bool(c31u.contains(p)), 'in_site': bool(siteu.contains(p)),
                      'dist_to_3_1_m': float(c31u.distance(p)), 'dist_to_site_m': float(dsite),
                      'hull_mask_site': [list(to_site(xs + a, ys + bb)) for a, bb in i['hull_mask']]})
            inst.append(j)
        u, v = era5_uv(cen.y, cen.x, float(t_ms))
        rec.update({'era5_u10': u, 'era5_v10': v, 'era5_U10': math.hypot(u, v), 'era5_downwind_deg': math.degrees(math.atan2(u, v)) % 360,
                    'S4_instances_within_2km_of_site': inst})
        recs.append(rec)
        print(utc, round(lst, 1), rec.get('S3_mask', {}).get('n_pixels'), len(inst), flush=True)
        json.dump({'c31_area_km2': c31u.area / 1e6, 'site_area_km2': siteu.area / 1e6, 'scenes': recs},
                  open(os.path.join(OUT, 'pb6_sudokwon.json'), 'w'), indent=0)


if __name__ == '__main__':
    main()
