"""E-target 2: registered other-source assets around the 38 E-target facilities (queried once, hashed before any design use).

Sources (rights checked, KB `omara2023_ogim`, `artifact_sector_label_layers`):
- OGIM, Earth Engine EDF/OGIM/current (CC BY 4.0; O'Mara et al. 2023 ESSD). Point features of every category except
  'OIL AND NATURAL GAS PIPELINES' (line infrastructure has no point position; C). Status is recorded, not filtered (C).
- Climate TRACE v6 asset centroids already in the project (CC BY 4.0): solid-waste-disposal (other landfills) and coal-mining
  (data/interim/step0/ct_*.csv, queried 2026-10-09).
Region: R_s = support (⑤ outline or 500 m disc) buffered by 2 km, the PB4 selection region of the ③ model (D). Assets inside the
support itself are listed but marked `inside_support` (they cannot be separated from the site source by position; C).
Output: data/interim/etarget2/inventory.json with query date, collection id, counts and SHA-256 of the asset list.
"""
import csv, datetime, hashlib, json, os, sys
import numpy as np
import pyproj
from shapely.geometry import Point, mapping
from shapely.ops import transform
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_generate as G                 # noqa: E402

OUT = os.path.join(ROOT, 'data', 'interim', 'etarget2')
S0 = os.path.join(ROOT, 'data', 'interim', 'step0')
OGIM_ID = 'EDF/OGIM/current'


def main():
    import ee
    ee.Initialize()
    os.makedirs(OUT, exist_ok=True)
    facs = G.load_facilities()
    ct = {s: list(csv.DictReader(open(os.path.join(S0, f)))) for s, f in
          (('ct_landfill', 'ct_solid-waste-disposal.csv'), ('ct_coal', 'ct_coal-mining.csv'))}
    og = ee.FeatureCollection(OGIM_ID).filter(ee.Filter.neq('CATEGORY', 'OIL AND NATURAL GAS PIPELINES'))
    res = {}
    for f in facs:
        to_ll = pyproj.Transformer.from_crs(f.crs, 'EPSG:4326', always_xy=True).transform
        to_xy = pyproj.Transformer.from_crs('EPSG:4326', f.crs, always_xy=True).transform
        reg_ll = transform(to_ll, f.region)
        assets = []
        q = og.filterBounds(ee.Geometry(mapping(reg_ll)))
        feats = q.getInfo()['features']
        for x in feats:
            if x['geometry']['type'] != 'Point':
                continue
            lon, lat = x['geometry']['coordinates'][:2]
            xy = to_xy(lon, lat)
            if not f.region.contains(Point(xy)):
                continue
            p = x['properties']
            assets.append({'source': 'OGIM', 'id': str(p.get('OGIM_ID')), 'category': p.get('CATEGORY'),
                           'status': p.get('OGIM_STATUS'), 'lon': lon, 'lat': lat, 'xy': list(xy)})
        for s, rows in ct.items():
            for r in rows:
                lon, lat = float(r['lon']), float(r['lat'])
                x0, y0, x1, y1 = reg_ll.bounds
                if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                    continue
                xy = to_xy(lon, lat)
                if f.region.contains(Point(xy)):
                    assets.append({'source': s, 'id': r['id'], 'category': r['asset_type'], 'status': None, 'name': r['name'],
                                   'lon': lon, 'lat': lat, 'xy': list(xy)})
        for a in assets:
            P = Point(a['xy'])
            a['inside_support'] = bool(f.geom.contains(P))
            a['dist_to_support_m'] = float(f.geom.distance(P))
        n_out = sum(not a['inside_support'] for a in assets)
        res[f.sid] = {'name': f.name, 'support': f.support, 'n_valid_overpasses': len(f.ops), 'n_assets': len(assets),
                      'n_outside_support': n_out, 'n_ogim_features_raw': len(feats), 'assets': assets}
        print(f'{f.sid} {f.name[:28]:28s} ops={len(f.ops):3d} assets={len(assets):4d} outside={n_out:4d}', flush=True)
    blob = json.dumps(res, sort_keys=True).encode()
    out = {'query_date': datetime.date.today().isoformat(), 'ogim_collection': OGIM_ID, 'ogim_licence': 'CC BY 4.0',
           'climate_trace_files': ['ct_solid-waste-disposal.csv', 'ct_coal-mining.csv'], 'climate_trace_licence': 'CC BY 4.0',
           'region': 'support buffered by 2 km (R_s)', 'sha256_assets': hashlib.sha256(blob).hexdigest(), 'facilities': res}
    json.dump(out, open(os.path.join(OUT, 'inventory.json'), 'w'), indent=1)
    print('facilities with >=1 asset outside the support:', sum(v['n_outside_support'] > 0 for v in res.values()), 'of', len(res))


if __name__ == '__main__':
    main()
