"""Positive control and audit for et2_inventory.py (reviews E2D1 M6, Codex 11). Read-only Earth Engine queries.
1. Collection size and property names. 2. A known O&G region (Permian Basin box, Midland TX) with the same filters: must be > 0.
3. Per facility: unfiltered (all categories, all geometry types) count in a bounding box 1 km larger than R_s, and geometry types.
Output: data/interim/etarget2/inventory_control.json"""
import json, os, sys, datetime
import pyproj
from shapely.ops import transform
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_generate as G
import ee
ee.Initialize()
fc = ee.FeatureCollection('EDF/OGIM/current')
out = {'date': datetime.date.today().isoformat(), 'collection_size': fc.size().getInfo(),
       'property_names': fc.first().propertyNames().getInfo()}
box = ee.Geometry.Rectangle([-102.3, 31.8, -101.9, 32.1])
nonpipe = fc.filter(ee.Filter.neq('CATEGORY', 'OIL AND NATURAL GAS PIPELINES'))
out['control_permian_all'] = fc.filterBounds(box).size().getInfo()
out['control_permian_nonpipeline'] = nonpipe.filterBounds(box).size().getInfo()
fac = {}
for f in G.load_facilities():
    to_ll = pyproj.Transformer.from_crs(f.crs, 'EPSG:4326', always_xy=True).transform
    x0, y0, x1, y1 = transform(to_ll, f.region.buffer(1000.0)).bounds
    q = fc.filterBounds(ee.Geometry.Rectangle([x0, y0, x1, y1]))
    n = q.size().getInfo()
    fac[f.sid] = {'name': f.name, 'bbox_all_categories': n,
                  'geometry_types': q.aggregate_array('.geo').map(lambda g: ee.Geometry(g).type()).distinct().getInfo() if n else []}
    print(f.sid, f.name[:25], n, flush=True)
out['facilities'] = fac
json.dump(out, open(os.path.join(ROOT, 'data', 'interim', 'etarget2', 'inventory_control.json'), 'w'), indent=1)
print({k: out[k] for k in ('collection_size', 'control_permian_all', 'control_permian_nonpipeline')},
      'facilities with any feature in bbox:', sum(v['bbox_all_categories'] > 0 for v in fac.values()))
