"""Stage 1 §3 m_s check through the tool's own path (review S3 minor 4): core.Support (exact polygon R_s, its 2,000 prior points,
seed 20261104) and the tool's head model, for every E-target outline and for the 500 m disc of each E-target facility point (outline centroid, or the Table S3 point projected to the site CRS when no outline),
over 360 bearings (1 deg; C). Reports the number of the 2,000 draws inside R_s (minimum over bearings and facilities).
Usage: envs/mapl/bin/python experiments/stage1/check_ms_tool.py -> research/stage1/20261103/check_ms_tool.json
"""
import json, os, sys
import numpy as np
from shapely.geometry import shape, Point
from pyproj import Transformer
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mapl_twin.attribution import core as K
import osse as O

T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
ang = np.radians(np.arange(360.0)); D = np.stack([np.cos(ang), np.sin(ang)], 1)
res = {}
for k, v in sorted(T.items()):
    if not k.startswith('z25_'):
        continue
    sups = {}
    if v.get('outline_utm'):
        sups['outline'] = K.Support(shape(v['outline_utm']), 20261104)
        pt = shape(v['outline_utm']).centroid
    else:
        pt = Point(*Transformer.from_crs('EPSG:4326', v['crs'], always_xy=True).transform(v['paper_lon'], v['paper_lat']))
    if pt is not None:
        sups['disc_500m'] = K.Support(pt.buffer(K.FIXED_M, 64), 20261104)
    for name, s in sups.items():
        m = O.sel_mass(s, D, s.X, K.MU, K.COV, K.EPS)
        res[f'{k}|{name}'] = int(round(m.min() * len(K.EPS)))
out = {'n_supports': len(res), 'min_inside_of_2000': min(res.values()), 'supports': res}
json.dump(out, open(os.path.join(ROOT, 'research', 'stage1', '20261103', 'check_ms_tool.json'), 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'supports'}, sum(1 for x in res if x.endswith('disc_500m')), 'discs')
