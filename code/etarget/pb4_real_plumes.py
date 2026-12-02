"""PB4 step 2: pre-cut-off MAPL catalog plumes near the OSM landfill outlines, with ERA5 wind and the mask hull
(research/physical_basis/20261102/REGISTRATION.md, PB4).

- Plumes: MAPL-EMIT plume images (Earth Engine, CC BY 4.0) with time_start before 2025-06-10 (v5 cut-off) and head within 2 km of
  the site outline (union of the OSM landfill polygons kept for the site).
- Mask: plume_probability >= 0.4 (released default threshold, batchu2026_mapl_emit) on the plume image's own 60 m grid; stored as the
  convex hull of pixel centres (enough to recompute the upwind end for any wind direction).
- Wind: ERA5 hourly 10 m u, v (ECMWF/ERA5/HOURLY), bilinear in space, linear in time between the two bracketing hours
  (EMIT operational practice: nearest grid points at the two nearest times, brodrick2025_emit_ghg_atbd).
Output: data/interim/physical_basis/pb4_plumes.json
"""
import json, math, os, sys, time
import numpy as np
import ee, pyproj
from shapely.geometry import Polygon, MultiPolygon, Point, mapping
from shapely.ops import unary_union, transform as shp_transform
from scipy.spatial import ConvexHull
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, 'data', 'interim', 'physical_basis')
CUT_MS = 1749513600000          # 2025-06-10T00:00:00Z
R_M = 2000.0
ee.Initialize(project=json.load(open(os.path.expanduser('~/.config/earthengine/credentials')))['project'])
PL = ee.ImageCollection('projects/climate-and-sustainability/assets/ghg/emit/mapl_emit_plumes_v1_0')
ERA = ee.ImageCollection('ECMWF/ERA5/HOURLY')


def utm_for(lat, lon):
    z = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + z if lat >= 0 else 32700 + z}"


def site_geometry(site):
    polys = []
    for p in site['polygons']:
        for k, ring in enumerate(p['outer']):
            holes = p['inner'] if k == 0 else []
            g = Polygon(ring, holes)
            polys.append(g if g.is_valid else g.buffer(0))
    return unary_union(polys) if polys else None


def era5_uv(lat, lon, t_ms):
    h0 = math.floor(t_ms / 3.6e6) * 3.6e6
    w = (t_ms - h0) / 3.6e6
    pt = ee.Geometry.Point([lon, lat])
    out = []
    for h in (h0, h0 + 3.6e6):
        im = ERA.filterDate(ee.Date(h), ee.Date(h).advance(1, 'hour')).first() \
            .select(['u_component_of_wind_10m', 'v_component_of_wind_10m']).resample('bilinear')
        out.append(im.reduceRegion(ee.Reducer.first(), pt, 1000))
    a, b = ee.List(out).getInfo()
    u = (1 - w) * a['u_component_of_wind_10m'] + w * b['u_component_of_wind_10m']
    v = (1 - w) * a['v_component_of_wind_10m'] + w * b['v_component_of_wind_10m']
    return u, v


def mask_hull(img_info, img_id, head_ll):
    b = img_info['bands'][0]
    tr = b['crs_transform']; W, H = b['dimensions']
    grid = {'crsCode': b['crs'], 'affineTransform': {'scaleX': tr[0], 'shearX': tr[1], 'translateX': tr[2], 'shearY': tr[3],
                                                      'scaleY': tr[4], 'translateY': tr[5]}, 'dimensions': {'width': W, 'height': H}}
    for k in range(5):
        try:
            arr = ee.data.computePixels({'expression': ee.Image(img_id).select(['plume_probability', 'origin_probability']),
                                         'fileFormat': 'NUMPY_NDARRAY', 'grid': grid})
            break
        except Exception:
            if k == 4:
                raise
            time.sleep(5 * (k + 1))
    pp = np.asarray(arr['plume_probability'], float)
    mall = np.isfinite(pp) & (pp >= 0.4)
    # amendment A2: the instance is the connected component of the >= 0.4 mask that contains the head pixel (nearest component if
    # none does), as observation.detect does for its origin component; the whole-image mask is not one plume
    from scipy import ndimage
    lab, nl = ndimage.label(mall)
    hx, hy = pyproj.Transformer.from_crs('EPSG:4326', b['crs'], always_xy=True).transform(*head_ll)
    hc, hr = int((hx - tr[2]) // tr[0]), int((hy - tr[5]) // tr[4])
    if 0 <= hr < lab.shape[0] and 0 <= hc < lab.shape[1] and lab[hr, hc] > 0:
        m = lab == lab[hr, hc]
    elif nl:
        rr, cc = np.nonzero(lab); k = int(np.argmin((rr - hr) ** 2 + (cc - hc) ** 2)); m = lab == lab[rr[k], cc[k]]
    else:
        m = mall
    r, c = np.nonzero(m)
    if not r.size:
        return b['crs'], [], 0, 0
    x = tr[2] + (c + 0.5) * tr[0]; y = tr[5] + (r + 0.5) * tr[4]
    pts = np.unique(np.stack([x, y], 1), axis=0)
    if len(pts) >= 3:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except Exception:
            pass
    return b['crs'], [[float(a), float(bb)] for a, bb in pts], int(m.sum()), int(mall.sum())


def main():
    sites = json.load(open(os.path.join(D, 'osm', 'outlines_raw.json')))
    outp = os.path.join(D, 'pb4_plumes.json')
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for sid, s in sites.items():
        if sid in res:
            continue
        g = site_geometry(s)
        if g is None or g.is_empty:
            res[sid] = {'status': 'no_osm_outline', 'plumes': []}
            continue
        crs = utm_for(s['catalog_lat'], s['catalog_lon'])
        fwd = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
        gu = shp_transform(fwd, g)
        region = ee.Geometry(mapping(g)).buffer(R_M)
        col = PL.filterBounds(region).filter(ee.Filter.lt('time_start', CUT_MS))
        infos = col.toList(500).getInfo()
        plumes = []
        for info in infos:
            p = info['properties']
            lat, lon = float(p['plume_head_lat']), float(p['plume_head_lon'])
            hx, hy = fwd(lon, lat)
            dist = gu.exterior.distance(Point(hx, hy)) if isinstance(gu, Polygon) else gu.boundary.distance(Point(hx, hy))
            inside = gu.contains(Point(hx, hy))
            if not inside and dist > R_M:
                continue
            u, v = era5_uv(lat, lon, float(p['time_start']))
            icrs, hull, npx, npx_all = mask_hull(info, info['id'], (lon, lat))
            to_site = pyproj.Transformer.from_crs(icrs, crs, always_xy=True).transform
            hull_site = [list(to_site(a, b)) for a, b in hull]
            plumes.append({'id': info['id'], 'time_start': p['time_start'], 'head_lat': lat, 'head_lon': lon, 'head_xy': [hx, hy],
                           'inside': bool(inside), 'dist_to_outline_m': float(dist), 'cluster_size': p.get('cluster_size'),
                           'confidence': p.get('confidence'), 'ee_asset_id': p.get('ee_asset_id'), 'u10': u, 'v10': v,
                           'mask_px': npx, 'mask_px_all': npx_all, 'hull_xy': hull_site})
        c = gu.centroid
        res[sid] = {'status': 'ok', 'crs': crs, 'area_km2': gu.area / 1e6, 'centroid_xy': [c.x, c.y],
                    'outline_utm': mapping(gu), 'catalog_xy': list(fwd(s['catalog_lon'], s['catalog_lat'])),
                    'n_polygons': len(s['polygons']), 'og_flag': s['og'], 'plumes': plumes}
        json.dump(res, open(outp + '.tmp', 'w')); os.replace(outp + '.tmp', outp)
        print(sid, f"{gu.area / 1e6:.3f} km2", len(plumes), 'plumes', flush=True)


if __name__ == '__main__':
    main()
