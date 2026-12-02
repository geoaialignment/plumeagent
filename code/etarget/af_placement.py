"""Stage 1 §4 active-face (AF) patch placement rule and its check (reviews S4-2, Codex-S1 F05, Codex-S2 M03/m01/m03, Codex-S3 R01, S6).
AF scenarios: the 8 open landfills of omidi2025 Table S1 (SI), each a measured pair (active-face share of site emission, from the
median-based 'Contribution (%)'; active-face polygon area, 'Area ha'). The pairs are used as given (M, cited); using an emission share
as a head share is C.
Placement rule (C):
- The square patch (area A, side sqrt(A)) is aligned with the facility's mean downwind vector d (x-aligned if d = 0).
- Feasible centres F: the outline minus the union, over every boundary segment s (exterior and hole rings, all parts), of the convex
  hull of s (+) K, K the square at that orientation; only positive-area polygon parts are kept. This is the closure of the set of
  centres whose square lies strictly inside the outline (no arc approximation). Placements possible only by touching the boundary
  (feasible centres forming only points or lines) are excluded (C, review Codex-S4 M01); None means no positive-area feasible set.
- Coordinates are taken relative to the outline centroid.
- Levels: 'centre' = the point of F nearest the centroid (shapely nearest_points); 'upwind' / 'downwind' = the vertex of F with the
  smallest / largest projection on d. A linear function on a polygon attains its extremes at vertices. Projections within 1 um of the
  extreme count as tied (numerical precision of the polygon operations in centroid-relative metres; C) and go to the smallest
  cross-wind coordinate.
- d = 0: 'centre' only. F is None (no positive-area part): the (facility, scenario, bearing) cell is infeasible, not generated, and counted.
Check over every E-target outline x 8 scenarios x 36 bearings (10 deg; C) x levels: the square is built and tested with
geom.contains on the original coordinates; each up/down pick is compared with a 1 m sampling of F's boundary (independent of the vertex
search); picks are recomputed on the outline translated to its centroid.
Usage: envs/mapl/bin/python experiments/stage1/af_placement.py -> research/stage1/20261103/af_placement.json
"""
import json, os
import numpy as np
from shapely import affinity
from shapely.geometry import shape, Polygon, MultiPoint, Point
from shapely.ops import nearest_points, unary_union
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# omidi2025 SI Table S1, Active Face rows: LF id -> (contribution, area ha)
OMIDI_AF = {'LF2': (0.568, 8.42), 'LF8': (0.748, 6.65), 'LF9': (0.922, 4.17), 'LF10': (0.896, 21.48),
            'LF3': (0.375, 5.64), 'LF4': (0.289, 14.79), 'LF5': (0.536, 12.95), 'LF7': (0.549, 3.16)}
TIE_M = 1e-6


def corners(area_m2, d):
    h = np.sqrt(area_m2) / 2.0
    u = d / np.linalg.norm(d) if np.any(d) else np.array([1.0, 0.0]); n = np.array([-u[1], u[0]])
    return np.array([h * (sx * u + sy * n) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def square(centre, area_m2, d):
    return Polygon(np.asarray(centre) + corners(area_m2, d))


def rings(geom):
    for g in (geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]):
        yield np.asarray(g.exterior.coords)
        for r in g.interiors:
            yield np.asarray(r.coords)


def feasible(geom, area_m2, d):
    K = corners(area_m2, d)
    hulls = [MultiPoint(np.vstack([a + K, b + K])).convex_hull for R in rings(geom) for a, b in zip(R[:-1], R[1:])]
    F = geom.difference(unary_union(hulls))
    parts = [p for p in (F.geoms if hasattr(F, 'geoms') else [F]) if p.geom_type == 'Polygon' and p.area > 0]
    return unary_union(parts) if parts else None


def place(geom, area_m2, d):
    g0 = np.asarray(geom.centroid.coords[0])
    gl = affinity.translate(geom, -g0[0], -g0[1])
    F = feasible(gl, area_m2, d)
    if F is None:
        return None
    c = nearest_points(F, Point(0, 0))[0]
    out = {'centre': [c.x + g0[0], c.y + g0[1]]}
    if not np.any(d):
        return out
    u = d / np.linalg.norm(d); n = np.array([-u[1], u[0]])
    V = np.vstack([np.asarray(p.exterior.coords) for p in (F.geoms if F.geom_type == 'MultiPolygon' else [F])])
    pr, cr = V @ u, V @ n
    lo = np.nonzero(pr <= pr.min() + TIE_M)[0]; hi = np.nonzero(pr >= pr.max() - TIE_M)[0]
    out['upwind'] = (V[lo[np.argmin(cr[lo])]] + g0).tolist()
    out['downwind'] = (V[hi[np.argmin(cr[hi])]] + g0).tolist()
    return out


def boundary_samples(F, step=1.0):
    pts = []
    for p in (F.geoms if F.geom_type == 'MultiPolygon' else [F]):
        for r in [p.exterior] + list(p.interiors):
            pts += [r.interpolate(t).coords[0] for t in np.arange(0, r.length, step)]
    return np.asarray(pts)


def main():
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    ang = np.radians(np.arange(0, 360, 10.0))
    res, infeasible = {}, []
    n_sq = n_out = n_ext_bad = n_shift_bad = 0; max_out = 0.0; max_shift = 0.0
    for k, v in sorted(T.items()):
        if not k.startswith('z25_') or not v.get('outline_utm'):
            continue
        g = shape(v['outline_utm']); g0 = np.asarray(g.centroid.coords[0]); gs = affinity.translate(g, -g0[0], -g0[1])
        res[k] = {'name': v.get('name'), 'area_ha': g.area / 1e4, 'centroid_inside': bool(g.contains(g.centroid)), 'feasible_bearings': {}}
        for lf, (s, ha) in OMIDI_AF.items():
            A = ha * 1e4; nfeas = 0
            for a in ang:
                d = np.array([np.cos(a), np.sin(a)])
                p = place(g, A, d)
                if p is None:
                    infeasible.append([k, v.get('name'), lf, round(float(np.degrees(a)))]); continue
                nfeas += 1
                u = d; B = boundary_samples(affinity.translate(feasible(gs, A, d), g0[0], g0[1]))
                n_ext_bad += int((B @ u).min() < np.dot(p['upwind'], u) - TIE_M) + int((B @ u).max() > np.dot(p['downwind'], u) + TIE_M)
                ps = place(gs, A, d)
                for lev in p:
                    sh = float(np.max(np.abs(np.asarray(ps[lev]) + g0 - np.asarray(p[lev]))))
                    max_shift = max(max_shift, sh); n_shift_bad += int(sh > TIE_M)
                    sq = square(p[lev], A, d); n_sq += 1
                    if not g.contains(sq):
                        n_out += 1; max_out = max(max_out, sq.difference(g).area)
            res[k]['feasible_bearings'][lf] = nfeas
    out = {'scenarios_omidi2025_TableS1': OMIDI_AF, 'n_outlines': len(res),
           'n_centroid_outside': sum(not r['centroid_inside'] for r in res.values()),
           'n_infeasible_cells': len(infeasible), 'infeasible_by_scenario': {lf: sum(c[2] == lf for c in infeasible) for lf in OMIDI_AF},
           'n_outlines_with_any_infeasible': len({c[0] for c in infeasible}),
           'n_squares_built': n_sq, 'n_squares_not_contained': n_out, 'max_area_outside_m2': max_out,
           'n_up_down_beaten_by_boundary_sample': n_ext_bad, 'n_picks_shifted_over_1um_by_translation': n_shift_bad,
           'max_translation_shift_m': max_shift, 'tie_tolerance_m': TIE_M, 'infeasible_cells': infeasible, 'outlines': res}
    json.dump(out, open(os.path.join(ROOT, 'research', 'stage1', '20261103', 'af_placement.json'), 'w'), indent=1)
    print({k: v for k, v in out.items() if k not in ('outlines', 'infeasible_cells')})


if __name__ == '__main__':
    main()
