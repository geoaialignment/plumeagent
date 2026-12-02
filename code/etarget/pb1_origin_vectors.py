"""PB1: origin-error vectors of the released MAPL-EMIT detector for LES plumes injected into real EMIT windows
(research/physical_basis/20261102/REGISTRATION.md, PB1 and PB3).

Same chain and the same common random numbers as the v5 paired tables (experiments/agent_study/build_tables_crn.py, frozen):
observation.detect, injection.place_column / inject, SEED 20261012, Q grid geomspace(150, 12000, 7), N_DRAW 2, the 36 KO8x
backgrounds. The only change is what is written: every instance with cluster_size > 13 is kept with its east/north offset from the
true source (origin_dx_m, origin_dy_m), not only its distance. For the 'libop' point cells this reproduces the v5 D12 records draw
for draw, which is checked in pb1_check_repro.py before the vectors are used.

Cells (operational library, the estimator's tables: 3600-10800 s, seeds 1-2):
  libop_pt_u<U>  tracer 'pt'  (point source)
  libop_ar_u<U>  tracer 'ar'  (275 m area source; its centre is 20 m north of the point source in LES coordinates, recorded)
Baselines: each window once without injection (all instances kept), for the false-instance density (PB2).
Usage: WORKER=k NWORKERS=n python pb1_origin_vectors.py <out_dir>
"""
import hashlib, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mapl_twin.agent_tools import observation as O, injection as I, les as L

SEED = 20261012
QGRID = np.geomspace(150.0, 12000.0, 7)
N_DRAW = 2
T_LO, T_HI = 3600.0, 10800.0
LIB = os.path.join(ROOT, 'data', 'les', 'library_40m')
WINDS = (0.86, 1.79, 2.80, 4.26, 6.96)
CELLS = [{'cell_id': f'libop_{tr}_u{u:.2f}', 'tracer': tr, 'u': u,
          'case_dirs': [os.path.join(LIB, f'u{u:.2f}_s{s}') for s in (1, 2)]} for tr in ('pt', 'ar') for u in WINDS]


def load_cell(c):
    reals, src, dx = [], None, None
    for cd in c['case_dirs']:
        a, t, dx = L.columns(cd, c['tracer'], spinup=T_LO)
        keep = [i for i, ti in enumerate(t) if T_LO <= ti <= T_HI]
        reals.append(a[keep]); src = L.source_index(cd)
    return reals, src, dx


def draw(bg_key, q, k):   # identical to build_tables_crn.draw
    h = hashlib.sha256(f'{SEED}|{bg_key}|{q:.3f}|{k}'.encode()).hexdigest()
    rng = np.random.default_rng(int(h[:16], 16))
    return float(rng.uniform(0, 360)), float(rng.uniform(0, 1)), float(rng.uniform(0, 1))


def _hull(rows, cols, w):
    """Convex-hull vertices (east, north metres from the window centre point) of mask pixel centres, MAPL's (col + 0.5, row + 0.5)
    convention. The extreme point of a pixel set in any direction is a hull vertex, so the upwind end of the mask for any wind
    direction can be recomputed later without storing the mask."""
    from scipy.spatial import ConvexHull
    xs, ys = w.centre_xy
    e = w.x0 + (cols + 0.5) * w.sx - xs
    n = w.y0 + (rows + 0.5) * w.sy - ys
    pts = np.unique(np.stack([e, n], 1), axis=0)
    if len(pts) >= 3:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except Exception:   # collinear pixel set: keep the two ends
            pass
    return [[round(float(a), 1), round(float(b), 1)] for a, b in pts]


def detect_full(w, rad):
    """observation.detect (frozen) plus, per instance, the hull of the full mask and of the origin component. The instance list,
    order and every value that observation.detect returns are produced by the same code path (checked by gate G-R)."""
    from scipy import ndimage
    mask = w.valid.astype(np.uint8)[..., None]
    _, _, _, _, dedup = O._inference().run_inference(
        l1b_radiance=rad, sun_zenith=w.sza, sensor_zenith=w.vza, crosstrack_ids=w.xtrack, epsg=w.crs,
        geotransform=(w.x0, w.sx, 0.0, w.y0, 0.0, w.sy), mask=mask, window_fn=np.hanning)
    out = []
    xs, ys = w.centre_xy
    for p in dedup or []:
        hp = p.head_point_px
        hx, hy = w.x0 + hp.x * w.sx, w.y0 + hp.y * w.sy        # frozen v5 convention (no +0.5), as observation.detect
        m = p.binary_mask.astype(bool); conc = p.raster[..., 0]
        bx0, by0, bx1, by1 = p.plume_bbox_px
        lab, _ = ndimage.label(m)
        hr, hc = int(round(hp.y - by0)), int(round(hp.x - bx0))
        if 0 <= hr < lab.shape[0] and 0 <= hc < lab.shape[1] and lab[hr, hc] > 0:
            oc = lab == lab[hr, hc]
        else:
            rr, cc = np.nonzero(lab)
            k = int(np.argmin((rr - hr) ** 2 + (cc - hc) ** 2)) if rr.size else None
            oc = lab == lab[rr[k], cc[k]] if k is not None else np.zeros_like(m)
        n_oc = int(oc.sum())
        rm, cm = np.nonzero(m); ro, co = np.nonzero(oc)
        out.append({'cluster_size': int(p.cluster_size), 'origin_dist_m': float(np.hypot(hx - xs, hy - ys)),
                    'origin_dx_m': float(hx - xs), 'origin_dy_m': float(hy - ys), 'n_px': int(m.sum()),
                    'ime_v4': float(conc[m].sum()), 'n_px_oc': n_oc, 'ime_v4_oc': float(conc[oc].sum()),
                    'peak_v4_oc': float(conc[oc].max()) if n_oc else None,
                    'touches_edge': bool(bx0 <= 0 or by0 <= 0 or bx1 >= O.N or by1 >= O.N),
                    'hull_mask': _hull(rm + by0, cm + bx0, w) if rm.size else [],
                    'hull_oc': _hull(ro + by0, co + bx0, w) if ro.size else []})
    return out


def inst_rec(i):
    return {k: i[k] for k in ('cluster_size', 'origin_dist_m', 'origin_dx_m', 'origin_dy_m', 'n_px', 'ime_v4', 'n_px_oc',
                              'ime_v4_oc', 'peak_v4_oc', 'touches_edge', 'hull_mask', 'hull_oc')}


def write(path, recs):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.tmp')
    with open(tmp, 'w') as f:
        for x in recs:
            f.write(json.dumps(x) + '\n')
    os.replace(tmp, path)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    only = os.environ.get('PB1_CELLS')
    cells = [c for c in CELLS if not only or c['cell_id'] in only.split(',')]
    bgs = sorted(json.load(open(os.path.join(ROOT, 'data', 'interim', 'agent_study', 'tables_ko8x', 'backgrounds.json'))),
                 key=lambda b: b['key'])
    if os.environ.get('PB1_BGS'):
        bgs = [b for b in bgs if b['key'] in os.environ['PB1_BGS'].split(',')]
    cols = {}
    wk, nw = int(os.environ.get('WORKER', '0')), int(os.environ.get('NWORKERS', '1'))
    for b in bgs[wk::nw]:
        todo = [c for c in cells if not os.path.exists(os.path.join(out_dir, f"{c['cell_id']}__bg__{b['key']}.jsonl"))]
        base_p = os.path.join(out_dir, f"baseline__bg__{b['key']}.jsonl")
        if not todo and os.path.exists(base_p):
            continue
        r = b['row']
        w = O.fetch_window(r['l1b_asset'], r['crs'], r['transform'], float(r['pseudo_lat']), float(r['pseudo_lon']), key=b['key'])
        if not os.path.exists(base_p):
            write(base_p, [{'bg': b['key'], 'sigma': b['sigma'], 'valid_fraction': float(w.valid.mean()),
                            'instances': [inst_rec(i) for i in detect_full(w, w.rad)]}])
        for c in todo:
            p = os.path.join(out_dir, f"{c['cell_id']}__bg__{b['key']}.jsonl")
            if os.path.exists(p):
                continue
            if c['cell_id'] not in cols:
                cols[c['cell_id']] = load_cell(c)
            reals, src, dx = cols[c['cell_id']]
            recs = []
            for q in QGRID:
                for k in range(N_DRAW):
                    ang, u, v = draw(b['key'], q, k)
                    real = reals[min(int(v * len(reals)), len(reals) - 1)]
                    snap = min(int(u * real.shape[0]), real.shape[0] - 1)
                    enh = I.kg_m2_to_ppm_m(I.place_column(real[snap] * q / 3600.0, dx, src, O.N, O.source_pixel(w), ang))
                    inst = detect_full(w, I.inject(w.rad, w.valid, enh, w.sza, w.vza))
                    recs.append({'Q': float(q), 'draw': k, 'dir': ang, 'u': u, 'real': int(v * len(reals)), 'snap': snap,
                                 'sigma': b['sigma'], 'enh_max_ppm_m': float(enh.max()),
                                 'instances': [inst_rec(i) for i in inst]})
            write(p, recs)
            print(time.strftime('%H:%M:%S'), c['cell_id'], b['key'], 'done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
