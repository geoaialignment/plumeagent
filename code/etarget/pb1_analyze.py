"""PB1-PB3 analysis (research/physical_basis/20261102/REGISTRATION.md). Usage: python pb1_analyze.py <pb1_dir> <out_dir>

Origin estimators of one instance (east/north metres from the true source; d = downwind unit vector of the injection):
  head   MAPL head point, pixel convention corrected (+30 m E, -30 m N; the frozen code omits MAPL's +0.5 px)
  up_oc  upwind end of the origin component: the hull vertex with the smallest projection on d (the 'upwind end of the mask'
         origin rule of zhang2026_wavelet_plume_masking; 'most upwind enhanced pixel' of dogniaux2025, without its analyst step)
  up_m   the same on the full instance mask
The instance per injection is the qualifying instance (cluster_size > 13) with the nearest head point within 2 km (v5 D3 rule).
Intervals: cluster bootstrap over the 36 backgrounds (field2007_cluster_bootstrap), 5,000 resamples, percentile 95 %.
"""
import glob, json, math, os, sys
from collections import defaultdict
import numpy as np

NB = int(os.environ.get('PB_NB', '5000'))
CORR = np.array([30.0, -30.0])
EST = ('head', 'up_oc', 'up_m')
RADII = (300.0, 500.0, 2000.0)


def unit(dir_deg):
    t = math.radians(dir_deg)
    return np.array([math.sin(t), math.cos(t)]), np.array([math.cos(t), -math.sin(t)])   # downwind d, cross n (d rotated 90 cw)


def points(inst, d):
    h = np.array([inst['origin_dx_m'], inst['origin_dy_m']]) + CORR
    out = {'head': h}
    for k, key in (('up_oc', 'hull_oc'), ('up_m', 'hull_mask')):
        H = np.asarray(inst.get(key) or [], float)
        out[k] = H[np.argmin(H @ d)] if len(H) else h
    return out


def load(pb1):
    recs = []
    for f in sorted(glob.glob(os.path.join(pb1, 'libop_*__bg__*.jsonl'))):
        cell, bg = os.path.basename(f)[:-6].split('__bg__')
        tr, u = cell.split('_')[1], float(cell.split('_u')[1])
        for l in open(f):
            r = json.loads(l)
            d, n = unit(r['dir'])
            q = [i for i in r['instances'] if i['cluster_size'] > 13]
            pts = [points(i, d) for i in q]
            near = None
            if q:
                dist = [np.hypot(*p['head']) for p in pts]
                k = int(np.argmin(dist))
                if dist[k] <= 2000.0:
                    near = pts[k]
            recs.append({'tr': tr, 'u': u, 'bg': bg, 'Q': r['Q'], 'dir': r['dir'], 'd': d, 'n': n, 'pts': pts, 'near': near})
    return recs


def boot(vals_by_bg, stat, rng):
    bgs = sorted(vals_by_bg)
    full = stat(np.concatenate([vals_by_bg[b] for b in bgs])) if bgs else np.nan
    bs = []
    for _ in range(NB):
        pick = rng.choice(len(bgs), len(bgs))
        x = np.concatenate([vals_by_bg[bgs[i]] for i in pick])
        if len(x):
            bs.append(stat(x))
    bs = np.asarray(bs)
    return float(full), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], float(np.std(bs, ddof=1))


def summarise(recs, rng):
    out = {}
    groups = defaultdict(list)
    for r in recs:
        groups[(r['tr'], r['u'], 'all')].append(r); groups[(r['tr'], r['u'], round(r['Q'], 1))].append(r)
        groups[(r['tr'], 'all', 'all')].append(r)
    for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        det = [r for r in rs if r['near'] is not None]
        g = {'n_inj': len(rs), 'n_det2km': len(det)}
        for e in EST:
            byb = defaultdict(list)
            for r in det:
                v = r['near'][e]; byb[r['bg']].append([v @ r['d'], v @ r['n'], np.hypot(*v)])
            byb = {b: np.asarray(v) for b, v in byb.items()}
            if not byb:
                continue
            g[e] = {'median_along': boot(byb, lambda x: np.median(x[:, 0]), rng),
                    'median_cross': boot(byb, lambda x: np.median(x[:, 1]), rng),
                    'median_abs': boot(byb, lambda x: np.median(x[:, 2]), rng),
                    'q90_abs': boot(byb, lambda x: np.percentile(x[:, 2], 90), rng),
                    'share_within': {str(int(R)): boot(byb, lambda x, R=R: np.mean(x[:, 2] <= R), rng) for R in RADII}}
            if key[1] == 'all' and key[2] == 'all':
                A = np.concatenate([v for v in byb.values()])
                ang = np.arctan2(A[:, 1], A[:, 0])                    # angle from the downwind axis
                V = float(np.sqrt(2 * len(ang)) * np.mean(np.cos(ang)))   # V-test statistic u = sqrt(2n) V/n (Durand & Greenwood 1958)
                g[e]['vtest_u'] = V
                g[e]['ecdf_abs_m'] = np.round(np.sort(A[:, 2]), 1).tolist()
        out['|'.join(map(str, key))] = g
    return out


def assoc(recs, offsets, R, est, rng, n_ang=36):
    """PB3: P(any qualifying instance's origin estimate within R of the reference point), source at offset s from the reference,
    bearing of s relative to the downwind direction uniform (36-point quadrature)."""
    res = {}
    angs = np.radians(np.arange(n_ang) * 360.0 / n_ang)
    for tr in sorted({r['tr'] for r in recs}):
        for s in offsets:
            byb = defaultdict(list)
            for r in recs:
                if r['tr'] != tr:
                    continue
                P = np.asarray([p[est] for p in r['pts']]) if r['pts'] else np.zeros((0, 2))
                hit = []
                for a in angs:
                    ref = -s * (np.cos(a) * r['d'] + np.sin(a) * r['n'])     # reference point relative to the source
                    hit.append(bool(len(P)) and bool((np.hypot(*(P - ref).T) <= R).any()))
                byb[r['bg']].append(np.mean(hit))
            byb = {b: np.asarray(v) for b, v in byb.items()}
            res[f'{tr}|{s:.0f}'] = boot(byb, np.mean, rng)
    return res


def main(pb1, out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261102)
    recs = load(pb1)
    S = summarise(recs, rng)
    json.dump(S, open(os.path.join(out, 'pb1_summary.json'), 'w'))
    lines = []
    for k, g in S.items():
        if k.endswith('|all') and ('|all|' in k or k.count('all') == 1):
            for e in EST:
                if e in g:
                    x = g[e]
                    lines.append(f"{k:22s} {e:5s} det {g['n_det2km']}/{g['n_inj']}  along {x['median_along'][0]:7.0f} {np.round(x['median_along'][1])}  "
                                 f"cross {x['median_cross'][0]:6.0f} {np.round(x['median_cross'][1])}  |e| {x['median_abs'][0]:6.0f}  q90 {x['q90_abs'][0]:6.0f}  "
                                 f"<=500 {x['share_within']['500'][0]:.2f}" + (f"  V-u {x['vtest_u']:.1f}" if 'vtest_u' in x else ''))
    open(os.path.join(out, 'pb1_summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    off = json.loads(os.environ.get('PB3_OFFSETS', '[0, 250, 500, 750]'))
    A = {f'{e}|R{int(R)}': assoc(recs, off, R, e, rng) for e in ('head', 'up_oc') for R in (300.0, 500.0)}
    json.dump(A, open(os.path.join(out, 'pb3_assoc.json'), 'w'), indent=0)
    for k, v in A.items():
        print(k, {kk: round(vv[0], 3) for kk, vv in v.items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
