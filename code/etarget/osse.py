"""③ rule-arm OSSE (research/rule_arm_osse/20261103/REGISTRATION.md, with amendment A1). Usage: python osse.py run | sudokwon | analyze
Estimator and data from the environment (efit.py): EFIT_SRC, EFIT_EST (head | up_m), EFIT_LST; model file efit_<TAG>.json.
DGM-R3 (A1): as DGM-R, the site error drawn from the U10-tertile fit that matches the drawn U10; methods keep the pooled model.

DGM-R  site heads = x* + b d + N(0, R(d) diag(sa^2, sc^2) R(d)^T), x* uniform in the outline, one x* per replicate; other-source
       heads uniform over R_s with probability pi (E-fit, efit.json 'pooled'); N_s heads per replicate = the site's PB4 count (D);
       d resampled from the site's own ERA5 downwind directions (D).
DGM-T  as DGM-R, site-head error resampled from the PB1 area-source head vectors (a, c) of the wind cell nearest to the drawn U10.
DGM-Z  (multi-part outlines) as DGM-R, x* uniform in one part chosen with probability proportional to area.
Methods: M-fixed (500 m of the centroid), M-outline (inside), M-PDA (fitted model, uniform-outline prior), M-PDA-twin (Gaussian ML
fit to the twin vectors of the wind cell, i.e. their mean and covariance), M-PDA-zone correct / wrong (prior on one part).
beta = (1 - pi) f(z)/m / [(1 - pi) f(z)/m + pi/|R_s|] (barshalom2009_pdaf Eqs. 37-38 with clutter; m = selection mass in R_s).
"""
import json, os, sys, time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from shapely import contains_xy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import efit as E
ROOT = E.ROOT
OUT, DI = E.OUT, E.DI
NREP = 1000
WINDS = np.array([0.86, 1.79, 2.80, 4.26, 6.96])
NB = 5000


def twin_vectors(est=None):
    est = est or E.EST
    p = os.path.join(DI, f'twin_ar_{est}_vectors.npz')
    if not os.path.exists(p):
        sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
        from pb1_analyze import load
        V = defaultdict(list)
        for r in load(os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'pb1')):
            if r['tr'] == 'ar' and r['near'] is not None:
                v = r['near'][est]; V[r['u']].append([v @ r['d'], v @ r['n']])
        np.savez(p, **{f'{u:.2f}': np.asarray(x) for u, x in V.items()})
    z = np.load(p)
    return {float(k): z[k] for k in z.files}


def uniform_in(geom, n, rng):
    minx, miny, maxx, maxy = geom.bounds
    P = np.zeros((0, 2))
    while len(P) < n:
        Q = np.stack([rng.uniform(minx, maxx, 4 * n + 100), rng.uniform(miny, maxy, 4 * n + 100)], 1)
        P = np.concatenate([P, Q[contains_xy(geom, Q[:, 0], Q[:, 1])]])
    return P[:n]


def gauss_f(Z, d, X, mu, S):
    """mean over prior points X of the 2-D Gaussian density of z - X in the (d, n) frame with mean mu (a, c) and covariance S."""
    n = np.stack([d[:, 1], -d[:, 0]], 1)
    Si = np.linalg.inv(S); det = np.linalg.det(S)
    out = np.empty(len(Z))
    for i in range(len(Z)):
        D = Z[i] - X
        a = D @ d[i] - mu[0]; c = D @ n[i] - mu[1]
        q = Si[0, 0] * a * a + 2 * Si[0, 1] * a * c + Si[1, 1] * c * c
        out[i] = np.exp(-0.5 * q).mean() / (2 * np.pi * np.sqrt(det))
    return out


def sel_mass(site, d, X, mu, S, eps):
    """P(signal head in R_s) for downwind d (one per row), prior points X, error N(mu, S) in the (d, n) frame."""
    L = np.linalg.cholesky(S)
    e = eps @ L.T + mu
    n = np.stack([d[:, 1], -d[:, 0]], 1)
    return np.asarray([site.in_R(X + e[:, :1] * d[i] + e[:, 1:] * n[i]).mean() for i in range(len(d))])


def beta(site, Z, d, X, mu, S, pi, eps):
    f = gauss_f(Z, d, X, mu, S); m = sel_mass(site, d, X, mu, S, eps)
    s = (1 - pi) * f / np.maximum(m, 1e-12)
    return s / (s + pi / site.area_R)


def run_site(args):
    j, dgm = args
    sites = E.load_sites(); s = sites[j]
    F = json.load(open(os.path.join(OUT, f'efit_{E.TAG}.json'))); P = F['pooled']
    b, sa, sc, pi = P['b_m'], P['sigma_a_m'], P['sigma_c_m'], P['pi']
    muR, SR = np.array([b, 0.0]), np.diag([sa ** 2, sc ** 2])
    edges = F['U10_tertile_edges']; TT = [F[f'tertile_{k}'] for k in range(3)]
    TW = twin_vectors()
    TG = {u: (v.mean(0), np.cov(v.T, bias=True)) for u, v in TW.items()}       # Gaussian ML fit per wind cell
    rng = np.random.default_rng([20261103, j, {'R': 0, 'T': 1, 'Z': 2, 'R3': 3}[dgm]])
    eps = E.EPS[:2000]
    Xp = s.X[:2000]                                                          # prior points for the methods
    parts = sorted(s.geom.geoms, key=lambda g: -g.area) if s.geom.geom_type == 'MultiPolygon' else [s.geom]
    if dgm == 'Z' and len(parts) < 2:
        return None
    Xpart = [uniform_in(g, 2000, np.random.default_rng([j, k])) for k, g in enumerate(parts)]
    wpart = np.array([g.area for g in parts]); wpart /= wpart.sum()
    C = np.array(s.geom.centroid.coords[0]); N = len(s.Z)
    recs = []
    for r in range(NREP):
        k = rng.choice(len(s.d), N)
        d = s.d[k]; U = s.U10[k]; n = np.stack([d[:, 1], -d[:, 0]], 1)
        zone = int(rng.choice(len(parts), p=wpart)) if dgm == 'Z' else None
        xs = (uniform_in(parts[zone], 1, rng) if dgm == 'Z' else uniform_in(s.geom, 1, rng))[0]
        y = rng.random(N) >= pi
        if dgm == 'T':
            e = np.stack([TW[float(WINDS[np.argmin(abs(WINDS - u))])][rng.integers(0, len(TW[float(WINDS[np.argmin(abs(WINDS - u))])]))] for u in U])
        elif dgm == 'R3':
            tk = [TT[int(np.searchsorted(edges, u))] for u in U]
            e = rng.standard_normal((N, 2)) * np.array([[t['sigma_a_m'], t['sigma_c_m']] for t in tk]) + np.array([[t['b_m'], 0.0] for t in tk])
        else:
            e = rng.standard_normal((N, 2)) * [sa, sc] + [b, 0.0]
        Zs = xs + e[:, :1] * d + e[:, 1:] * n
        # other-source heads uniform over R_s; site heads falling outside R_s are not selected (PB4 selection)
        Zo = uniform_in(s.region, N, rng)
        Z = np.where(y[:, None], Zs, Zo)
        sel = s.in_R(Z)
        Z, d, U, y = Z[sel], d[sel], U[sel], y[sel]
        if not len(Z):
            recs.append({'rep': r, 'n': 0}); continue
        B = {'fixed': (np.hypot(*(Z - C).T) <= 500.0).astype(float),
             'outline': contains_xy(s.geom, Z[:, 0], Z[:, 1]).astype(float),
             'pda': beta(s, Z, d, Xp, muR, SR, pi, eps)}
        bt = np.empty(len(Z))
        for i, u in enumerate(U):
            mu, S = TG[float(WINDS[np.argmin(abs(WINDS - u))])]
            bt[i] = beta(s, Z[i:i + 1], d[i:i + 1], Xp, mu, S, pi, eps)[0]
        B['pda_twin'] = bt
        if dgm == 'Z':
            wrong = 1 if zone == 0 else 0
            B['pda_zone_correct'] = beta(s, Z, d, Xpart[zone], muR, SR, pi, eps)
            B['pda_zone_wrong'] = beta(s, Z, d, Xpart[wrong], muR, SR, pi, eps)
        recs.append({'rep': r, 'n': int(len(Z)), 'y': y.astype(int).tolist(), **{m: v.round(5).tolist() for m, v in B.items()}})
    p = os.path.join(DI, f'osse_{E.TAG}_{dgm}_{s.sid}.json')
    json.dump({'site': s.sid, 'dgm': dgm, 'recs': recs}, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
    return s.sid


def sudokwon_site():
    """Tier iii: whole OSM site (relation 16657951) as the outline, the 3-1 cell (way 1056143810) as the active zone; downwind
    directions from the ERA5 winds of the 16 EMIT scenes (pb6_sudokwon.json); one head per replicate (D)."""
    import pyproj
    from shapely.geometry import mapping
    from shapely.ops import transform as tf
    sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
    from pb6_sudokwon import osm_poly
    LF = os.path.join(ROOT, 'data', 'interim', 'landfill_followup')
    fwd = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:32652', always_xy=True).transform
    whole = tf(fwd, osm_poly(os.path.join(LF, 'osm_rel_16657951_full.json')))
    c31 = tf(fwd, osm_poly(os.path.join(LF, 'osm_way_1056143810.json')))
    sc = json.load(open(os.path.join(E.PB, 'pb6_sudokwon.json')))['scenes']
    c = whole.centroid
    s = {'outline_utm': mapping(whole), 'plumes': [{'head_xy': [c.x, c.y], 'u10': x['era5_u10'], 'v10': x['era5_v10']} for x in sc]}
    return E.Site('sudokwon_whole_site', s, np.random.default_rng(20261103)), c31


def run_sudokwon():
    s, c31 = sudokwon_site()
    P = json.load(open(os.path.join(OUT, f'efit_{E.TAG}.json')))['pooled']
    b, sa, sc, pi = P['b_m'], P['sigma_a_m'], P['sigma_c_m'], P['pi']
    muR, SR = np.array([b, 0.0]), np.diag([sa ** 2, sc ** 2])
    TW = twin_vectors(); TG = {u: (v.mean(0), np.cov(v.T, bias=True)) for u, v in TW.items()}
    rng = np.random.default_rng([20261103, 999]); eps = E.EPS[:2000]
    Xw, X31 = s.X[:2000], uniform_in(c31, 2000, np.random.default_rng(31))
    Cw, C31 = np.array(s.geom.centroid.coords[0]), np.array(c31.centroid.coords[0])
    recs = []
    for r in range(NREP):
        k = rng.integers(len(s.d)); d = s.d[k:k + 1]; U = s.U10[k]; n = np.stack([d[:, 1], -d[:, 0]], 1)
        y = rng.random(1) >= pi
        xs = uniform_in(c31, 1, rng)[0]
        e = rng.standard_normal((1, 2)) * [sa, sc] + [b, 0.0]
        Z = np.where(y[:, None], xs + e[:, :1] * d + e[:, 1:] * n, uniform_in(s.region, 1, rng))
        if not s.in_R(Z)[0]:
            recs.append({'rep': r, 'n': 0}); continue
        mu, S = TG[float(WINDS[np.argmin(abs(WINDS - U))])]
        B = {'fixed': (np.hypot(*(Z - Cw).T) <= 500.0).astype(float), 'fixed_31': (np.hypot(*(Z - C31).T) <= 500.0).astype(float),
             'outline': contains_xy(s.geom, Z[:, 0], Z[:, 1]).astype(float), 'outline_31': contains_xy(c31, Z[:, 0], Z[:, 1]).astype(float),
             'pda': beta(s, Z, d, Xw, muR, SR, pi, eps), 'pda_twin': beta(s, Z, d, Xw, mu, S, pi, eps),
             'pda_zone_correct': beta(s, Z, d, X31, muR, SR, pi, eps)}
        recs.append({'rep': r, 'n': 1, 'y': y.astype(int).tolist(), **{m: v.round(5).tolist() for m, v in B.items()}})
    p = os.path.join(DI, f'osse_{E.TAG}_S_sudokwon.json')
    json.dump({'site': 'sudokwon_whole_site', 'dgm': 'S', 'recs': recs, 'area_whole_km2': s.geom.area / 1e6, 'area_31_km2': c31.area / 1e6},
              open(p, 'w'))


def site_measures(recs, m):
    """precision, recall, Brier, site-level statements for method m at one site, with Monte Carlo SEs (morris2019_ademp)."""
    R = [r for r in recs if r['n']]
    by = np.array([np.sum(np.array(r[m]) * np.array(r['y'])) for r in R]); bb = np.array([np.sum(r[m]) for r in R])
    yy = np.array([np.sum(r['y']) for r in R]); n = len(R)
    sq = np.array([np.mean((np.array(r[m]) - np.array(r['y'])) ** 2) for r in R])
    pany = np.array([1 - np.prod(1 - np.array(r[m])) for r in R]); has = yy > 0

    def ratio(num, den):           # ratio estimator and its delta-method SE over independent replicates
        rho = num.sum() / den.sum() if den.sum() > 0 else np.nan
        se = np.std(num - rho * den, ddof=1) / np.sqrt(len(num)) / den.mean() if den.sum() > 0 else np.nan
        return float(rho), float(se)
    o = {'precision': ratio(by, bb), 'recall': ratio(by, yy), 'brier': (float(sq.mean()), float(sq.std(ddof=1) / np.sqrt(n)))}
    for k, sel in (('p_any_given_site', has), ('p_any_given_none', ~has)):
        x = pany[sel]
        o[k] = (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (np.nan, np.nan)
    return o


def analyze():
    rng = np.random.default_rng(20261106)
    res = {}
    for dgm in ('R', 'R3', 'T', 'Z', 'S'):
        files = sorted(f for f in os.listdir(DI) if f.startswith(f'osse_{E.TAG}_{dgm}_'))
        S = {}
        for f in files:
            d = json.load(open(os.path.join(DI, f)))
            ms = [k for k in d['recs'][0] if k not in ('rep', 'n', 'y')] if d['recs'] and d['recs'][0]['n'] else None
            ms = ms or [k for r in d['recs'] if r['n'] for k in r if k not in ('rep', 'n', 'y')][:6]
            S[d['site']] = {m: site_measures(d['recs'], m) for m in ms}
            S[d['site']]['_heads'] = sum(r['n'] for r in d['recs'])
            S[d['site']]['_murphy_data'] = {m: ([x for r in d['recs'] if r['n'] for x in r[m]], [x for r in d['recs'] if r['n'] for x in r['y']]) for m in ms}
        if not S:
            continue
        sites = sorted(S); methods = [m for m in S[sites[0]] if not m.startswith('_')]
        g = {'n_sites': len(sites), 'methods': {}}
        for m in methods:
            g['methods'][m] = {}
            for k in ('precision', 'recall', 'brier', 'p_any_given_site', 'p_any_given_none'):
                v = np.array([S[s][m][k][0] for s in sites]); se = np.array([S[s][m][k][1] for s in sites])
                ok = np.isfinite(v)
                bs = [np.nanmean(v[rng.choice(len(v), len(v))]) for _ in range(NB)]
                g['methods'][m][k] = {'mean': float(np.nanmean(v)), 'ci': [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                      'mcse': float(np.sqrt(np.nansum(se[ok] ** 2)) / ok.sum()), 'n_sites': int(ok.sum())}
            p = np.concatenate([np.asarray(S[s]['_murphy_data'][m][0]) for s in sites]); y = np.concatenate([np.asarray(S[s]['_murphy_data'][m][1]) for s in sites])
            g['methods'][m]['brier_exact_pooled_heads'] = brier_exact(p, y)
        pairs = [('pda', 'outline'), ('pda', 'fixed'), ('outline', 'fixed'), ('pda', 'pda_twin')]
        if dgm == 'Z':
            pairs += [('pda_zone_correct', 'pda'), ('pda_zone_wrong', 'pda'), ('pda_zone_wrong', 'outline')]
        if dgm == 'S':
            pairs += [('pda_zone_correct', 'pda'), ('pda_zone_correct', 'outline_31'), ('pda_zone_correct', 'fixed_31')]
        g['differences'] = {}
        for a, c in pairs:
            g['differences'][f'{a} - {c}'] = {}
            for k in ('precision', 'recall', 'brier', 'p_any_given_site', 'p_any_given_none'):
                v = np.array([S[s][a][k][0] - S[s][c][k][0] for s in sites])
                bs = [np.nanmean(v[rng.choice(len(v), len(v))]) for _ in range(NB)]
                lo, hi = float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))
                g['differences'][f'{a} - {c}'][k] = {'mean': float(np.nanmean(v)), 'ci': [lo, hi]}
        if dgm == 'R':
            dp = g['differences']['pda - outline']
            g['TH_A2_decision'] = {'precision_gain_ci_excludes_0_and_positive': dp['precision']['ci'][0] > 0,
                                   'pda_brier_not_worse_point': dp['brier']['mean'] <= 0, 'pda_brier_diff_ci': dp['brier']['ci']}
        g['per_site'] = {s: {m: {k: S[s][m][k][0] for k in ('precision', 'recall', 'brier')} for m in methods} for s in sites}
        res[f'DGM-{dgm}'] = g
    json.dump(res, open(os.path.join(OUT, f'osse_result_{E.TAG}.json'), 'w'), indent=1)
    for dg, g in res.items():
        print(dg, 'sites', g['n_sites'])
        for m, x in g['methods'].items():
            print(f"  {m:17s}", ' '.join(f"{k[:9]} {x[k]['mean']:.3f} [{x[k]['ci'][0]:.3f},{x[k]['ci'][1]:.3f}]" for k in ('precision', 'recall', 'brier', 'p_any_given_site', 'p_any_given_none')))
        for p, x in g['differences'].items():
            print(f"  {p:28s}", ' '.join(f"{k[:9]} {x[k]['mean']:+.3f} [{x[k]['ci'][0]:+.3f},{x[k]['ci'][1]:+.3f}]" for k in ('precision', 'recall', 'brier', 'p_any_given_site', 'p_any_given_none')))
        if 'TH_A2_decision' in g:
            print('  TH-A2', g['TH_A2_decision'])


def main():
    if sys.argv[1] == 'analyze':
        sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
        global brier_exact
        from pb_extra import brier_exact
        analyze()
    if sys.argv[1] == 'sudokwon':
        run_sudokwon()
    if sys.argv[1] == 'run':
        twin_vectors()
        sids = [s.sid for s in E.load_sites()]
        jobs = [(j, g) for g in ('R', 'R3', 'T', 'Z') for j, sid in enumerate(sids)
                if not os.path.exists(os.path.join(DI, f'osse_{E.TAG}_{g}_{sid}.json'))]
        with Pool(int(os.environ.get('NPROC', '7'))) as pool:
            for x in pool.imap_unordered(run_site, jobs):
                print(time.strftime('%H:%M:%S'), x, flush=True)


if __name__ == '__main__':
    main()
