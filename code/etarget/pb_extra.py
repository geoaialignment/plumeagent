"""PB supporting numbers requested by the independent review (PB_REVIEW.md items 4e, 5, 6, 9, B2). Output: pb_extra.json.

A  pass-2 recomputation of the PB1 head summaries from the raw records (no pb1_analyze import), corrected and uncorrected
B  LES source-position check: column of the time-mean point-source field with the largest x-integrated value vs the source index
C  PB2 whole-window false-instance density with the registered window bootstrap; empirical eps_FP(R) at random reference points
   (uniform in the window interior at >= R from the edges; the valid mask is not stored, so invalid areas count as observed)
D  K1a zero-error bound: Delta_0 = -P_D * P(r > 500 m) (head exactly at the source; P_D = PB1 detection share within 2 km)
E  PB4b PIT for |e|, a, c against the twin pool; nearest wind cell by the vector-mean sonic speed (the twin's U10 is the speed of
   the domain-mean wind vector, experiments/les/precursor.py realised_u10) and, as sensitivity, by the scalar mean; releases with
   speed below the lowest simulated wind (0.86 m/s) flagged out of the twin's wind support
F  exact binned Brier decomposition: BS = REL - RES + UNC + WBV - 2 WBC (murphy1973 terms plus the two within-bin terms of
   stephenson2008_brier_extra_components); 10 equal-width bins is a numerical choice
"""
import glob, json, math, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P1 = os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'pb1')
OUT = os.path.join(ROOT, 'research', 'physical_basis', '20261102')
WINDS = np.array([0.86, 1.79, 2.80, 4.26, 6.96]); QG = np.geomspace(150.0, 12000.0, 7)
NB = 5000


def brier_exact(p, o, nbin=10):
    p, o = np.asarray(p, float), np.asarray(o, float)
    n = len(p); ob = o.mean(); bs = float(np.mean((p - o) ** 2))
    k = np.clip((p * nbin).astype(int), 0, nbin - 1)
    rel = res = wbv = wbc = 0.0
    for b in range(nbin):
        m = k == b
        if m.any():
            fb, obb = p[m].mean(), o[m].mean()
            rel += m.sum() * (fb - obb) ** 2; res += m.sum() * (obb - ob) ** 2
            wbv += ((p[m] - fb) ** 2).sum(); wbc += ((p[m] - fb) * (o[m] - obb)).sum()
    out = {'brier': bs, 'reliability': rel / n, 'resolution': res / n, 'uncertainty': float(ob * (1 - ob)),
           'within_bin_variance': wbv / n, 'within_bin_covariance': wbc / n}
    out['identity_residual'] = bs - (out['reliability'] - out['resolution'] + out['uncertainty'] + out['within_bin_variance'] - 2 * out['within_bin_covariance'])
    return out


def raw_pb1():
    R = []
    for f in sorted(glob.glob(os.path.join(P1, 'libop_*__bg__*.jsonl'))):
        cell, bg = os.path.basename(f)[:-6].split('__bg__')
        tr, u = cell.split('_')[1], float(cell.split('_u')[1])
        for l in open(f):
            r = json.loads(l)
            t = math.radians(r['dir']); d = np.array([math.sin(t), math.cos(t)]); n = np.array([d[1], -d[0]])
            q = [i for i in r['instances'] if i['cluster_size'] > 13]
            near = None
            if q:
                raw = [np.array([i['origin_dx_m'], i['origin_dy_m']]) for i in q]
                k = int(np.argmin([np.hypot(*(v + [30, -30])) for v in raw]))
                if np.hypot(*(raw[k] + [30, -30])) <= 2000:
                    near = raw[k]
            R.append({'tr': tr, 'u': u, 'bg': bg, 'Q': r['Q'], 'd': d, 'n': n, 'near_raw': near})
    return R


def part_a(R):
    out = {}
    for tr in ('pt', 'ar'):
        x = [r for r in R if r['tr'] == tr]; det = [r for r in x if r['near_raw'] is not None]
        o = {'n_inj': len(x), 'n_det2km': len(det)}
        for lab, c in (('corrected', np.array([30.0, -30.0])), ('uncorrected', np.zeros(2))):
            A = np.array([(r['near_raw'] + c) @ r['d'] for r in det]); C = np.array([(r['near_raw'] + c) @ r['n'] for r in det])
            E = np.hypot(A, C); ang = np.arctan2(C, A)
            o[lab] = {'median_a': float(np.median(A)), 'median_c': float(np.median(C)), 'median_abs': float(np.median(E)),
                      'share_le_500': float(np.mean(E <= 500)), 'vtest_u': float(np.sqrt(2 * len(ang)) * np.mean(np.cos(ang)))}
        out[tr] = o
    return out


def part_b():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from mapl_twin.agent_tools import les as L
    out = {}
    for u in ('0.86', '2.80', '6.96'):
        cd = os.path.join(ROOT, 'data', 'les', 'library_40m', f'u{u}_s1')
        a, t, dx = L.columns(cd, 'pt', spinup=3600)
        m = a.mean(0); r0, c0 = L.source_index(cd)
        rr, cc = np.unravel_index(np.argmax(m), m.shape)
        out[u] = {'source_index_rc': [r0, c0], 'peak_cell_rc': [int(rr), int(cc)], 'peak_offset_m': float(np.hypot(rr - r0, cc - c0) * dx), 'dx_m': dx}
    return out


def part_c(rng):
    W = []
    for f in sorted(glob.glob(os.path.join(P1, 'baseline__bg__*.jsonl'))):
        r = json.loads(open(f).readline())
        H = np.asarray([[i['origin_dx_m'] + 30, i['origin_dy_m'] - 30] for i in r['instances'] if i['cluster_size'] > 13], float).reshape(-1, 2)
        W.append({'H': H, 'area_km2': 38.4 ** 2 * r['valid_fraction']})
    half = 640 * 60 / 2.0

    def eps(ws, R, nref=400):
        v = []
        for w in ws:
            g = np.random.default_rng(len(w['H']) + int(R))
            ref = g.uniform(-half + R, half - R, (nref, 2))
            if len(w['H']):
                hit = (np.hypot(ref[:, None, 0] - w['H'][None, :, 0], ref[:, None, 1] - w['H'][None, :, 1]) <= R).any(1)
            else:
                hit = np.zeros(nref, bool)
            v.append(hit.mean())
        return float(np.mean(v))
    lam = lambda ws: sum(len(w['H']) for w in ws) / sum(w['area_km2'] for w in ws)
    out = {'n_windows': len(W), 'n_instances': int(sum(len(w['H']) for w in W)), 'valid_area_km2': float(sum(w['area_km2'] for w in W)),
           'nearest_instance_to_centre_m': sorted(float(np.hypot(*w['H'].T).min()) for w in W if len(w['H']))}
    bs = [lam([W[i] for i in rng.choice(len(W), len(W))]) for _ in range(NB)]
    out['lambda_per_km2'] = [lam(W), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]]
    for R in (300.0, 500.0, 2000.0):
        e = eps(W, R); bsr = [eps([W[i] for i in rng.choice(len(W), len(W))], R, 100) for _ in range(500)]
        out[f'eps_FP_random_ref_{int(R)}'] = [e, [float(np.percentile(bsr, 2.5)), float(np.percentile(bsr, 97.5))]]
    out['note'] = 'baselines are v5 pseudo-source windows placed away from catalog plume heads and known assets: values apply away from facilities'
    # disappearance per injected window
    base = {os.path.basename(f)[14:-6]: np.asarray([[i['origin_dx_m'] + 30, i['origin_dy_m'] - 30] for i in json.loads(open(f).readline())['instances']
                                                    if i['cluster_size'] > 13], float).reshape(-1, 2) for f in glob.glob(os.path.join(P1, 'baseline__bg__*.jsonl'))}
    nwin = nlost = 0
    for f in glob.glob(os.path.join(P1, 'libop_*__bg__*.jsonl')):
        B = base[os.path.basename(f)[:-6].split('__bg__')[1]]
        if not len(B):
            continue
        for l in open(f):
            r = json.loads(l)
            H = np.asarray([[i['origin_dx_m'] + 30, i['origin_dy_m'] - 30] for i in r['instances'] if i['cluster_size'] > 13], float).reshape(-1, 2)
            lost = any(not (len(H) and (np.hypot(*(H - b).T) <= 60).any()) for b in B)
            nwin += 1; nlost += lost
    out['injected_windows_with_baseline_instance'] = nwin; out['share_windows_losing_a_baseline_instance'] = nlost / nwin
    return out


def part_d(R):
    L = json.load(open(os.path.join(OUT, 'pb5_layout.json')))
    pooled = np.concatenate([np.asarray(v['r_sample']) for v in L['sites'].values()])
    pr = float(np.mean(pooled > 500))
    out = {'P_r_gt_500_pooled': pr}
    for tr in ('pt', 'ar'):
        x = [r for r in R if r['tr'] == tr]; pd_ = np.mean([r['near_raw'] is not None for r in x])
        out[tr] = {'P_D_2km': float(pd_), 'Delta_zero_error': float(-pd_ * pr)}
    return out


def part_e(R):
    rel = json.load(open(os.path.join(OUT, 'pb4b_result.json')))
    d4 = {x['release_ID']: x for x in json.load(open(os.path.join(ROOT, 'research', 'agent_study', 'audits', 'domain_d4', 'releases.json')))}
    out = []
    for x in rel:
        if not x.get('detected_2km'):
            continue
        sw = d4[x['release_ID']]['site_wind']
        h = x['site']['head']
        row = {'release_ID': x['release_ID'], 'Q_kg_h': x['Q_kg_h'], 'scalar_speed': sw['mean_speed_10m'], 'vector_speed': sw['vector_mean_speed_10m'],
               'obs': {'abs': h['abs'], 'a': h['a'], 'c': h['c']}}
        for lab, U in (('vector', sw['vector_mean_speed_10m']), ('scalar', sw['mean_speed_10m'])):
            u = WINDS[np.argmin(abs(WINDS - U))]; Qn = QG[np.argmin(abs(np.log(QG / x['Q_kg_h'])))]
            pool = [r for r in R if r['tr'] == 'pt' and r['u'] == u and abs(r['Q'] - Qn) < 1e-6 and r['near_raw'] is not None]
            V = np.array([[(r['near_raw'] + [30, -30]) @ r['d'], (r['near_raw'] + [30, -30]) @ r['n']] for r in pool])
            E = np.hypot(*V.T)
            row[lab] = {'u_cell': float(u), 'Q_grid': float(Qn), 'n_pool': len(pool), 'out_of_wind_support': bool(U < WINDS[0]),
                        'twin_min_abs': float(E.min()), 'PIT_abs': float(np.mean(E <= h['abs'])), 'PIT_a': float(np.mean(V[:, 0] <= h['a'])),
                        'PIT_c': float(np.mean(V[:, 1] <= h['c']))}
        out.append(row)
    return out


def main():
    rng = np.random.default_rng(20261107)
    R = raw_pb1()
    res = {'A_pass2_pb1': part_a(R), 'B_les_source': part_b(), 'C_pb2': part_c(rng), 'D_k1a_zero_error_bound': part_d(R), 'E_pb4b_pit': part_e(R)}
    p4 = json.load(open(os.path.join(OUT, 'pb4_result.json')))['plumes']
    res['F_pb4_catalog_brier_exact'] = {e: brier_exact([r[e]['p_inside_pred'] for r in p4], [r[e]['inside'] for r in p4]) for e in ('head', 'up_m')}
    json.dump(res, open(os.path.join(OUT, 'pb_extra.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == '__main__':
    main()
