"""Stage 1 §5 (PHYSICAL_BASIS_FREEZE.md v4; revised v8): out-of-fit validation of the ③ head-error model (klemes1986 pp. 17-21).
A = the 41 PB4c fit sites (155 heads). B = ⑤ hold-out heads at facilities that are not fit sites (tier ii, no also_tier_i), S2
overpasses (10-14 LST), cluster_size > 13, head within 2 km (PB4c rule).
Forward  A -> B: ③ pooled head model predicts P(inside) for each B head; Brier against the twin model (PB1 'ar' vectors of the nearest
         wind cell, source uniform in the outline; pb4_analyze procedure).
Reverse  B -> A: refit (b, sigma_a, sigma_c, pi) on B; Brier of its P(inside) on the A heads, beside the twin model's Brier on A
         (pb4c_result) and the ③ LOSO Brier on A. The refit is scored whatever its estimates; pi and convergence are reported as
         estimated (reviews S6-1, Codex-S3 R02: no sourced failure threshold exists, so none is applied).
Later A: the same forward score on the 13 ⑤ tier i hold-out heads at fit facilities (later scenes, same facilities).
Diagnostic refit on later A (not a Klemeš test; mixes time and site coverage): refit on the 13 later heads, score on the 155 fit heads.
Monte Carlo (reviews S2-1, S3-1): each of 20 repetitions redraws the 10,000 outline prior points (Site seed [20261103, r]), the
         standard-normal draws of the fitted model and the PB1 vector picks of the twin (20 per prior point); MCSE of each Brier and of
         the difference over the repetitions (morris2019 Sect. 5.2). Draw counts are C.
B selection: tier ii heads whose facility has no tier i outline within 2 km (`also_tier_i`, ra_run.py); the id check against fit ids
         is a no-op (lf_ vs z25_ ids) and is kept only as a guard. S2 overpasses only (ra_result heads are S2).
Descriptive only; site-bootstrap intervals with their cluster counts are in oof_intervals.py.
Usage: envs/mapl/bin/python experiments/stage1/oof_validation.py -> research/stage1/20261103/oof_validation.json
"""
import json, os, sys
import numpy as np
from shapely.geometry import shape
from shapely import contains_xy
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
import efit as E
from osse import twin_vectors, WINDS

RA = json.load(open(os.path.join(ROOT, 'research', 'real_application', '20261103', 'ra_result.json')))
T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
F = json.load(open(os.path.join(E.OUT, f'efit_{E.TAG}.json')))
TW = twin_vectors()


def build(S, seed):
    rng = np.random.default_rng(seed)
    return [E.Site(k, v, rng) for k, v in sorted(S.items())]


def b_sites():
    fit_ids = {k for k, v in json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis',
                                                         f'pb4c_plumes_{E.EST}_{E.LST}.json'))).items() if v['status'] == 'ok' and v['plumes']}
    S = {}
    for h in RA['heads']:
        site = RA['sites'][h['site']]
        if h['tier'] != 'ii' or site.get('also_tier_i') or h['site'] in fit_ids:
            continue
        if not (h['cluster_size'] > 13 and h['dist_to_outline_m'] <= E.R_M):
            continue
        S.setdefault(h['site'], {'status': 'ok', 'outline_utm': T[h['site']]['outline_utm'], 'plumes': []})['plumes'].append(
            {'head_xy': h['head_xy'], 'u10': h['u10'], 'v10': h['v10'], 'overpass': h['overpass']})
    assert not set(S) & {h['site'] for h in RA['heads'] if h['tier'] == 'i'}
    return S


def twin_p_inside(s, rng, nvec=20):
    out = []
    P = np.repeat(s.X, nvec, 0)
    for i in range(len(s.d)):
        Ev = TW[float(WINDS[np.argmin(abs(WINDS - s.U10[i]))])]
        pick = Ev[rng.integers(0, len(Ev), len(P))]
        Q = P + pick[:, :1] * s.d[i] + pick[:, 1:] * s.n[i]
        out.append(contains_xy(s.geom, Q[:, 0], Q[:, 1]).mean())
    return np.asarray(out)


def fitted_p_inside(s, t, eps):
    old = E.EPS
    E.EPS = eps
    try:
        return E.p_inside(s, t)
    finally:
        E.EPS = old


def score(S, t, nrep=20):
    """Brier of the fitted and twin P(inside) on the heads of site dict S, each with its MCSE over nrep repetitions (prior redrawn)."""
    bf, bt, PF, PT = [], [], [], []
    for r in range(nrep):
        sites = build(S, [20261103, r])
        obs = np.concatenate([contains_xy(s.geom, s.Z[:, 0], s.Z[:, 1]) for s in sites])
        rng = np.random.default_rng([20261106, r])
        eps = rng.standard_normal((E.NX, 2))
        pf = np.concatenate([fitted_p_inside(s, t, eps) for s in sites]); pt = np.concatenate([twin_p_inside(s, rng) for s in sites])
        bf.append(brier(pf, obs)); bt.append(brier(pt, obs)); PF.append(pf); PT.append(pt)
    bf, bt = np.array(bf), np.array(bt); d = bf - bt
    se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
    heads = [{'site': s.sid, 'U10': float(u)} for s in sites for u in s.U10]
    for h, o, a, b in zip(heads, obs, np.mean(PF, 0), np.mean(PT, 0)):
        h.update({'inside': bool(o), 'p_fitted': float(a), 'p_twin': float(b)})
    return {'n_heads': int(len(obs)), 'n_sites': len(sites), 'obs_inside_share': float(obs.mean()),
            'brier_fitted': float(bf.mean()), 'mcse_fitted': se(bf), 'brier_twin': float(bt.mean()), 'mcse_twin': se(bt),
            'diff_fitted_minus_twin': float(d.mean()), 'mcse_diff': se(d), 'mean_p_fitted': float(np.mean(PF)),
            'mean_p_twin': float(np.mean(PT)), 'nrep': nrep, 'heads': heads}


def a_split_sites():
    """⑤ tier i hold-out heads (later scenes at fit facilities): later A."""
    S = {}
    for h in RA['heads']:
        if h['tier'] != 'i' or not (h['cluster_size'] > 13 and h['dist_to_outline_m'] <= E.R_M):
            continue
        S.setdefault(h['site'], {'status': 'ok', 'outline_utm': T[h['site']]['outline_utm'], 'plumes': []})['plumes'].append(
            {'head_xy': h['head_xy'], 'u10': h['u10'], 'v10': h['v10'], 'overpass': h['overpass']})
    fit = {k for k, v in json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis', f'pb4c_plumes_{E.EST}_{E.LST}.json'))).items()
           if v['status'] == 'ok' and v['plumes']}
    assert set(S) <= fit, set(S) - fit
    return S


def brier(p, o):
    return float(np.mean((np.asarray(p, float) - np.asarray(o, float)) ** 2))


def main():
    SB, SA1 = b_sites(), a_split_sites()
    B = build(SB, 20261103)
    A = E.load_sites()
    tA = np.asarray(F['pooled']['t'])
    forward = score(SB, tA)
    later_a = score(SA1, tA)
    rB = E.fit(B, t0=tuple(tA))
    tB = np.asarray(rB['t'])
    pA = np.concatenate([E.p_inside(s, tB) for s in A]); oA = np.concatenate([contains_xy(s.geom, s.Z[:, 0], s.Z[:, 1]) for s in A])
    L = F['loso']
    reverse = {'fit_on_B': {k: rB[k] for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi', 'converged')},
               'n_heads_A': int(len(oA)), 'brier_refitB_on_A': brier(pA, oA),
               'brier_LOSO_A_registered (efit_pb4c_head_1014.json loso)': brier([r['p_inside'] for r in L], [r['inside'] for r in L])}
    A1 = build(SA1, 20261103)
    r2 = E.fit(A1, t0=tuple(tA)); t2 = np.asarray(r2['t'])
    p2 = np.concatenate([E.p_inside(s, t2) for s in A])
    diag = {'fit_on_later_heads': {k: r2[k] for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi', 'converged')},
            'brier_on_fit_heads': brier(p2, oA)}
    out = {'model': E.TAG, 'forward_A_to_B': forward, 'later_A': later_a, 'diagnostic_refit_on_later_A': diag, 'reverse_B_to_A': reverse,
           'note': 'descriptive; the B and later-A heads were seen in ⑤ (RA S5); site-bootstrap intervals (4 and 9 clusters) in oof_intervals.json; twin Brier on the 155 fit heads is in pb4c_result_1014.json'}
    od = os.path.join(ROOT, 'research', 'stage1', '20261103')
    json.dump(out, open(os.path.join(od, 'oof_validation.json'), 'w'), indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != 'heads'} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
    for r in forward['heads'] + later_a['heads']:
        print(r)


if __name__ == '__main__':
    main()
