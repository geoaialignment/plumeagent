"""Stage 1 §5 additions (PHYSICAL_BASIS_FREEZE.md v5; reviews S4 and Codex-S1 F01, F02).
1. Pooled temporal split after Klemeš (1a) (klemes1986 p. 18; a diagnostic, since sites are pooled): the record of the fit facilities A (the 155 PB4c heads
   plus the 13 later ⑤ heads at the same facilities, 168 heads) is ordered by overpass time and split 50/50; the model is calibrated
   on each half in turn and validated on the other. The split is by head count (84/84 heads in time order), not by record duration (C).
   Klemeš asks for 50/50 when the record is long enough; the judgement that 84 heads are enough for a 4-parameter fit is C (the ③ fit
   used 155). The halves share 26 facilities; scores on the validation heads at those facilities are also reported.
2. Directional check (Codex F01: inside/outside membership is symmetric in the sign of b): probability integral transform of the
   along-wind and cross-wind coordinates of each validation head relative to the outline centroid, under the fitted model and under
   the twin model (gneiting2007_calibration_sharpness Eq. 2, PIT; a calibrated model gives PIT ~ U(0,1), mean 0.5). Mixture with pi
   uniform clutter in R_s for the fitted model; the twin model has no clutter term (as in PB4). Descriptive.
Monte Carlo: prior 10,000 outline points (seeded per run), fitted model 10,000 normal draws, twin 20 vectors per prior point,
clutter 20,000 uniform points in R_s; draw counts C. Brier MCSE from 10 repetitions with the prior redrawn.
Usage: envs/mapl/bin/python experiments/stage1/oof_validation2.py -> research/stage1/20261103/oof_validation2.json
"""
import json, os, re, sys
import numpy as np
from scipy.stats import norm
from shapely import contains_xy
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'stage1'))
import efit as E
from osse import twin_vectors, WINDS, uniform_in
import oof_validation as V

F = json.load(open(os.path.join(E.OUT, f'efit_{E.TAG}.json')))
TA = np.asarray(F['pooled']['t'])
TW = twin_vectors()
PB4C = json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis', f'pb4c_plumes_{E.EST}_{E.LST}.json')))


def t_of_overpass(op):
    m = re.search(r'(\d{8}T\d{6})', op)
    return m.group(1) if m else None


def a_record():
    """All A heads with times: PB4c fit heads and the later ⑤ tier i heads at the same facilities (same outline: the PB4c one)."""
    rec = []
    for k, v in PB4C.items():
        if v['status'] == 'ok' and v['plumes']:
            for p in v['plumes']:
                t = np.datetime64(int(p['time_start']), 'ms')
                rec.append((str(t), k, {'head_xy': p['head_xy'], 'u10': p['u10'], 'v10': p['v10']}))
    for k, v in V.a_split_sites().items():
        for p in v['plumes']:
            t = t_of_overpass(p['overpass']); t = f'{t[:4]}-{t[4:6]}-{t[6:8]}T{t[9:11]}:{t[11:13]}:{t[13:15]}'
            rec.append((t, k, {'head_xy': p['head_xy'], 'u10': p['u10'], 'v10': p['v10']}))
    rec.sort(key=lambda r: r[0])
    return rec


def to_sites(rec):
    S = {}
    for _, k, p in rec:
        S.setdefault(k, {'status': 'ok', 'outline_utm': PB4C[k]['outline_utm'], 'plumes': []})['plumes'].append(p)
    return S


def pit_fitted(s, t, rng):
    b, sa, sc, pi = E.unpack(t)
    c0 = np.asarray(s.geom.centroid.coords[0])
    Q = uniform_in(s.region, 20000, rng)
    out = []
    for i in range(len(s.Z)):
        d, n = s.d[i], s.n[i]
        a_obs, c_obs = (s.Z[i] - c0) @ d, (s.Z[i] - c0) @ n
        Xa, Xc = (s.X - c0) @ d, (s.X - c0) @ n
        sig_a = norm.cdf((a_obs - Xa - b) / sa).mean(); sig_c = norm.cdf((c_obs - Xc) / sc).mean()
        cl_a = ((Q - c0) @ d <= a_obs).mean(); cl_c = ((Q - c0) @ n <= c_obs).mean()
        out.append(((1 - pi) * sig_a + pi * cl_a, (1 - pi) * sig_c + pi * cl_c))
    return np.asarray(out)


def pit_twin(s, rng, nvec=20):
    c0 = np.asarray(s.geom.centroid.coords[0])
    P = np.repeat(s.X, nvec, 0)
    out = []
    for i in range(len(s.Z)):
        Ev = TW[float(WINDS[np.argmin(abs(WINDS - s.U10[i]))])]
        pick = Ev[rng.integers(0, len(Ev), len(P))]
        d, n = s.d[i], s.n[i]
        a = (P - c0) @ d + pick[:, 0]; c = (P - c0) @ n + pick[:, 1]
        out.append(((a <= (s.Z[i] - c0) @ d).mean(), (c <= (s.Z[i] - c0) @ n).mean()))
    return np.asarray(out)


def directional(S, t, seed=20261107):
    sites = V.build(S, seed); rng = np.random.default_rng(seed)
    pf = np.concatenate([pit_fitted(s, t, rng) for s in sites]); pt = np.concatenate([pit_twin(s, rng) for s in sites])
    summ = lambda P: {'mean_pit_along': float(P[:, 0].mean()), 'mean_pit_cross': float(P[:, 1].mean()),
                      'share_pit_along_below_0.5': float((P[:, 0] < 0.5).mean()),
                      'pit_along_deciles_counts': np.histogram(P[:, 0], bins=np.linspace(0, 1, 11))[0].tolist()}
    return {'n_heads': int(len(pf)), 'fitted': summ(pf), 'twin': summ(pt)}


def main():
    rec = a_record(); n = len(rec); h = n // 2
    halves = {'first_half': rec[:h], 'second_half': rec[h:]}
    split = {'n_heads_total': n, 'cut_time': rec[h][0], 'arrangements': {}}
    for cal, val in (('first_half', 'second_half'), ('second_half', 'first_half')):
        Sc, Sv = to_sites(halves[cal]), to_sites(halves[val])
        r = E.fit(V.build(Sc, 20261103), t0=tuple(TA))
        res = {'calibration': cal, 'n_cal_heads': len(halves[cal]), 'n_cal_sites': len(Sc), 'n_val_heads': len(halves[val]),
               'n_val_sites': len(Sv), 'fit': {k: r[k] for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi', 'converged')}}   # every fit is scored: no sourced failure threshold (reviews S6-1, Codex-S3 R02)
        sc = V.score(Sv, np.asarray(r['t']), nrep=10)
        res['validation'] = sc   # per-head records kept for oof_intervals.py (review S8)
        res['directional'] = directional(Sv, np.asarray(r['t']))
        Svc = {k: v for k, v in Sv.items() if k in Sc}          # review S5 minor 1: facilities present in both halves
        res['n_common_facilities'] = len(Svc); res['n_val_heads_common'] = sum(len(v['plumes']) for v in Svc.values())
        scc = V.score(Svc, np.asarray(r['t']), nrep=10)
        res['validation_common_facilities'] = scc
        res['directional_common_facilities'] = directional(Svc, np.asarray(r['t']))
        split['arrangements'][f'calibrate_{cal}'] = res
    out = {'model': E.TAG, 'temporal_split_50_50': split,
           'directional_forward_B': directional(V.b_sites(), TA),
           'directional_later_A': directional(V.a_split_sites(), TA),
           'directional_fit_heads_in_sample': directional({k: v for k, v in PB4C.items() if v['status'] == 'ok' and v['plumes']}, TA)}
    json.dump(out, open(os.path.join(ROOT, 'research', 'stage1', '20261103', 'oof_validation2.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
