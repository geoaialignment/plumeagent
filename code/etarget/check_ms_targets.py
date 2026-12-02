"""Stage 1 §3 m_s re-check (PHYSICAL_BASIS_FREEZE.md v2, review S1 M2): selection mass m_s = P(signal head in R_s) for
(1) the up_m model at its own fit sites (EFIT_EST=up_m) and (2) every E-target (Zhang Table S3) outline in targets.json, head and up_m
models, over 36 downwind bearings (10 deg steps; C), prior = 2,000 uniform outline points, the fixed efit draws.
Usage: EFIT_EST=head|up_m envs/mapl/bin/python experiments/stage1/check_ms_targets.py
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
import efit as E
import osse as O

F = json.load(open(os.path.join(E.OUT, f'efit_{E.TAG}.json')))['pooled']
mu, S = np.array([F['b_m'], 0.0]), np.diag([F['sigma_a_m'] ** 2, F['sigma_c_m'] ** 2])
ang = np.radians(np.arange(36) * 10.0); D36 = np.stack([np.cos(ang), np.sin(ang)], 1)
fit = [float(O.sel_mass(s, s.d, s.X[:2000], mu, S, E.EPS[:2000]).min()) for s in E.load_sites()]
T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
rng = np.random.default_rng(20261103); tg = {}
for k, v in sorted(T.items()):
    if not k.startswith('z25_') or not v.get('outline_utm'):
        continue
    s = E.Site(k, {'outline_utm': v['outline_utm'], 'plumes': [{'head_xy': [0, 0], 'u10': 1.0, 'v10': 0.0}]}, rng)
    tg[k] = float(O.sel_mass(s, D36, s.X[:2000], mu, S, E.EPS[:2000]).min())
out = {'model': E.TAG, 'fit_sites_min_m': min(fit), 'n_fit_sites': len(fit), 'targets_min_m': min(tg.values()) if tg else None,
       'n_targets_with_outline': len(tg), 'targets': tg}
json.dump(out, open(os.path.join(ROOT, 'research', 'stage1', '20261103', f'check_ms_targets_{E.EST}.json'), 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'targets'})
