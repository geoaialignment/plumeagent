"""Stage 1 check: size of the selection mass m_s under the fitted ③ model, at every E-fit site and head direction.
The ③ code divides f by m_s (barshalom1975 Eq. 4.7) while the frozen ③ formula omits it, and the OSSE generator applies pi before
selection whereas efit/beta treat pi as the post-selection share. Both conventions coincide when m_s = 1, so this script reports
the distribution of m_s (prior = uniform outline, 2,000 points; eps = the fixed draws of efit) and the implied post-selection
signal share (1 - pi) m_s / ((1 - pi) m_s + pi).
Usage: envs/mapl/bin/python experiments/stage1/check_ms.py -> research/stage1/20261103/check_ms.json
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
import efit as E
import osse as O

F = json.load(open(os.path.join(E.OUT, f'efit_{E.TAG}.json')))['pooled']
mu, S = np.array([F['b_m'], 0.0]), np.diag([F['sigma_a_m'] ** 2, F['sigma_c_m'] ** 2])
pi = F['pi']
rows = []
for s in E.load_sites():
    m = O.sel_mass(s, s.d, s.X[:2000], mu, S, E.EPS[:2000])
    rows.append({'site': s.sid, 'n_heads': len(m), 'm_min': float(m.min()), 'm_median': float(np.median(m))})
allm = np.array([r['m_min'] for r in rows])
share = (1 - pi) * allm / ((1 - pi) * allm + pi)
out = {'model': E.TAG, 'pi': pi, 'n_sites': len(rows), 'min_over_sites_of_m_min': float(allm.min()),
       'sites_with_m_min_below_0.99': int((allm < 0.99).sum()),
       'post_selection_signal_share_at_min_m': float(share.min()), 'pre_selection_signal_share': 1 - pi, 'sites': rows}
od = os.path.join(ROOT, 'research', 'stage1', '20261103'); os.makedirs(od, exist_ok=True)
json.dump(out, open(os.path.join(od, 'check_ms.json'), 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'sites'})
