"""Stage 1 §5 PIT reporting (review Codex-S2 M04). Recomputes the directional PIT of oof_validation2.py with the same seeds and the same
draw order, so the means reproduce oof_validation2.json, and reports for both axes:
- decile counts of PIT (along- and cross-wind), and the individual PIT values for the small sets (B, later A);
- the twin forecast as in PB4 (no clutter term, pi = 0) and, as a sensitivity, the twin mixed with the fitted pi and the same uniform
  clutter draws in R_s as the fitted model, so that the two complete forecasts can be compared with equal mixture weights.
No acceptance rule is applied: the output is descriptive (gneiting2007_calibration_sharpness: uniform PIT is necessary, not sufficient).
The fitted signal CDF is not conditioned on the signal lying in R_s. All check draws fall inside R_s at the fit sites (check_ms.json)
and the B facilities (check_ms_tool.json); this is numerical evidence, not a proof that m_s = 1.
Usage: envs/mapl/bin/python experiments/stage1/pit_report.py -> research/stage1/20261103/pit_report.json
"""
import json, os, sys
import numpy as np
from scipy.stats import norm
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'stage1'))
import oof_validation2 as W
from oof_validation2 import E, V, uniform_in, TW, WINDS


def pit_fitted_cl(s, t, rng):
    """As W.pit_fitted, also returning the clutter CDF at the observed coordinates (same draws)."""
    b, sa, sc, pi = E.unpack(t)
    c0 = np.asarray(s.geom.centroid.coords[0])
    Q = uniform_in(s.region, 20000, rng)
    out, cl = [], []
    for i in range(len(s.Z)):
        d, n = s.d[i], s.n[i]
        a_obs, c_obs = (s.Z[i] - c0) @ d, (s.Z[i] - c0) @ n
        Xa, Xc = (s.X - c0) @ d, (s.X - c0) @ n
        sig_a = norm.cdf((a_obs - Xa - b) / sa).mean(); sig_c = norm.cdf((c_obs - Xc) / sc).mean()
        cl_a = ((Q - c0) @ d <= a_obs).mean(); cl_c = ((Q - c0) @ n <= c_obs).mean()
        out.append(((1 - pi) * sig_a + pi * cl_a, (1 - pi) * sig_c + pi * cl_c)); cl.append((cl_a, cl_c))
    return np.asarray(out), np.asarray(cl)


def directional_full(S, t, seed=20261107, individual=False):
    sites = V.build(S, seed); rng = np.random.default_rng(seed)
    FC = [pit_fitted_cl(s, t, rng) for s in sites]
    pf = np.concatenate([f for f, _ in FC]); cl = np.concatenate([c for _, c in FC])
    pt = np.concatenate([W.pit_twin(s, rng) for s in sites])
    pi = E.unpack(t)[3]
    pm = (1 - pi) * pt + pi * cl
    dec = lambda x: np.histogram(x, bins=np.linspace(0, 1, 11))[0].tolist()
    summ = lambda P: {'mean_along': float(P[:, 0].mean()), 'mean_cross': float(P[:, 1].mean()),
                      'deciles_along': dec(P[:, 0]), 'deciles_cross': dec(P[:, 1]),
                      **({'pit_along': np.round(P[:, 0], 4).tolist(), 'pit_cross': np.round(P[:, 1], 4).tolist()} if individual else {})}
    return {'n_heads': int(len(pf)), 'pi_fitted': float(pi), 'fitted': summ(pf), 'twin_pi0': summ(pt), 'twin_with_fitted_pi': summ(pm)}


def main():
    rec = W.a_record(); h = len(rec) // 2
    halves = {'first_half': rec[:h], 'second_half': rec[h:]}
    TA = W.TA; out = {'temporal_split_50_50': {}}
    for cal, val in (('first_half', 'second_half'), ('second_half', 'first_half')):
        Sc, Sv = W.to_sites(halves[cal]), W.to_sites(halves[val])
        r = E.fit(V.build(Sc, 20261103), t0=tuple(TA)); t = np.asarray(r['t'])
        out['temporal_split_50_50'][f'calibrate_{cal}'] = {
            'all': directional_full(Sv, t), 'common_facilities': directional_full({k: v for k, v in Sv.items() if k in Sc}, t)}
    out['forward_B'] = directional_full(V.b_sites(), TA, individual=True)
    out['later_A'] = directional_full(V.a_split_sites(), TA, individual=True)
    out['fit_heads_in_sample'] = directional_full({k: v for k, v in W.PB4C.items() if v['status'] == 'ok' and v['plumes']}, TA)
    json.dump(out, open(os.path.join(ROOT, 'research', 'stage1', '20261103', 'pit_report.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
