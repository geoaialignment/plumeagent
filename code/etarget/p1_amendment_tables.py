"""Tables for FREEZE Amendment A2, generated from p1_result.json (reviews P1-RESULT: no hand transcription).
Usage: envs/mapl/bin/python experiments/etarget/p1_amendment_tables.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = json.load(open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'p1_result.json')))
LAB = {'primary_outlined': 'Primary: outlined facilities', 'secondary_disc': 'Secondary: 500 m discs (membership tests the chosen support)',
       'sens_primary_without_seen_B': 'Sensitivity: primary without the four §5 B facilities',
       'sens_all_without_v5_catalogue': 'Sensitivity: all, without the two v5-catalogue facilities',
       'sens_all_from_2024': 'Sensitivity: all, without 2022–2023 scenes',
       'sens_primary_pooled_with_B': 'Sensitivity: primary pooled with the six §5 B heads'}
print('| Stratum | Facilities / heads | Inside share | Brier fitted | Brier twin | Fitted − twin (MCSE) | Bootstrap difference from mean p [95 % percentile] | Facilities where the twin is better |')
print('|---|---|---|---|---|---|---|---|')
for k, lab in LAB.items():
    v = R['forward'][k]; b = v['brier']; i = v['interval']
    ps = i['per_site_mean_diff']; worse = sum(1 for x in ps.values() if x > 0)
    print(f"| {lab} | {v['n_facilities']} / {v['n_heads']} | {b['obs_inside_share']:.2f} | {b['brier_fitted']:.3f} | {b['brier_twin']:.3f} | "
          f"{b['diff_fitted_minus_twin']:+.3f} ({b['mcse_diff']:.4f}) | {i['diff_fitted_minus_twin_from_mean_p']:+.3f} "
          f"[{i['ci95_percentile'][0]:+.3f}, {i['ci95_percentile'][1]:+.3f}] | {worse} of {len(ps)} |")
print()
print('| Stratum | Heads | Along-wind PIT: fitted / twin / twin(π) | Cross-wind PIT: fitted / twin / twin(π) | Fitted along-wind deciles |')
print('|---|---|---|---|---|')
for k, lab in LAB.items():
    p = R['forward'][k]['pit']; f, t, tp = p['fitted'], p['twin_pi0'], p['twin_with_fitted_pi']
    print(f"| {lab} | {p['n_heads']} | {f['mean_along']:.2f} / {t['mean_along']:.2f} / {tp['mean_along']:.2f} | "
          f"{f['mean_cross']:.2f} / {t['mean_cross']:.2f} / {tp['mean_cross']:.2f} | {', '.join(map(str, f['deciles_along']))} |")
print()
ps = R['forward']['primary_outlined']['interval']['per_site_mean_diff']
print('Primary per-facility mean differences (fitted − twin), largest adverse:', ', '.join(f'{x:+.3f}' for x in sorted(ps.values(), reverse=True)[:4]))
