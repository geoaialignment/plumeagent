"""Supplementary Tables S13 (held-out heads) and S14 (Sudokwon stages), generated from research/real_application/20261103/ra_result.json,
data/interim/real_application/targets.json and research/physical_basis/20261102/pb6_sudokwon.json.
Output: research/etarget4/TABLE_S13.md, TABLE_S14.md, heldout_summary.json
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'research', 'etarget4'); os.makedirs(OUT, exist_ok=True)


def main():
    RA = json.load(open(os.path.join(ROOT, 'research', 'real_application', '20261103', 'ra_result.json')))
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    dup = {k for k, v in T.items() if v.get('also_tier_i')}
    H = [h for h in RA['heads'] if h['site'] not in dup]
    name = {k: v.get('name') for k, v in T.items()}
    for k, v in T.items():                                    # a fitted landfill that is also a study landfill takes its study name
        for t1 in v.get('also_tier_i', []):
            name[t1] = v.get('name')
    L = ['| Landfill | List | Scene date | 10 m wind (m s⁻¹) | Head along-wind from outline centroid (m) | Distance outside outline (m) | '
         'β, Eq. (1) | Within 500 m of centroid | Inside outline |', '|---|---|---|---|---|---|---|---|---|']
    rows = []
    from shapely.geometry import shape
    for h in sorted(H, key=lambda h: (name.get(h['site']) or h['site'], h['overpass'])):
        g = shape(T[h['site']]['outline_utm']); C = np.array(g.centroid.coords[0])
        d = np.array([h['u10'], h['v10']]); sp = float(np.hypot(*d)); d /= sp
        along = float((np.array(h['head_xy']) - C) @ d)
        day = h['overpass'].split('_RAD_001_')[1][:8]
        lst = 'fitted and study' if any(h['site'] in v.get('also_tier_i', []) for v in T.values()) else ('fitted' if h['tier'] == 'i' else 'study')
        nm = name.get(h['site']) or f"landfill at {T[h['site']].get('paper_lat', h['site'].split('_')[1])}"
        nm = name.get(h['site']) or h['site'].replace('lf_', 'landfill ').replace('_', ', ')
        rows.append({'site': h['site'], 'name': nm, 'date': day, 'u10': sp, 'along_m': along, 'dist_m': h['dist_to_outline_m'],
                     'beta': h['pda_head'], 'fixed': h['fixed'], 'outline': h['outline']})
        L.append(f"| {nm} | {lst} | {day[:4]}-{day[4:6]}-{day[6:]} | {sp:.1f} | {along:+.0f} | {h['dist_to_outline_m']:.0f} | {h['pda_head']:.2f} | "
                 f"{'yes' if h['fixed'] else 'no'} | {'yes' if h['outline'] else 'no'} |")
    open(os.path.join(OUT, 'TABLE_S13.md'), 'w').write('\n'.join(L) + '\n')
    D = json.load(open(os.path.join(ROOT, 'research', 'physical_basis', '20261102', 'pb6_sudokwon.json')))
    S = ['| Scene date (UTC) | Local solar time (h) | In 10–14 h window | Centre pixel valid | Aggregate-flag share, cell 3-1 | ERA5 10 m wind (m s⁻¹) | '
         'Qualifying heads within 2 km |', '|---|---|---|---|---|---|---|']
    for s in D['scenes']:
        fl = s['S3_mask'].get('Aggregate Flag') if isinstance(s.get('S3_mask'), dict) else None
        S.append(f"| {s['utc'][:10]} | {s['lst_h']:.1f} | {'yes' if s['S2_in_window'] else 'no'} | {'yes' if s['centre_pixel_valid'] else 'no'} | "
                 f"{'—' if fl is None else f'{fl:.2f}'} | {s['era5_U10']:.1f} | {len(s['S4_instances_within_2km_of_site'])} |")
    open(os.path.join(OUT, 'TABLE_S14.md'), 'w').write('\n'.join(S) + '\n')
    up = [r for r in rows if r['along_m'] < 0]
    summ = {'n_heads': len(rows), 'n_sites': len({r['site'] for r in rows}), 'n_beta_ge_090': sum(r['beta'] >= 0.9 for r in rows),
            'neither_rule': [(r['name'], round(r['dist_m']), round(r['along_m']), round(r['beta'], 3)) for r in rows if not r['fixed'] and not r['outline']],
            'rules_disagree': sum(r['fixed'] != r['outline'] for r in rows), 'upwind_heads': [(r['name'], round(r['along_m']), round(r['beta'], 3)) for r in up],
            'scenes_heldout': sum(v['stages']['n_overpasses'] for v in RA['summary']['by_tier'].values() if 'stages' in v)}
    json.dump(summ, open(os.path.join(OUT, 'heldout_summary.json'), 'w'), indent=1)
    print('\n'.join(L)); print('\n'.join(S)); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
