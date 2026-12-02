"""Facts for the LES-derived error law and the quality-flag shares (post hoc, descriptive).

1. LES-derived law (law T): the detected-origin vectors of plumes simulated for a 275 m area source, injected into EMIT radiance
   backgrounds and detected with MAPL-EMIT (pb1 records, tracer 'ar', nearest qualifying instance within 2 km). Counts of
   backgrounds, emission rates and wind cells; mean along-wind displacement and share beyond 750 m by emission rate and by wind.
2. Quality flags: share of twin heads on flagged pixels (factorial rows, law R, pi-hat, uniform sources; all observed heads), and
   share of real detected heads on flagged pixels (data/interim/agent_experiment/head_flags.json, nearest raw-pixel L2A flag).
Output: research/etarget2/20261106/les_flags.json
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
from pb1_analyze import load  # noqa: E402

OUT = os.path.join(ROOT, 'research', 'etarget2', '20261106', 'les_flags.json')


def main():
    R = [r for r in load(os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'pb1')) if r['tr'] == 'ar']
    det = [r for r in R if r['near'] is not None]
    out = {'les': {'n_injections': len(R), 'n_detected': len(det), 'n_backgrounds': len({r['bg'] for r in R}),
                   'emission_rates_kg_h': sorted({round(float(r['Q'])) for r in R}), 'wind_cells_m_s': sorted({r['u'] for r in R})}}
    for key, f in (('by_rate', lambda r: round(float(r['Q']))), ('by_wind', lambda r: r['u'])):
        g = defaultdict(list)
        for r in det:
            g[f(r)].append(float(r['near']['head'] @ r['d']))
        out['les'][key] = {str(k): {'n': len(v), 'mean_along_m': float(np.mean(v)), 'share_beyond_750m': float(np.mean(np.array(v) > 750))}
                           for k, v in sorted(g.items())}
    # twin flag share (factorial rows, law R, pi-hat, uniform)
    n = fl = obs = 0
    for fn in glob.glob(os.path.join(ROOT, 'data', 'interim', 'etarget2', 'factorial_r0_19', '*.json')):
        F = json.load(open(fn))
        for row in F['rows']:
            law, pi, pos = F['cells'][row['ci']]
            if law != 'R' or pos[0] != 'U' or abs(pi - 0.054593832951528386) > 1e-9:
                continue
            for h in row['h']:
                n += 1
                if h[3] == 'observed':
                    obs += 1; fl += (h[2] == 1)
    out['twin_flags'] = {'n_heads': n, 'n_observed': obs, 'n_flagged': fl, 'share_flagged_of_observed': fl / obs}
    real = json.load(open(os.path.join(ROOT, 'data', 'interim', 'agent_experiment', 'head_flags.json')))
    # the same head can appear under two site ids (study and fit lists); count distinct heads: same scene, within 60 m (one pixel)
    pts = []
    for k, v in real.items():
        scene = k.split('__', 1)[1]
        for h, x in (v.get('heads') or {}).items():
            xy = tuple(float(t) for t in h.split(','))
            if not any(q[0] == scene and abs(q[1][0] - xy[0]) < 60 and abs(q[1][1] - xy[1]) < 60 for q in pts):
                pts.append((scene, xy, x.get('flag')))
    out['real_flags'] = {'n_records': sum(len(v.get('heads') or {}) for v in real.values()), 'n_heads': len(pts),
                         'n_flagged': sum(q[2] == 1 for q in pts), 'share_flagged': sum(q[2] == 1 for q in pts) / len(pts),
                         'dedupe': 'same scene, within 60 m', 'source': 'data/interim/agent_experiment/head_flags.json'}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps({k: (v if k != 'les' else {kk: vv for kk, vv in v.items() if kk not in ('by_rate', 'by_wind')}) for k, v in out.items()}, indent=1))


if __name__ == '__main__':
    main()
