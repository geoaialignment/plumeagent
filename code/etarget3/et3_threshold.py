"""Downwind distance at which Eq. (1) drops below beta = 0.90 for a point source and a head on the wind axis, with the fitted head-error
parameters (b, sigma_a, sigma_c, pi-hat; inputs/efit_pb4c_head_1014.json) and each facility's selection region R_s (support buffered by
2 km; m_s taken as 1). Output: research/etarget3/20261107/threshold.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_generate as G   # noqa: E402


def main():
    P = json.load(open(os.path.join(ROOT, 'research', 'rule_arm_osse', '20261103', 'efit_pb4c_head_1014.json')))['pooled']
    b, sa, sc, pi = (float(P[k]) for k in ('b_m', 'sigma_a_m', 'sigma_c_m', 'pi'))
    areas = np.array([f.geom.buffer(2000.0).area for f in G.load_facilities()])
    fmax = 1.0 / (2.0 * np.pi * sa * sc)
    dist = [b + sa * np.sqrt(-2.0 * np.log(9.0 * pi / ((1.0 - pi) * A) / fmax)) for A in areas]
    out = {'params': {'b_m': b, 'sigma_a_m': sa, 'sigma_c_m': sc, 'pi': pi}, 'R_s_km2': [float(areas.min() / 1e6), float(np.median(areas) / 1e6),
           float(areas.max() / 1e6)], 'beta_090_distance_m': [float(min(dist)), float(np.median(dist)), float(max(dist))]}
    json.dump(out, open(os.path.join(ROOT, 'research', 'etarget3', '20261107', 'threshold.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
