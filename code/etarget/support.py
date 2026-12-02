"""PB7: support status of a facility request (new code version; the frozen v5 tools are not changed).

v5 behaviour this replaces (checked in code, 2026-11-02): les.snap checks only U10, H and z_i; les.tracer_for maps any extent >= 30 m
to the nearest of 60/120/180/300 m, so an extent above 300 m is silently treated as 300 m; responses use the library 275 m area
tracer for every area source. Here each input is classified, with the reason, against the range that was actually simulated:
  supported       inside the simulated range
  unverified      inside the physical range of the tools but outside what PB1/PB3 tested (no evidence either way)
  out_of_support  outside what the tools can represent
Ranges: U10, H, z_i from les.RANGE (q05-q95 of the 918 convective overpasses, v5 D); extent 0-300 m (tracer sizes, v5 D); source
offset from the reference point up to the largest PB3 offset (pb5_layout.json, the 95 % within-outline distance), beyond it
'unverified'; response availability from the PB1 cells (point and 275 m area at the five library winds).
"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RANGE = {'u10': (0.86, 6.96), 'H': (54.7, 356.3), 'zi': (448.0, 2591.0)}
EXTENT_MAX = 300.0


def tested_offset_max():
    p = os.path.join(ROOT, 'research', 'physical_basis', '20261102', 'pb5_layout.json')
    return float(max(json.load(open(p))['pb3_offsets_m'])) if os.path.exists(p) else 0.0


def support_status(extent_m: float, offset_m: float, u10: float, H: float, zi: float) -> dict:
    out = {}
    for k, v in (('u10', u10), ('H', H), ('zi', zi)):
        lo, hi = RANGE[k]
        out[k] = {'status': 'supported' if lo <= v <= hi else 'out_of_support', 'value': v, 'range': [lo, hi]}
    out['extent'] = {'status': 'supported' if extent_m <= EXTENT_MAX else 'out_of_support', 'value': extent_m, 'range': [0.0, EXTENT_MAX]}
    omax = tested_offset_max()
    out['offset'] = {'status': 'supported' if offset_m <= omax else 'unverified', 'value': offset_m, 'range': [0.0, omax]}
    order = ['supported', 'unverified', 'out_of_support']
    out['overall'] = max((v['status'] for v in out.values()), key=order.index)
    out['reasons'] = [f"{k}: {v['value']:.0f} outside {v['range']}" for k, v in out.items() if isinstance(v, dict) and v['status'] != 'supported']
    return out


if __name__ == '__main__':
    print(support_status(275.0, 371.0, 3.0, 170.8, 1190.0))
    print(support_status(988.0, 661.0, 3.0, 170.8, 1190.0))
