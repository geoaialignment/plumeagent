"""E-target semi-synthetic truth generator, v2 after reviews D1 and Codex-D1 (PHYSICAL_BASIS_FREEZE v10 §3-§4;
research/etarget/20261104/DESIGN_DRAFT.md §2).
Real: facilities and supports (⑤ outline or 500 m disc), valid in-window overpasses (overpasses.json), ERA5 wind at the support centroid
by the PB4 rule (wind_pb4; the tool receives the same wind), EMIT L2A mask windows of every granule of the orbit (masks/). Synthetic:
heads only.
Per (facility, cell, replicate), for every valid overpass:
- a qualifying head with probability 9/16 (D, ⑤ tier ii S2 centre-valid overpasses; Bernoulli model C);
- given a head, other-source with probability pi, uniform in R_s; else a site head. pi is the post-selection share (FREEZE §3): a site
  head is drawn conditional on lying in R_s by redrawing the joint proposal (source x*, error e) until z = x* + e_a d + e_c n is in R_s;
  proposals and rejections are counted (the truth-side rejection fraction, FREEZE §3 m_s row). d = (u10, v10)/U10, n = (d_y, -d_x)
  (③ osse.run_site); x* drawn independently per head (FREEZE §3);
- error law: R (③ pooled fit), R3 (U10-tertile fit by searchsorted, as osse.run_site), T (PB1 area-source head vector of the nearest
  wind cell); a T draw at a U10 outside the cells [0.86, 6.96] m/s is flagged (FREEZE §4: counted and reported);
- source position: U (uniform in the support) or AF (lf, level): with probability s_lf the start point is uniform in the active-face
  square (af_placement.place at the facility's mean downwind vector), redrawn and counted if outside the outline (FREEZE §4, C);
  otherwise uniform in the outline;
- coverage and flag (et_masks): observed if a granule of the orbit has a non-zero GLT cell at the head (L2A User Guide 3.4.1), flag by
  the ④ nearest-raw-pixel rule in that granule; otherwise 'not_observed'. Heads are placed without regard to swath coverage, as in ③,
  where m_s ignores coverage (C); not-observed heads form their own stratum and are counted.
Seeds: numpy Generator([20261105, facility index, cell index, replicate]) (Morris Sect. 4.1.1); the bit-generator state is stored at
the start and end of each replicate (Morris Sect. 4.1, Table 5). Facility and cell indices are frozen in the case manifest.
"""
import json, os, sys
import numpy as np
from shapely import contains_xy
from shapely.geometry import shape, Point, mapping
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'stage1'))
os.environ.setdefault('EFIT_SRC', 'pb4c'); os.environ.setdefault('EFIT_EST', 'head'); os.environ.setdefault('EFIT_LST', '1014')
assert (os.environ['EFIT_SRC'], os.environ['EFIT_EST'], os.environ['EFIT_LST']) == ('pb4c', 'head', '1014'), 'head model only (FREEZE L15)'
import efit as E                                    # noqa: E402
from osse import twin_vectors, WINDS, uniform_in    # noqa: E402
import af_placement as AFP                          # noqa: E402
import et_masks as MK                               # noqa: E402

OD = os.path.join(ROOT, 'data', 'interim', 'etarget')
P_HEAD = 9 / 16
PIS = (0.009, None, 0.115)                          # None -> the ③ estimate itself (0.05459…), set below; endpoints as FREEZE §4
LAWS = ('R', 'T', 'R3')
LEVELS = ('centre', 'upwind', 'downwind')
R_M = 2000.0
SEED0 = 20261105
T_RANGE = (float(WINDS.min()), float(WINDS.max()))
MAX_PROPOSALS = 100000                              # guard against a non-terminating loop; reaching it raises (not a model rule)
INDEX = None


def mask_index():
    global INDEX
    if INDEX is None:
        INDEX = json.load(open(os.path.join(OD, 'masks_index.json')))
    return INDEX

FIT = json.load(open(os.path.join(E.OUT, 'efit_pb4c_head_1014.json')))
POOLED = FIT['pooled']; EDGES = FIT['U10_tertile_edges']; TERT = [FIT[f'tertile_{k}'] for k in range(3)]
PIS = tuple(POOLED['pi'] if p is None else p for p in PIS)   # the estimate unrounded, so DGM-R at it is the tool's model
TW = twin_vectors()


class Facility:
    def __init__(self, idx, sid, rec, targets):
        import pyproj
        self.idx, self.sid, self.name = idx, sid, rec['name']
        t = targets[sid]
        if t.get('outline_utm'):
            self.geom, self.support = shape(t['outline_utm']), 'outline'
        else:
            fwd = pyproj.Transformer.from_crs('EPSG:4326', t['crs'], always_xy=True).transform
            self.geom, self.support = Point(*fwd(t['paper_lon'], t['paper_lat'])).buffer(500.0, quad_segs=64), 'disc500'
        self.crs = t['crs']
        self.inv = pyproj.Transformer.from_crs(t['crs'], 'EPSG:4326', always_xy=True).transform
        self.region = self.geom.buffer(R_M, 64)
        self.ops = [o for o in rec['overpasses'] if o['S2_in_window'] and o['centre_pixel_valid']]
        self.tags = [o['scene'].split('/')[-1].replace('EMIT_L1B_RAD_001_', '') for o in self.ops]
        grans = {}
        for g in rec['granules']:
            grans.setdefault(g['orbit'], []).append(g)
        self.granules = [[g['scene'].split('/')[-1].replace('EMIT_L1B_RAD_001_', '')
                          for g in sorted(grans[o['orbit']], key=lambda g: g['scene_no'])] for o in self.ops]
        self.lst = [o['lst_h'] for o in self.ops]
        if self.ops:
            uv = np.array([[o['wind_pb4']['u10'], o['wind_pb4']['v10']] for o in self.ops])
            self.U = np.hypot(*uv.T)
            assert (self.U > 0).all(), f'zero wind at {sid}'
            self.d = uv / self.U[:, None]
            self.n = np.stack([self.d[:, 1], -self.d[:, 0]], 1)
            m = self.d.mean(0)                               # unnormalised mean of unit downwind vectors (FREEZE §4, C)
            self.dbar = m / np.linalg.norm(m) if np.any(m) else np.zeros(2)
        else:                                                # no valid overpass: no case and no AF (FREEZE §4)
            self.U = np.zeros(0); self.d = self.n = np.zeros((0, 2)); self.dbar = np.zeros(2)
        self._masks, self._place = {}, {}

    def placement(self, lf, omidi=AFP.OMIDI_AF):
        if lf not in self._place:
            self._place[lf] = AFP.place(self.geom, omidi[lf][1] * 1e4, self.dbar)
        return self._place[lf]

    def window(self, tag):
        if tag not in self._masks:
            st = mask_index().get(f'{self.sid}__{tag}', {})
            if st.get('version') != 2 or st.get('status') not in MK.TERMINAL:
                raise RuntimeError(f'mask window {self.sid}__{tag} not ready: {st.get("status")}')
            self._masks[tag] = dict(np.load(os.path.join(OD, 'masks', f'{self.sid}__{tag}.npz'))) if st['status'] == 'ok' else None
        return self._masks[tag]

    def flag(self, k, xy):
        """Coverage and ④ flag at a head of overpass k: the first granule of the orbit (by scene number) whose GLT observes it."""
        lon, lat = self.inv(*xy)
        missing = []
        for tag in self.granules[k]:
            W = self.window(tag)
            if W is None:                                    # no mask record for this granule (e.g. no_mask_in_cmr)
                missing.append(tag); continue
            if MK.observes(W, lon, lat):
                return {'coverage': 'observed', 'granule': tag, **MK.head_flag(W, lon, lat)}
        # not observed by any granule with a mask record; if a granule lacked its mask, coverage is unknown, not 'not observed'
        cov = 'mask_missing' if missing else 'not_observed'
        return {'coverage': cov, 'granule': None, 'flag': None, 'dist_m': None, 'granules_without_mask': missing}


def cells(fac, omidi=AFP.OMIDI_AF):
    """All factorial cells for a facility: (law, pi, position). AF only with an outline and a feasible placement (FREEZE §4); with a
    zero mean downwind vector only the centre level exists."""
    if not fac.ops:                                          # no valid overpass: no case and no AF (FREEZE §4)
        return []
    pos = [('U', None, None)]
    if fac.support == 'outline':
        for lf in omidi:
            p = fac.placement(lf)
            if p is not None:
                pos += [('AF', lf, lev) for lev in LEVELS if lev in p]
    return [(law, pi, p) for law in LAWS for pi in PIS for p in pos]


def _source(fac, pos, rng, stats, omidi=AFP.OMIDI_AF):
    """Returns (x*, in_patch): in_patch is None for U, else whether the AF Bernoulli placed the start point in the patch."""
    kind, lf, lev = pos
    if kind == 'U':
        return uniform_in(fac.geom, 1, rng)[0], None
    s, ha = omidi[lf]
    if rng.random() >= s:
        return uniform_in(fac.geom, 1, rng)[0], False
    c = fac.placement(lf)[lev]
    K = AFP.corners(ha * 1e4, fac.dbar)
    while True:
        a, b = rng.random(2)
        x = np.asarray(c) + K[0] + a * (K[1] - K[0]) + b * (K[3] - K[0])
        if contains_xy(fac.geom, x[0], x[1]):
            return x, True
        stats['af_redraws'] += 1


def _error(law, u, rng):
    if law == 'R':
        return rng.standard_normal(2) * [POOLED['sigma_a_m'], POOLED['sigma_c_m']] + [POOLED['b_m'], 0.0]
    if law == 'R3':
        t = TERT[int(np.searchsorted(EDGES, u))]
        return rng.standard_normal(2) * [t['sigma_a_m'], t['sigma_c_m']] + [t['b_m'], 0.0]
    V = TW[float(WINDS[np.argmin(abs(WINDS - u))])]
    return V[rng.integers(0, len(V))]


def generate(fac, cell_idx, cell, rep):
    law, pi, pos = cell
    rng = np.random.default_rng([SEED0, fac.idx, cell_idx, rep])
    state0 = rng.bit_generator.state
    stats = {'af_redraws': 0, 'site_proposals': 0, 'site_rejections': 0, 't_out_of_wind_range': 0}
    out = []
    for k in range(len(fac.ops)):
        rec = {'k': k, 'tag': fac.tags[k], 'lst_h': fac.lst[k], 'u10': float(fac.d[k, 0] * fac.U[k]), 'v10': float(fac.d[k, 1] * fac.U[k])}
        if rng.random() >= P_HEAD:
            rec['head'] = None; out.append(rec); continue
        if rng.random() < pi:
            z = uniform_in(fac.region, 1, rng)[0]; h = {'y_site': 0}
        else:
            for _ in range(MAX_PROPOSALS):
                x, inp = _source(fac, pos, rng, stats); e = _error(law, fac.U[k], rng)
                z = x + e[0] * fac.d[k] + e[1] * fac.n[k]; stats['site_proposals'] += 1
                if contains_xy(fac.region, z[0], z[1]):
                    break
                stats['site_rejections'] += 1
            else:
                raise RuntimeError('site-head proposal limit reached')
            h = {'y_site': 1, 'x_src': x.tolist(), 'in_patch': inp}
            if law == 'T' and not (T_RANGE[0] <= fac.U[k] <= T_RANGE[1]):
                stats['t_out_of_wind_range'] += 1; h['t_out_of_wind_range'] = True
        rec['head'] = {'xy': z.tolist(), **h, **fac.flag(k, z)}
        out.append(rec)
    return {'facility': fac.sid, 'cell': cell_idx, 'law': law, 'pi': pi, 'position': list(pos), 'rep': rep, 'overpasses': out,
            'stats': stats, 'rng_state_start': state0, 'rng_state_end': rng.bit_generator.state}


def load_facilities():
    D = json.load(open(os.path.join(OD, 'overpasses.json')))
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    return [Facility(i, sid, D[sid], T) for i, sid in enumerate(sorted(D))]
