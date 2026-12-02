"""④ attribution chain: geometry, association methods and calibration-domain status (research/agent_experiment/20261103/REGISTRATION.md).

The association arithmetic is the ③ code (experiments/rule_arm_osse/osse.py beta, efit.Site); nothing here changes it.
  fixed_500m  head within 500 m of the facility point (v5 landfill rule)
  outline     head inside the outline (or inside a part)
  pda         beta = (1 - pi) f(z)/m / [(1 - pi) f(z)/m + pi/|R_s|] (barshalom2009_pdaf Eq. 38 inside the two-class mixture), fitted
              pooled head model efit_pb4c_head_1014.json, prior uniform over the stated support (jaynes1968 Eq. 46): the outline, one
              part, or the 500 m disc when no outline exists. R_s = support buffered by 2 km (PB4 selection region).
Calibration domain of the fitted model (M, the 155 fitted heads): U10, LST, outline area, head within 2 km of the outline.
"""
import json, os, sys
import numpy as np
from shapely import contains_xy
from shapely.geometry import Point, shape

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'rule_arm_osse'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
os.environ.setdefault('EFIT_SRC', 'pb4c'); os.environ.setdefault('EFIT_EST', 'head'); os.environ.setdefault('EFIT_LST', '1014')
import efit as E                      # noqa: E402
from osse import beta, uniform_in     # noqa: E402
from support import support_status as twin_support   # noqa: E402

MODEL = json.load(open(os.path.join(E.OUT, 'efit_pb4c_head_1014.json')))['pooled']
MU = np.array([MODEL['b_m'], 0.0])
COV = np.diag([MODEL['sigma_a_m'] ** 2, MODEL['sigma_c_m'] ** 2])
PI = MODEL['pi']
NPRIOR = 2000                          # prior points and selection draws, as in the ③ methods (osse.run_site)
EPS = E.EPS[:NPRIOR]
FIXED_M = 500.0
R_M = E.R_M


def calibration_domain():
    """Ranges of the data the head model was fitted on (pb4c_plumes_head_1014.json, sites with plumes)."""
    S = json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'pb4c_plumes_head_1014.json')))
    U, L, A = [], [], []
    for v in S.values():
        if v['status'] == 'ok' and v['plumes']:
            A.append(v['area_km2'])
            for p in v['plumes']:
                U.append(float(np.hypot(p['u10'], p['v10']))); L.append(p['lst_h'])
    return {'u10': (min(U), max(U)), 'lst_h': (min(L), max(L)), 'area_km2': (min(A), max(A)), 'dist_to_outline_m': (0.0, R_M)}


DOMAIN = calibration_domain()


class Support:
    """A prior support (outline, part or disc) with its selection region R_s, in the interface osse.beta expects."""

    def __init__(self, geom, seed):
        self.geom = geom
        self.region = geom.buffer(R_M, 64)
        self.area_R = self.region.area
        self.X = uniform_in(geom, NPRIOR, np.random.default_rng(seed))

    def in_R(self, P):
        P = np.asarray(P)
        return contains_xy(self.region, P[..., 0], P[..., 1])


def associate(heads, method, support=None, point=None):
    """heads: list of dicts with 'xy', 'u10', 'v10'. Returns the per-head value (0/1 for hard rules, beta for pda)."""
    if not heads:
        return np.zeros(0)
    Z = np.asarray([h['xy'] for h in heads], float)
    if method == 'fixed_500m':
        return (np.hypot(*(Z - np.asarray(point)).T) <= FIXED_M).astype(float)
    if method == 'outline':
        return contains_xy(support.geom, Z[:, 0], Z[:, 1]).astype(float)
    if method == 'pda':
        uv = np.asarray([[h['u10'], h['v10']] for h in heads], float)
        d = uv / np.hypot(*uv.T)[:, None]
        return beta(support, Z, d, support.X, MU, COV, PI, EPS)
    raise ValueError(method)


def p_any(b):
    return float(1.0 - np.prod(1.0 - np.asarray(b))) if len(b) else 0.0


def domain_status(head, outline_area_km2, dist_to_outline_m):
    """Whether one head lies inside the range of the data the model was fitted on (descriptive; no validity claim, R1 M9b).
    LST: the registered ③ fit window [10, 14) h (D). U10 and outline area: the range of the fitted data (M). Distance: within 2 km
    of the outline (PB4 selection, D). The L2A flag is a data-quality statement, not part of the fit range (R2 N3)."""
    reasons = []
    u = float(np.hypot(head['u10'], head['v10']))
    if not (DOMAIN['u10'][0] <= u <= DOMAIN['u10'][1]):
        reasons.append('u10')
    if not (10.0 <= head['lst_h'] < 14.0):
        reasons.append('lst_h')
    if outline_area_km2 is None or dist_to_outline_m is None:
        reasons.append('no_outline')
    else:
        if not (DOMAIN['area_km2'][0] <= outline_area_km2 <= DOMAIN['area_km2'][1]):
            reasons.append('area_km2')
        if dist_to_outline_m > R_M:
            reasons.append('dist_to_outline_m')
    return {'status': 'outside_fit_range' if reasons else 'inside_fit_range', 'reasons': reasons}


def geom(d):
    return shape(d) if d is not None else None


def disc(point):
    return Point(*point).buffer(FIXED_M, 64)
