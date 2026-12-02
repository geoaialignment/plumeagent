"""Evidence prior from an active-face record (research/etarget/20261104/DESIGN_DRAFT.md v7 §4).

Testable information "a share s of the source lies in the face polygon F" (F inside the outline): the maximum-entropy density with the
uniform invariant measure is piecewise uniform, mass s uniform in F and mass 1 - s uniform on the outline minus F
(jaynes1968_prior_probabilities Eq. 43 with f_1 = 1[x in F]; the 2-D use is our application, as for Eq. 46 in core.py).
The PDA prior points are drawn from that mixture: round(s * NPRIOR) points in F, the rest in outline \\ F, seed as core.Support.
R_s and the ③ arithmetic are unchanged (core.Support interface).

TOOL_SHARE: median of the eight active-face contributions of omidi2025 Table S1 (D from M); the record carries the polygon only.
GeneratingSupport (labelled diagnostic, 'oracle'): the et_generate AF source law itself (with probability s_truth uniform in F, else
uniform in the whole outline; FREEZE §4), i.e. the generating prior with the truth share.
"""
import os, sys
import numpy as np
from shapely import contains_xy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'stage1'))
from mapl_twin.attribution import core   # noqa: E402
import af_placement as AFP                # noqa: E402

TOOL_SHARE = float(np.median([v[0] for v in AFP.OMIDI_AF.values()]))   # 0.5585


def record_polygon(fac, lf, level):
    """The face square of Omidi pair lf at a feasible level (af_placement orientation), or None if that level does not exist."""
    p = fac.placement(lf)
    if p is None or level not in p:
        return None
    return AFP.square(p[level], AFP.OMIDI_AF[lf][1] * 1e4, fac.dbar)


class AFSupport(core.Support):
    """Evidence prior: mass s uniform in F, mass 1 - s uniform on geom minus F."""

    def __init__(self, geom, face, share, seed):
        self.geom = geom
        self.region = geom.buffer(core.R_M, 64)
        self.area_R = self.region.area
        rng = np.random.default_rng(seed)
        n_in = int(round(share * core.NPRIOR))
        F = face.intersection(geom)
        rest = geom.difference(F)
        self.X = np.concatenate([core.uniform_in(F, n_in, rng) if n_in else np.zeros((0, 2)),
                                 core.uniform_in(rest, core.NPRIOR - n_in, rng) if n_in < core.NPRIOR else np.zeros((0, 2))])
        self.share, self.n_in = share, n_in


class GeneratingSupport(core.Support):
    """Diagnostic: the generator's AF source law with the truth share (s uniform in F, 1 - s uniform on the whole outline)."""

    def __init__(self, geom, face, share, seed):
        self.geom = geom
        self.region = geom.buffer(core.R_M, 64)
        self.area_R = self.region.area
        rng = np.random.default_rng(seed)
        n_in = int(round(share * core.NPRIOR))
        self.X = np.concatenate([core.uniform_in(face.intersection(geom), n_in, rng),
                                 core.uniform_in(geom, core.NPRIOR - n_in, rng)])
        self.share, self.n_in = share, n_in


def associate_with(heads, support):
    return core.associate(heads, 'pda', support=support)


def frac_in(support, face):
    return float(contains_xy(face, support.X[:, 0], support.X[:, 1]).mean())
