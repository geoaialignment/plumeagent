"""T6 facility estimator (AS-1): posterior of the facility state from a sequence of overpass likelihoods.

Facility model (PF row 44, frozen to the Bernoulli form for AS-1): at each valid overpass the facility is on with probability p_f; when
on, Q_t ~ LogNormal(mu_f, tau_f), independent across overpasses. p(d=1 | off) = eps_FP (PF row 57).
Deterministic grid over (mu_f, tau_f, p_f) (PF row 41: deterministic grid, no ABC). Hyperpriors (AS-1 deviation from PF row 62, declared):
mu_f uniform in log Q over the response-table range (PF row 38: up to 30 t/h), tau_f uniform on the grid, p_f Beta(1, 1); landfills and
coal can be run always-on (p_f = 1), as in PF row 44.

Decision quantities (validation_route §4):
- Q1: P(exp(mu_f) > q*) — probability that the facility's median on-state rate exceeds the EMIT-scale threshold q*.
- Q2: posterior of exp(mu_f) (kg/h), returned as quantiles and samples on the grid for CRPS.
- Q3: 90 % upper bound of exp(mu_f) and its class relative to q* (below / straddling / above).
"""
from __future__ import annotations

import numpy as np

LOGQ = np.linspace(np.log(10.0), np.log(30000.0), 241)          # kg/h integration grid for Q_t
MU = np.linspace(np.log(30.0), np.log(30000.0), 121)            # grid for mu_f (log kg/h)
TAU = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])               # grid for tau_f
PGRID = np.linspace(0.025, 0.975, 20)                            # grid for p_f (midpoints)


def _lognormal_w(mu, tau):
    """Weights of LogNormal(mu, tau) on LOGQ (sum to 1 over the grid)."""
    w = np.exp(-0.5 * ((LOGQ[None, :] - mu[:, None]) / tau) ** 2)
    return w / w.sum(1, keepdims=True)


def posterior(overpass_ll: list[np.ndarray], d_obs: list[int], eps_fp: float, always_on: bool = False) -> dict:
    """overpass_ll[t]: log p(d_t, s_t | Q) on exp(LOGQ). Returns the posterior on (MU, TAU, P)."""
    L = np.array([np.exp(ll - ll.max()) for ll in overpass_ll])           # scaled per overpass
    scale = np.array([ll.max() for ll in overpass_ll])
    P = np.array([1.0]) if always_on else PGRID
    logpost = np.zeros((MU.size, TAU.size, P.size))
    for j, tau in enumerate(TAU):
        W = _lognormal_w(MU, tau)                                           # (mu, q)
        on = W @ L.T                                                        # (mu, t): E[L_t(Q) | on] (scaled)
        for t, dt in enumerate(d_obs):
            l_on = np.log(np.clip(on[:, t], 1e-300, None)) + scale[t]
            l_off = np.log(eps_fp if dt == 1 else 1 - eps_fp)
            logpost[:, j, :] += np.logaddexp(np.log(P)[None, :] + l_on[:, None], np.log1p(-P + 1e-12)[None, :] + l_off) \
                if not always_on else l_on[:, None]
    logpost -= logpost.max()
    post = np.exp(logpost); post /= post.sum()
    return {'post': post, 'P': P}


def statements(res: dict, q_star: float) -> dict:
    pm = res['post'].sum((1, 2))                                            # marginal on MU
    cdf = np.cumsum(pm)
    q = lambda a: float(np.exp(np.interp(a, cdf, MU)))
    p_exceed = float(pm[MU > np.log(q_star)].sum())
    ub90 = q(0.9)
    cls = 'below' if ub90 <= q_star else ('above' if q(0.1) > q_star else 'straddling')
    return {'Q1_p_exceed': p_exceed, 'Q2_median_kg_h': q(0.5), 'Q2_q05_q95': [q(0.05), q(0.95)], 'Q3_ub90_kg_h': ub90, 'Q3_class': cls,
            'p_on_mean': float((res['post'].sum((0, 1)) * res['P']).sum())}


def crps_grid(res: dict, q_true: float) -> float:
    """CRPS of the posterior of exp(mu_f) against the true median on-rate (kg/h), on the grid (Gneiting & Raftery 2007)."""
    pm = res['post'].sum((1, 2)); x = np.exp(MU); F = np.cumsum(pm)
    H = (x >= q_true).astype(float)
    return float(np.sum((F - H)[:-1] ** 2 * np.diff(x)))
