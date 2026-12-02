"""T5 response tables and per-overpass likelihood (AS-1).

Protocol basis:
- POD_total = eps_FP + (1 - eps_FP) * Burr(Q, U, sigma) (PF row 57). Burr link of Conrad 2023 / Ayasse 2024 Eq. 4 form:
  P = 1 - (1 + x^2)^-1.5, x = phi7 (Q - phi1)^phi5 / (sigma^phi4 (U - phi2)^phi6), with h = 60 m absorbed in phi7 and the scene
  precision sigma (matched-filter sigma_dXCH4, PF row 13) as the noise covariate (Conrad 2023 Eq. 7; Roger 2025). Maximum likelihood.
- Synthetic likelihood p(s, d=1 | Q, U) = POD * N(s; mu_s, Sigma_s), mu_s and Sigma_s from detected realisations, Ledoit-Wolf shrinkage;
  points with < 5 detected realisations use POD only; non-detection 1 - POD (PF row 41).
- Wind: the true U10 = ERA5 U10 + eps_U, eps_U ~ N(0, sigma_U^2), sigma_U = 1.5 m/s above 3 m/s and 0.5 U10 below (PF row 43);
  marginalised on a fixed quadrature (PF row 51).
- Library-only response at a wind between cells: log-likelihood interpolated linearly in U10 between the bracketing library cells
  (PF row 59). A case cell's response at another wind uses the passive-tracer similarity of column fields in Q/U (IME = Q L / U_eff,
  Varon 2018), i.e. the table entry at Q x U_cell / U (D, stated in the tool card).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from sklearn.covariance import LedoitWolf

S_KEYS = ('log_ime', 'log_L', 'log_peak')


def burr_pod(Q, U, sig, phi):
    p1, p2, p4, p5, p6, p7 = phi
    x = p7 * np.clip(Q - p1, 1e-9, None) ** p5 / (np.clip(sig, 1e-9, None) ** p4 * np.clip(U - p2, 1e-6, None) ** p6)
    return 1.0 - (1.0 + x ** 2) ** -1.5


def _phi(th):
    # phi1, phi2 <= 0 (offsets as fitted by Ayasse 2024 Eq. 4: Q + 0.00379, U + 0.00064); phi5, phi6, phi7 > 0; phi4 free
    return (-np.exp(th[0]), -np.exp(th[1]), th[2], np.exp(th[3]), np.exp(th[4]), np.exp(th[5]))


def fit_pod(Q, U, sig, d, eps_fp):
    """MLE of the Burr-link parameters from injection outcomes (arrays), given eps_FP from unmodified pseudo windows."""
    Q, U, sig, d = map(np.asarray, (Q, U, sig, d))

    def nll(th):
        phi = _phi(th)
        p = eps_fp + (1 - eps_fp) * burr_pod(Q, U, sig, phi)
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(d * np.log(p) + (1 - d) * np.log(1 - p)).sum()

    # starting values from Ayasse 2024 Eq. 4 (phi5 1.97, phi6 0.88), sigma exponent 1, scale fitted
    th0 = np.array([np.log(1e-3), np.log(1e-3), 1.0, np.log(1.97), np.log(0.88), np.log(1e-3)])
    best = None
    for s7 in (1e-4, 1e-3, 1e-2, 1e-1):
        th0[5] = np.log(s7)
        r = optimize.minimize(nll, th0, method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-6, 'fatol': 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    phi = _phi(best.x)
    return {'phi': [float(v) for v in phi], 'nll': float(best.fun), 'n': int(d.size), 'eps_fp': float(eps_fp)}


class ResponseTable:
    """Response of one LES cell (one tracer) at its realised U10: per Q grid point, POD and summary moments."""

    def __init__(self, cell_id, u10, Q, d, s, sig, min_det=5):
        self.cell_id, self.u10 = cell_id, float(u10)
        Q, d, sig = np.asarray(Q, float), np.asarray(d, int), np.asarray(sig, float)
        s = np.asarray(s, float)  # (n, 3); NaN rows where d == 0
        self.Qgrid = np.unique(Q)
        self.pod, self.mu, self.cov, self.ndet = [], [], [], []
        for q in self.Qgrid:
            m = Q == q
            self.pod.append(d[m].mean())
            det = s[m & (d == 1)]
            self.ndet.append(len(det))
            if len(det) >= min_det:
                self.mu.append(det.mean(0)); self.cov.append(LedoitWolf().fit(det).covariance_)
            else:
                self.mu.append(None); self.cov.append(None)
        self.pod = np.array(self.pod)

    def loglik(self, Qeval, dobs, sobs=None, pod_fn=None):
        """log p(d, s | Q) on Qeval (interpolated in log Q between grid points; outside the grid: nearest).

        pod_fn(Q) overrides the empirical POD with the fitted Burr link (preferred when available)."""
        lq, lg = np.log(Qeval), np.log(self.Qgrid)
        pod = pod_fn(Qeval) if pod_fn is not None else np.interp(lq, lg, self.pod)
        pod = np.clip(pod, 1e-9, 1 - 1e-9)
        if dobs == 0:
            return np.log(1 - pod)
        out = np.log(pod)
        if sobs is None:
            return out
        ll = np.full(lg.size, np.nan)
        for i, (mu, cv) in enumerate(zip(self.mu, self.cov)):
            if mu is not None:
                ll[i] = stats.multivariate_normal.logpdf(np.asarray(sobs), mu, cv, allow_singular=True)
        ok = np.isfinite(ll)
        if ok.sum() == 0:
            return out
        return out + np.interp(lq, lg[ok], ll[ok])


def sigma_u(u10):
    return np.where(u10 > 3.0, 1.5, 0.5 * u10)


def wind_nodes(u_era5, n=15):
    """Gauss-Hermite nodes for the true wind U = U_era5 + eps (PF rows 43, 51); truncated to U > 0.1 m/s and renormalised."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    U = u_era5 + sigma_u(u_era5) * x
    w = w * (U > 0.1)
    return np.clip(U, 0.1, None), w / w.sum()


def overpass_loglik(Qeval, dobs, sobs, u_era5, mode, library=None, case=None, sig=None, no_pod=False):
    """Per-overpass log-likelihood on Qeval, marginalised over the wind error.

    mode 'library': linear interpolation in U10 of the log-likelihood between the bracketing library tables (PF row 59), clipped at
    the library ends. mode 'case': the case-cell table with Q/U similarity (Q x U_cell / U).
    Each table's fitted POD (attribute pod_fn(Q, sigma), if present) is evaluated at the scene precision sig.
    """
    if no_pod and dobs == 0:
        return np.zeros(Qeval.shape)          # ablation: a non-detection carries no information without a POD model

    def pf(t):
        if no_pod:
            return lambda q: np.ones(np.shape(q)) * (1 - 1e-9)   # detection-only: drop the POD factor
        return (lambda q: t.pod_fn(q, sig)) if getattr(t, 'pod_fn', None) is not None and sig is not None else None

    U, w = wind_nodes(u_era5)
    acc = np.full(Qeval.shape, -np.inf)
    for Ui, wi in zip(U, w):
        if mode == 'case':
            ll = case.loglik(Qeval * case.u10 / Ui, dobs, sobs, pf(case))
        else:
            us = np.array([t.u10 for t in library])
            o = np.argsort(us); us = us[o]; tabs = [library[k] for k in o]
            Uc = float(np.clip(Ui, us[0], us[-1]))
            j = int(np.clip(np.searchsorted(us, Uc) - 1, 0, len(us) - 2))
            a = (Uc - us[j]) / (us[j + 1] - us[j])
            ll = (1 - a) * tabs[j].loglik(Qeval, dobs, sobs, pf(tabs[j])) + a * tabs[j + 1].loglik(Qeval, dobs, sobs, pf(tabs[j + 1]))
        acc = np.logaddexp(acc, np.log(wi) + ll)
    return acc
