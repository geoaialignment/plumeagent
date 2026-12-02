"""③-0 E-fit: head-point error model calibrated on real landfill plumes (research/rule_arm_osse/20261103/REGISTRATION.md).

Model for a head z within R_s (2 km of outline s, the PB4 selection region), given the ERA5 downwind unit vector d (n = d rotated
90 deg clockwise):
    p(z | z in R_s) = (1 - pi) f_s(z) / m_s + pi / |R_s|
    f_s(z) = mean_k N(z; X_k + b d, R(d) diag(sa^2, sc^2) R(d)^T),  X_k uniform over the outline (jaynes1968; dogniaux2025)
    m_s    = P(signal head in R_s) (the selection), Monte Carlo with fixed standard-normal draws (common random numbers)
barshalom2009_pdaf: Gaussian measurement with uniform clutter; fisher1922_maximum_likelihood: estimation; field2007: site bootstrap.
Usage: python efit.py fit | boot <n> <worker> <nworkers> | check
Environment (amendment A1 of the ③ registration): EFIT_SRC = pb4c (re-run detector, primary) | catalog (sensitivity);
EFIT_EST = head | up_m; EFIT_LST = 1014 (10-14 LST overpasses, primary) | all. Output efit_<src>_<est>[_<lst>].json.
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy import ndimage
from shapely.geometry import shape
from shapely import contains_xy
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PB = os.path.join(ROOT, 'research', 'physical_basis', '20261102')
OUT = os.path.join(ROOT, 'research', 'rule_arm_osse', '20261103')
DI = os.path.join(ROOT, 'data', 'interim', 'rule_arm_osse')
NX = 10000          # uniform points per outline (PB5, dogniaux2025)
R_M = 2000.0        # PB4 selection radius (D)
GRID = 20.0         # raster spacing of the distance map used for 'z in R_s' (one third of the 60 m pixel; exactness checked in 'check')


class Site:
    def __init__(self, sid, s, rng):
        self.sid = sid
        self.geom = shape(s['outline_utm'])
        self.region = self.geom.buffer(R_M, 64)
        self.area_R = self.region.area
        minx, miny, maxx, maxy = self.geom.bounds
        P = np.zeros((0, 2))
        while len(P) < NX:
            Q = np.stack([rng.uniform(minx, maxx, 4 * NX), rng.uniform(miny, maxy, 4 * NX)], 1)
            P = np.concatenate([P, Q[contains_xy(self.geom, Q[:, 0], Q[:, 1])]])
        self.X = P[:NX]
        # distance-to-outline raster for the membership test z in R_s
        bx0, by0, bx1, by1 = self.region.bounds
        self.x0, self.y1 = bx0 - 2 * GRID, by1 + 2 * GRID
        nx, ny = int((bx1 - bx0) / GRID) + 5, int((by1 - by0) / GRID) + 5
        cx = self.x0 + (np.arange(nx) + 0.5) * GRID; cy = self.y1 - (np.arange(ny) + 0.5) * GRID
        CX, CY = np.meshgrid(cx, cy)
        inside = contains_xy(self.geom, CX.ravel(), CY.ravel()).reshape(ny, nx)
        self.dist = ndimage.distance_transform_edt(~inside) * GRID
        self.Z = np.asarray([p['head_xy'] for p in s['plumes']], float)
        uv = np.asarray([[p['u10'], p['v10']] for p in s['plumes']], float)
        self.U10 = np.hypot(*uv.T)
        self.d = uv / self.U10[:, None]
        self.n = np.stack([self.d[:, 1], -self.d[:, 0]], 1)
        # projections of z - X_k on (d, n): (n_plume, NX)
        D = self.Z[:, None, :] - self.X[None, :, :]
        self.A = np.einsum('ikj,ij->ik', D, self.d); self.C = np.einsum('ikj,ij->ik', D, self.n)

    def in_R(self, P):
        c = ((P[..., 0] - self.x0) / GRID).astype(int); r = ((self.y1 - P[..., 1]) / GRID).astype(int)
        ok = (r >= 0) & (r < self.dist.shape[0]) & (c >= 0) & (c < self.dist.shape[1])
        out = np.zeros(P.shape[:-1], bool)
        out[ok] = self.dist[r[ok], c[ok]] <= R_M
        return out


SRC, EST, LST = os.environ.get('EFIT_SRC', 'pb4c'), os.environ.get('EFIT_EST', 'head'), os.environ.get('EFIT_LST', '1014')
TAG = f'{SRC}_{EST}' + ('' if SRC == 'catalog' else f'_{LST}')


def load_sites(seed=20261103):
    if SRC == 'catalog':
        assert EST == 'head', 'catalog masks are not the re-run masks; only the head is fitted for the catalog'
        S = json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'pb4_plumes.json')))
    else:
        S = json.load(open(os.path.join(ROOT, 'data', 'interim', 'physical_basis', f'pb4c_plumes_{EST}_{LST}.json')))
    rng = np.random.default_rng(seed)
    return [Site(k, v, rng) for k, v in sorted(S.items()) if v['status'] == 'ok' and v['plumes']]


EPS = np.random.default_rng(7).standard_normal((NX, 2))     # fixed draws for the selection mass (CRN)


def unpack(t):
    return t[0], np.exp(t[1]), np.exp(t[2]), 1 / (1 + np.exp(-t[3]))


def site_terms(s, t, idx=None):
    b, sa, sc, pi = unpack(t)
    A, C = (s.A, s.C) if idx is None else (s.A[idx], s.C[idx])
    d, n = (s.d, s.n) if idx is None else (s.d[idx], s.n[idx])
    f = np.exp(-0.5 * (((A - b) / sa) ** 2 + (C / sc) ** 2)).mean(1) / (2 * np.pi * sa * sc)
    m = np.empty(len(d))
    for i in range(len(d)):
        P = s.X + b * d[i] + (sa * EPS[:, :1]) * d[i] + (sc * EPS[:, 1:]) * n[i]
        m[i] = s.in_R(P).mean()
    return f, m, pi


def nll(t, sites, weights=None):
    tot = 0.0
    for j, s in enumerate(sites):
        f, m, pi = site_terms(s, t)
        L = (1 - pi) * f / np.maximum(m, 1e-12) + pi / s.area_R
        w = 1.0 if weights is None else weights[j]
        tot -= w * np.log(np.maximum(L, 1e-300)).sum()
    return tot


def fit(sites, weights=None, t0=(200.0, np.log(300.0), np.log(300.0), 0.0)):
    r = minimize(nll, np.asarray(t0, float), args=(sites, weights), method='Nelder-Mead',
                 options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 4000, 'maxfev': 6000})
    b, sa, sc, pi = unpack(r.x)
    return {'b_m': float(b), 'sigma_a_m': float(sa), 'sigma_c_m': float(sc), 'pi': float(pi), 'nll': float(r.fun),
            'converged': bool(r.success), 'nfev': int(r.nfev), 't': r.x.tolist()}


def p_inside(s, t):
    """P(head inside the outline | head in R_s) for each plume of site s under the model."""
    b, sa, sc, pi = unpack(t)
    out = []
    for i in range(len(s.d)):
        P = s.X + b * s.d[i] + (sa * EPS[:, :1]) * s.d[i] + (sc * EPS[:, 1:]) * s.n[i]
        inR = s.in_R(P); m = inR.mean()
        m_in = contains_xy(s.geom, P[:, 0], P[:, 1]).mean()
        out.append(((1 - pi) * m_in / max(m, 1e-12) + pi * s.geom.area / s.area_R))
    return np.asarray(out)


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(DI, exist_ok=True)
    mode = sys.argv[1]
    t0 = time.time()
    sites = load_sites()
    print('loaded', len(sites), 'sites', sum(len(s.Z) for s in sites), 'plumes', round(time.time() - t0, 1), 's', flush=True)
    if mode == 'check':
        s = sites[0]
        P = s.X[:2000] + np.random.default_rng(1).normal(0, 1500, (2000, 2))
        exact = np.asarray(s.region.contains_xy(P[:, 0], P[:, 1])) if hasattr(s.region, 'contains_xy') else contains_xy(s.region, P[:, 0], P[:, 1])
        print('raster vs exact membership agreement', float(np.mean(exact == s.in_R(P))))
        t = np.array([200.0, np.log(300), np.log(300), 0.0]); t1 = time.time(); nll(t, sites); print('one nll eval', round(time.time() - t1, 2), 's')
        return
    if mode == 'fit':
        R = {'pooled': fit(sites)}
        U = np.concatenate([s.U10 for s in sites]); q = np.percentile(U, [100 / 3, 200 / 3])
        R['U10_tertile_edges'] = q.tolist()
        for k, (lo, hi) in enumerate(((0, q[0]), (q[0], q[1]), (q[1], 99))):
            sub = []
            for s in sites:
                idx = np.nonzero((s.U10 >= lo) & (s.U10 < hi))[0]
                if len(idx):
                    c = object.__new__(Site); c.__dict__.update(s.__dict__)
                    c.Z, c.U10, c.d, c.n, c.A, c.C = s.Z[idx], s.U10[idx], s.d[idx], s.n[idx], s.A[idx], s.C[idx]
                    sub.append(c)
            R[f'tertile_{k}'] = fit(sub, t0=R['pooled']['t']) | {'n_plumes': int(sum(len(c.Z) for c in sub))}
        # leave-one-site-out inside/outside prediction
        loso = []
        for j, s in enumerate(sites):
            fj = fit(sites[:j] + sites[j + 1:], t0=R['pooled']['t'])
            pin = p_inside(s, np.asarray(fj['t']))
            obs = contains_xy(s.geom, s.Z[:, 0], s.Z[:, 1])
            loso += [{'site': s.sid, 'p_inside': float(p), 'inside': bool(o)} for p, o in zip(pin, obs)]
            print('loso', j, s.sid, round(fj['b_m']), round(fj['sigma_a_m']), round(fj['sigma_c_m']), round(fj['pi'], 3), flush=True)
        R['loso'] = loso
        json.dump(R, open(os.path.join(OUT, f'efit_{TAG}.json'), 'w'), indent=1)
        print(json.dumps({k: v for k, v in R.items() if k != 'loso'}, indent=1))
    if mode == 'boot':
        nb, wk, nw = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        t_hat = json.load(open(os.path.join(OUT, f'efit_{TAG}.json')))['pooled']['t']
        outp = os.path.join(DI, f'efit_boot_{TAG}_w{wk}.jsonl')
        done = sum(1 for _ in open(outp)) if os.path.exists(outp) else 0
        for b in range(done, nb // nw):
            pick = np.random.default_rng([20261103, wk, b]).choice(len(sites), len(sites))   # per-replicate seed: resumable
            w = np.bincount(pick, minlength=len(sites)).astype(float)
            keep = [j for j in range(len(sites)) if w[j] > 0]
            r = fit([sites[j] for j in keep], w[keep], t0=t_hat)
            open(outp, 'a').write(json.dumps(r) + '\n')
            print(wk, b, round(r['b_m']), round(r['sigma_a_m']), round(r['sigma_c_m']), round(r['pi'], 3), flush=True)


if __name__ == '__main__':
    main()
