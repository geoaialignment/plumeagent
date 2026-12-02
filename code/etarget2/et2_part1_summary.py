"""E-target 2 Part 1 summary (DESIGN_DRAFT.md v2 §1). Post hoc, descriptive; no confirmatory claim.

Forecasts per head: D (outline/disc prior), Df (D with flagged heads unforecast), Drec (AF cells: evidence prior from the record at the
truth level), A (500 m rule), always attribute, clim_hat (1 - pi-hat, the forecaster's share), clim_cell (1 - pi of the cell: an
oracle diagnostic, not an available forecast). Unforecast heads (Df exclusions, A's invalid overpasses) are imputed at 1 - pi-hat for
the probability measures and are unasserted for the decision measures.
Primary estimand: facility-primary Brier score, i.e. per facility the mean squared error over its head occurrences in the stratum
(pooled over cells and replicates), then the mean over facilities (C; a new weighting, not E-target 1's mean of case means). Paired differences on the same heads.
Intervals: facility-cluster bootstrap (field2007), 2,000 resamples, seed 20261111; conditional on these facilities and the frozen model
(coverage at 29-38 unbalanced clusters not validated; FREEZE L9). MCSE: delete-one-replicate jackknife of the displayed estimator
(the estimator recomputed with each replicate block removed; SE = sqrt((R - 1)/R * sum (theta_(r) - mean)^2); C, an adaptation,
since Morris 2019 Table 6 gives SD/sqrt(n) for means over repetitions only). Bootstrap per stratum over the facilities that have heads
in it (29 for AF strata, 38 for U strata).
Secondary: head-pooled binned decomposition (stephenson2008 Eq. 7 and Sect. 2c GRES; murphy1973 Eq. 6 terms; 10 equal-width bins as
pb_extra.brier_exact; the stored wbc is half the paper's WBC), bootstrap interval only (no MCSE for these nonlinear pooled terms).
Mechanism (site heads, D): share with beta < 0.90, mean beta and mean truth along-wind error, by along-wind error bin and by U10
wind cell, per law (R, R3, T). Site heads are drawn conditional on lying in R_s (et_generate), so the far-downwind tail is truncated.
"""
import glob, json, os, sys
import numpy as np

NBIN, NB, SEED = 10, 2000, 20261111
METHODS = ('D', 'Df', 'Drec', 'A', 'always_attribute', 'clim_hat', 'clim_cell')
LEVELS = (0.66, 0.90, 0.99)
PAIRS = (('D', 'always_attribute'), ('D', 'clim_hat'), ('D', 'clim_cell'), ('Df', 'always_attribute'), ('Df', 'D'), ('D', 'A'),
         ('Drec', 'D'), ('Drec', 'always_attribute'))
A_EDGES = (-np.inf, -250.0, 0.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, np.inf)     # along-wind error bins, m (C)


def terms(st):
    """st: [..., NBIN, 5] sums (n, F, O, FF, FO) -> decomposition terms over the leading axes."""
    n_b, F, O, FF, FO = (st[..., i] for i in range(5))
    n = n_b.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        fb = np.where(n_b > 0, F / np.where(n_b > 0, n_b, 1), 0.0); ob = np.where(n_b > 0, O / np.where(n_b > 0, n_b, 1), 0.0)
        obar = O.sum(-1) / n
        rel = (n_b * (fb - ob) ** 2).sum(-1) / n
        res = (n_b * (ob - obar[..., None]) ** 2).sum(-1) / n
        wbv = (FF - n_b * fb ** 2).sum(-1) / n
        wbc = (FO - n_b * fb * ob).sum(-1) / n
        bs = (FF - 2 * FO + O).sum(-1) / n
    return {'brier': bs, 'reliability': rel, 'resolution': res, 'uncertainty': obar * (1 - obar), 'wbv': wbv, 'wbc': wbc,
            'gres': res - wbv + 2 * wbc, 'n': n}


def add_stats(st, f, o):
    k = np.clip((f * NBIN).astype(int), 0, NBIN - 1)
    np.add.at(st, (k, 0), 1.0); np.add.at(st, (k, 1), f); np.add.at(st, (k, 2), o)
    np.add.at(st, (k, 3), f * f); np.add.at(st, (k, 4), f * o)


def wind_cell(u):
    from osse import WINDS
    return float(WINDS[np.argmin(abs(WINDS - u))])


def fp_ci(sse, n, idx):
    """facility-primary mean of sse/n over facilities with n > 0, for the bootstrap index matrix idx [NB, nf]."""
    ok = n > 0
    v = np.where(ok, sse / np.where(ok, n, 1), np.nan)
    return np.nanmean(v[idx], axis=1)


def fp_point(sse, n):
    """sse, n: [nf] -> facility-primary mean over facilities with n > 0."""
    ok = n > 0
    return float(np.mean(sse[ok] / n[ok])) if ok.any() else float('nan')


def jack(sse, n):
    """sse, n: [nf, R] -> delete-one-replicate jackknife SE of fp_point(sse.sum(1), n.sum(1))."""
    R = sse.shape[1]
    th = np.array([fp_point(sse.sum(1) - sse[:, r], n.sum(1) - n[:, r]) for r in range(R)])
    return float(np.sqrt((R - 1) / R * np.sum((th - th.mean()) ** 2)))


def jack_diff(sa, na, sb, nb):
    R = sa.shape[1]
    def est(drop):
        A, NA = sa.sum(1), na.sum(1); Bs, NB_ = sb.sum(1), nb.sum(1)
        if drop is not None:
            A, NA, Bs, NB_ = A - sa[:, drop], NA - na[:, drop], Bs - sb[:, drop], NB_ - nb[:, drop]
        ok = (NA > 0) & (NB_ > 0)
        return float(np.mean(A[ok] / NA[ok] - Bs[ok] / NB_[ok]))
    th = np.array([est(r) for r in range(R)])
    return float(np.sqrt((R - 1) / R * np.sum((th - th.mean()) ** 2)))


def main(outd, summary):
    here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(os.path.dirname(here))
    sys.path.insert(0, os.path.join(root, 'experiments', 'etarget')); sys.path.insert(0, os.path.join(root, 'experiments', 'rule_arm_osse'))
    import et_generate as G
    pi_hat = G.PIS[1]
    files = sorted(glob.glob(os.path.join(outd, '*.json')))
    facs = [json.load(open(f)) for f in files]
    nf = len(facs); reps = facs[0]['reps']; R = len(reps); rix = {r: i for i, r in enumerate(reps)}
    M = len(METHODS)
    SSE, N, ST, DC = {}, {}, {}, {}        # key -> [nf, R, M]; [nf, R, M]; [nf, M, NBIN, 5]; [nf, M, L, 4]
    MECH = {}                              # (law, kind, axis, bin) -> [nf, 3] (n site heads, n beta < 0.90, sum beta)

    def keys(law, pl, kind):
        return [('law', law), ('law_pos', law, kind), ('law_pi', law, pl), ('law_pi_pos', law, pl, kind)]

    for fi, F in enumerate(facs):
        for row in F['rows']:
            if not row['h']:
                continue
            law, pi, pos = F['cells'][row['ci']]
            kind = pos[0]; pl = 'pi_hat' if abs(pi - pi_hat) < 1e-12 else f'pi_{pi:.3f}'
            ri = rix[row['rep']]; H = row['h']
            y = np.array([h[1] for h in H], float)
            raw = {'D': [h[4] for h in H], 'Df': [h[5] for h in H], 'Drec': [h[7] for h in H] if kind == 'AF' else None,
                   'A': [h[6] for h in H], 'always_attribute': [1.0] * len(H), 'clim_hat': [1.0 - pi_hat] * len(H),
                   'clim_cell': [1.0 - pi] * len(H)}
            for key in keys(law, pl, kind):
                if key not in SSE:
                    SSE[key] = np.zeros((nf, R, M)); N[key] = np.zeros((nf, R, M))
                    ST[key] = np.zeros((nf, M, NBIN, 5)); DC[key] = np.zeros((nf, M, len(LEVELS), 4))
                for mi, m in enumerate(METHODS):
                    r = raw[m]
                    if r is None:
                        continue
                    f = np.array([1.0 - pi_hat if v is None else v for v in r], float)
                    SSE[key][fi, ri, mi] += ((f - y) ** 2).sum(); N[key][fi, ri, mi] += len(f)
                    add_stats(ST[key][fi, mi], f, y)
                    for li, c in enumerate(LEVELS):
                        att = np.array([v is not None and v >= c for v in r])
                        DC[key][fi, mi, li] += [(y == 0).sum(), (att & (y == 0)).sum(), (y == 1).sum(), (att & (y == 1)).sum()]
            for h in H:
                if not h[1]:
                    continue
                miss = h[4] < 0.90
                bins = [('along_wind_error_m', int(np.searchsorted(A_EDGES, h[9], side='right') - 1)),
                        ('u10_cell', wind_cell(h[8])), ('t_out_of_wind_range', bool(h[11]))]
                for kk in (kind, 'all'):
                    for ax, b in bins:
                        q = MECH.setdefault((law, kk, ax, b), np.zeros((nf, 4)))
                        q[fi] += [1, miss, h[4], h[9]]
    def boot_idx(elig):
        rng = np.random.default_rng(SEED)
        return elig[rng.integers(0, len(elig), (NB, len(elig)))]
    out = {'label': 'E-target 2 Part 1, post hoc descriptive', 'facilities': [F['facility'] for F in facs], 'n_facilities': nf,
           'replicates': reps, 'methods': METHODS, 'pi_hat': pi_hat, 'n_boot': NB, 'seed': SEED, 'nbin': NBIN,
           'along_wind_edges_m': [None if not np.isfinite(e) else e for e in A_EDGES], 'strata': {}, 'mechanism': {}}
    for key in sorted(SSE, key=str):
        sse, n = SSE[key], N[key]
        sse_f, n_f = sse.sum(1), n.sum(1)                                  # [nf, M]
        res = {'n_head_occurrences': int(n_f[:, 0].sum()), 'n_facilities': int((n_f[:, 0] > 0).sum()), 'methods': {}, 'differences': {}}
        idx = boot_idx(np.nonzero(n_f[:, 0] > 0)[0])
        pooled = terms(ST[key].sum(0)); boot_t = terms(ST[key][idx].sum(1))
        for mi, m in enumerate(METHODS):
            if n_f[:, mi].sum() == 0:
                continue
            ok = n_f[:, mi] > 0
            pt = float(np.mean(sse_f[ok, mi] / n_f[ok, mi]))
            b = fp_ci(sse_f[:, mi], n_f[:, mi], idx)
            r = {'brier_fp': {'point': pt, 'ci': [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
                              'mcse_jackknife': jack(sse[:, :, mi], n[:, :, mi])}}
            for t in ('brier', 'reliability', 'resolution', 'gres', 'uncertainty', 'wbv', 'wbc'):
                r[f'{t}_pooled'] = {'point': float(pooled[t][mi]), 'ci': [float(np.nanpercentile(boot_t[t][:, mi], 2.5)),
                                                                      float(np.nanpercentile(boot_t[t][:, mi], 97.5))]}
            d = DC[key][:, mi].sum(0)
            r['decisions'] = {f'c{c}': {'n_other': int(d[li, 0]), 'other_attributed': int(d[li, 1]), 'n_site': int(d[li, 2]),
                                        'site_attributed': int(d[li, 3])} for li, c in enumerate(LEVELS)}
            res['methods'][m] = r
        for a, bb in PAIRS:
            ia, ib = METHODS.index(a), METHODS.index(bb)
            ok = (n_f[:, ia] > 0) & (n_f[:, ib] > 0)
            if not ok.any():
                continue
            dv = np.where(ok, sse_f[:, ia] / np.where(n_f[:, ia] > 0, n_f[:, ia], 1) - sse_f[:, ib] / np.where(n_f[:, ib] > 0, n_f[:, ib], 1), np.nan)
            bd = np.nanmean(dv[idx], axis=1)
            res['differences'][f'{a} - {bb}'] = {'brier_fp': {'point': float(np.nanmean(dv)),
                                                              'ci': [float(np.nanpercentile(bd, 2.5)), float(np.nanpercentile(bd, 97.5))],
                                                              'mcse_jackknife': jack_diff(sse[:, :, ia], n[:, :, ia], sse[:, :, ib], n[:, :, ib])}}
        out['strata']['|'.join(map(str, key))] = res
    for (law, kk, ax, b), q in sorted(MECH.items(), key=lambda x: str(x[0])):
        tot = q.sum(0)
        bs = q[boot_idx(np.nonzero(q[:, 0] > 0)[0])].sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            ms = bs[:, 1] / bs[:, 0]
        out['mechanism'].setdefault(f'{law}|{kk}|{ax}', {})[str(b)] = {
            'n_site_heads': int(tot[0]), 'share_beta_below_0.90': float(tot[1] / tot[0]) if tot[0] else None,
            'ci': [float(np.nanpercentile(ms, 2.5)), float(np.nanpercentile(ms, 97.5))] if tot[0] else None,
            'mean_beta': float(tot[2] / tot[0]) if tot[0] else None, 'mean_along_wind_error_m': float(tot[3] / tot[0]) if tot[0] else None,
            'n_facilities': int((q[:, 0] > 0).sum())}
    # matched contrasts (facility-primary, facilities present in both strata; paired bootstrap over those facilities):
    # AF - U on the outline facilities, and R3 - R / T - R on the same facilities, for D, per pi
    out['contrasts'] = {}
    mi = METHODS.index('D')
    def fpv(key):
        n_f = N[key].sum(1)[:, mi]; s_f = SSE[key].sum(1)[:, mi]
        return np.where(n_f > 0, s_f / np.where(n_f > 0, n_f, 1), np.nan)
    pls = sorted({k[2] for k in SSE if k[0] == 'law_pi_pos'})
    pairs = [(f'AF - U | {law} | {pl}', ('law_pi_pos', law, pl, 'AF'), ('law_pi_pos', law, pl, 'U')) for law in ('R', 'R3', 'T') for pl in pls]
    pairs += [(f'{l2} - R | {pl} | {kind}', ('law_pi_pos', l2, pl, kind), ('law_pi_pos', 'R', pl, kind))
              for l2 in ('R3', 'T') for pl in pls for kind in ('U', 'AF')]
    for name, ka, kb in pairs:
        if ka not in SSE or kb not in SSE:
            continue
        va, vb = fpv(ka), fpv(kb)
        elig = np.nonzero(np.isfinite(va) & np.isfinite(vb))[0]
        dv = (va - vb)[elig]
        rng = np.random.default_rng(SEED)
        bd = np.array([dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(NB)])
        out['contrasts'][name] = {'point': float(dv.mean()), 'ci': [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                                  'n_facilities': int(len(elig))}
    os.makedirs(os.path.dirname(summary), exist_ok=True)
    json.dump(out, open(summary, 'w'), indent=1)
    print(f'{len(SSE)} strata, {len(MECH)} mechanism bins -> {summary}')
