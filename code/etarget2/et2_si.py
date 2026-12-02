"""Supplementary tables S2-S5 for the landfill attribution paper, generated only from part1_factorial.json and part2_choices.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(ROOT, 'research', 'etarget2', '20261106')
LAW = {'R': 'Fitted (R)', 'R3': 'Wind-tercile fitted (R3)', 'T': 'LES-derived (T)'}
PI = [('pi_0.009', '0.009'), ('pi_hat', '0.055'), ('pi_0.115', '0.115')]
POS = {'U': 'uniform', 'AF': 'active face'}


def c(x, p=3):
    return f"{x['point']:.{p}f} [{x['ci'][0]:.{p}f}, {x['ci'][1]:.{p}f}]"


def main():
    P1 = json.load(open(os.path.join(D, 'part1_factorial.json'))); P2 = json.load(open(os.path.join(D, 'part2_choices.json')))
    S = P1['strata']; L = []
    L += ['**Table S2.** Brier score per error law, other-source share and source position (facility-primary mean over 20 replicates; '
          '95 % facility-cluster bootstrap interval; Monte Carlo standard error by delete-one-replicate jackknife in parentheses). '
          'Procedure: outline prior, no exclusion. Unforecast heads are scored at 1 − π̂.', '',
          '| Law | π | Source | Facilities | Procedure (MCSE) | Procedure, flagged excluded | Procedure with record | 500 m rule | Always attribute | Base rate 1 − π̂ |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for law in ('R', 'R3', 'T'):
        for pl, pn in PI:
            for k in ('U', 'AF'):
                s = S[f'law_pi_pos|{law}|{pl}|{k}']; m = s['methods']
                rec = c(m['Drec']['brier_fp']) if 'Drec' in m else 'n/a'
                L.append(f"| {LAW[law]} | {pn} | {POS[k]} | {s['n_facilities']} | {c(m['D']['brier_fp'])} ({m['D']['brier_fp']['mcse_jackknife']:.4f}) | "
                         f"{c(m['Df']['brier_fp'])} | {rec} | {m['A']['brier_fp']['point']:.3f} | {c(m['always_attribute']['brier_fp'])} | {c(m['clim_hat']['brier_fp'])} |")
    L += ['', '**Table S3.** Paired differences of the procedure against the constants (same heads; facility-cluster interval).', '',
          '| Law | π | Source | Procedure − always attribute | Procedure − base rate | Flagged excluded − procedure |', '|---|---|---|---|---|---|']
    for law in ('R', 'R3', 'T'):
        for pl, pn in PI:
            for k in ('U', 'AF'):
                d = S[f'law_pi_pos|{law}|{pl}|{k}']['differences']
                L.append(f"| {LAW[law]} | {pn} | {POS[k]} | {c(d['D - always_attribute']['brier_fp'], 4)} | {c(d['D - clim_hat']['brier_fp'], 4)} | {c(d['Df - D']['brier_fp'], 4)} |")
    L += ['', '**Table S4.** Binned decomposition of the procedure\'s Brier score (uniform sources; heads pooled; ten equal-width bins; '
          'BS = REL − RES + UNC + WBV − WBC and GRES = RES − WBV + WBC, where REL is reliability, RES resolution, UNC uncertainty, WBV the within-bin variance of the forecasts and WBC twice their within-bin covariance with the outcomes; Stephenson et al., 2008).', '',
          '| Law | π | Brier | Reliability | Generalized resolution | Uncertainty |', '|---|---|---|---|---|---|']
    for law in ('R', 'R3', 'T'):
        for pl, pn in PI:
            r = S[f'law_pi_pos|{law}|{pl}|U']['methods']['D']
            L.append(f"| {LAW[law]} | {pn} | {r['brier_pooled']['point']:.4f} | {c(r['reliability_pooled'], 4)} | {c(r['gres_pooled'], 4)} | {r['uncertainty_pooled']['point']:.4f} |")
    M = P1['mechanism']
    labs = ['< −250', '−250 to 0', '0–250', '250–500', '500–750', '750–1,000', '1,000–1,500', '> 1,500']
    L += ['', '**Table S5.** Total site-head counts and the fraction with β < 0.90 within each bin of true along-wind displacement of the head from its source (uniform sources; all shares).', '',
          '| Displacement (m) | Fitted (R): heads, share | Wind-tercile (R3): heads, share | LES-derived (T): heads, share |', '|---|---|---|---|']
    for i, lab in enumerate(labs):
        cells = []
        for law in ('R', 'R3', 'T'):
            v = M[f'{law}|U|along_wind_error_m'].get(str(i))
            cells.append(f"{v['n_site_heads']}, {v['share_beta_below_0.90']:.3f}" if v else '0, n/a')
        L.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
    L += ['', '**Table S6.** Mean true along-wind displacement of all site heads and the fraction with β < 0.90, by 10 m wind cell (uniform sources; all shares).', '',
          '| Wind cell (m s⁻¹) | R: displacement (m), share | R3: displacement (m), share | T: displacement (m), share |', '|---|---|---|---|']
    for w in ('0.86', '1.79', '2.8', '4.26', '6.96'):
        cells = [f"{M[f'{law}|U|u10_cell'][w]['mean_along_wind_error_m']:.0f}, {M[f'{law}|U|u10_cell'][w]['share_beta_below_0.90']:.3f}" for law in ('R', 'R3', 'T')]
        L.append(f'| {w} | ' + ' | '.join(cells) + ' |')
    B = P2['bridge_loss_vs_references']
    G = [('luna C', 'gpt-6-luna, with tools'), ('haiku C r0', 'Haiku run 1, with tools'), ('haiku C r1', 'Haiku run 2, with tools'),
         ('haiku C r2', 'Haiku run 3, with tools'), ('luna B', 'gpt-6-luna, without tools'), ('haiku B', 'Haiku, without tools')]
    L += ['', '**Table S7.** Agent loss on the 402 evaluation cases against the references, per truth error law (facility-primary; facility-cluster interval).', '',
          '| Configuration | Law | Loss | − always attribute | − base rate | − procedure, flagged excluded |', '|---|---|---|---|---|---|']
    for g, gl in G:
        for law in ('R', 'T'):
            e = B['groups'][g][law]
            L.append(f"| {gl} | {LAW[law]} | {e['loss_clim']['point']:.3f} | {c(e['minus_always_attribute'])} | {c(e['minus_climatological'])} | {c(e['minus_D_flagged'])} |")
    for law in ('R', 'T'):
        r = B['references'][law]
        L.append(f"| References | {LAW[law]} | procedure {r['D']['point']:.3f}; flagged excluded {r['D_flagged']['point']:.3f}; always attribute {r['always_attribute']['point']:.3f}; base rate {r['climatological']['point']:.3f} | | | |")
    open(os.path.join(ROOT, 'manuscript', 'etarget_2026', 'si_tables_generated.md'), 'w').write('\n'.join(L) + '\n')
    print('ok')


if __name__ == '__main__':
    main()
