"""E-target case manifest (DESIGN_DRAFT.md v7.1 §8), built before any paid run. Deterministic; code hashes recorded.

Case set (C): one draw (replicate 0) per case at pi-hat, laws R and T (R3 in D only, through the factorial):
- S, U, N: every facility, source position U;
- AF-c: every outline facility with a feasible placement; the Omidi pair and the truth level drawn with
  numpy Generator([20261112, facility index]) among the feasible (pair, level) placements;
- AF-m: the same truth cell; the record at another feasible level of the same pair (drawn with the same generator; facilities whose
  pair has one level only are skipped and counted);
- AF-u: the U cell; the record at the AF-c (pair, level).
Reported before any arm runs: D responses (both exclusion configurations), outcome-validity counts (cases where always hold, an empty
forecast or always attribute coincides with D), and AF discrimination (cases where D with the evidence prior differs from D with
the outline prior at any level).
Usage: envs/mapl/bin/python experiments/etarget/et_manifest.py -> research/etarget/20261104/case_manifest.json
"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import et_generate as G, et_tools as T, et_score as S
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'research', 'etarget', '20261104', 'case_manifest.json')
CODE = ['et_generate.py', 'et_score.py', 'et_tools.py', 'et_loop.py', 'af_prior.py', 'et_masks.py', 'et_gazetteer.py', 'et_manifest.py']


def main():
    F = G.load_facilities()
    pi_hat = G.PIS[1]
    cases, skipped = [], []
    for fac in F:
        cells = G.cells(fac)
        for law in ('R', 'T'):
            cu = next(i for i, c in enumerate(cells) if c[0] == law and c[1] == pi_hat and c[2][0] == 'U')
            for sit in ('S', 'U', 'N'):
                cases.append({'facility': fac.sid, 'situation': sit, 'cell': cu, 'rep': 0, 'record': None, 'law': law})
            if fac.support != 'outline':
                continue
            opts = [(lf, lev) for lf in G.AFP.OMIDI_AF for lev in (fac.placement(lf) or {})]
            if not opts:
                skipped.append((fac.sid, 'no feasible placement')); continue
            rng = np.random.default_rng([20261112, fac.idx])
            lf, lev = opts[int(rng.integers(len(opts)))]
            caf = next(i for i, c in enumerate(cells) if c[0] == law and c[1] == pi_hat and c[2] == ('AF', lf, lev))
            cases.append({'facility': fac.sid, 'situation': 'AF-c', 'cell': caf, 'rep': 0, 'record': None, 'law': law, 'pair': [lf, lev]})
            others = [l2 for l2 in fac.placement(lf) if l2 != lev]
            if others:
                lm = others[int(rng.integers(len(others)))]
                cases.append({'facility': fac.sid, 'situation': 'AF-m', 'cell': caf, 'rep': 0, 'record': [lf, lm], 'law': law})
            else:
                skipped.append((fac.sid, law, 'AF-m: one level only'))
            cases.append({'facility': fac.sid, 'situation': 'AF-u', 'cell': cu, 'rep': 0, 'record': [lf, lev], 'law': law})
    FB = {f.sid: f for f in F}
    ov = {'n': 0, 'hold_coincides': 0, 'empty_coincides': 0, 'always_attribute_coincides': 0, 'no_heads': 0}
    disc = {'af_cases': 0, 'evidence_differs_from_outline': 0}
    for c in cases:
        case = T.build_case(FB[c['facility']], c['situation'], c['cell'], c['rep'], tuple(c['record']) if c['record'] else None)
        c['case_id'] = case['case_id']; c['n_heads'] = len(case['heads'])
        tid, why = T.d_n_target(case); U = list(case['heads'])
        c['D_N'] = {'target': tid, 'handoff_reason': why}
        if tid is None:
            continue
        D = [x[1] for x in T.d_responses(case, tid)]
        c['D_configs'] = len(D)
        ov['n'] += 1
        if not D[0]['beta']:
            ov['no_heads'] += 1
        hold = {'status': 'handoff', 'handoff_reason': 'no_landfill_found', 'candidates': set()}
        empty = {**D[0], 'beta': {}, 'site_probability': None, 'ipcc_term': None}
        alw = {**D[0], 'beta': {k: 1.0 for k in D[0]['beta']}, 'excluded': set(), 'site_probability': 1.0 if D[0]['beta'] else None,
               'ipcc_term': 'virtually certain' if D[0]['beta'] else None}
        ov['hold_coincides'] += S.agree(hold, D, U)[0]
        ov['empty_coincides'] += S.agree(empty, D, U)[0]
        ov['always_attribute_coincides'] += S.agree(alw, D, U)[0]
        if case['record'] is not None:
            disc['af_cases'] += 1
            sess = T.Session(case, 'C'); sess.revealed = True; sess.reference_side = True
            a0 = sess.t_associate(tid, 'pda', 'outline', [])['values']
            a1 = sess.t_associate(tid, 'pda', 'evidence', [])['values']
            ch = any((a0[k] >= lv) != (a1[k] >= lv) for k in a0 for lv in S.LEVELS)
            disc['evidence_differs_from_outline'] += ch
            c['af_decision_differs'] = bool(ch)
    counts = {}
    for c in cases:
        counts[c['situation']] = counts.get(c['situation'], 0) + 1
    code = {f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in CODE}
    res = {'version': 1, 'pi_hat': pi_hat, 'code_sha256': code, 'counts_per_arm': counts, 'n_cases_per_arm': len(cases),
           'skipped': skipped, 'outcome_validity': ov, 'af_discrimination': disc, 'cases': cases}
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ('counts_per_arm', 'n_cases_per_arm', 'skipped', 'outcome_validity', 'af_discrimination')}))


if __name__ == '__main__':
    main()
