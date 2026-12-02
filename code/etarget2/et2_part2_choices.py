"""E-target 2 Part 2 (DESIGN_DRAFT.md v2 §2): the agent's choice-level departures and their physical cost, per truth law.
Post hoc, free: reads only the frozen E-target 1 scoring output (research/etarget/20261104/run/analysis_rows.json, et_analyze v-frozen).

- b-agree: as registered (no departure from one allowed D configuration).
- choice agreement: b-agree, or every listed departure is in the `statement` stage (et_score.compare order: the stage after all
  choices). This is what a tool-composed statement (C2) would turn into agreement, since the C verifier already ties the numbers to
  the associate output (et_tools.verify) and et_analyze.d_on_choices composes D on the arm's choices.
- stage cost = L(D on the arm's choices) - L(D); action cost = L(arm) - L(D on the arm's choices); positive = worse; both
  imputations (et_score.decompose, registered E-4). Here per law and situation.
Proportions: Clopper-Pearson 95 % (case unit; independence-based, descriptive) and the facility-cluster bootstrap of the
facility-primary rate. Means: facility-primary with the facility bootstrap (2,000; seed 20261111).
Output: research/etarget2/20261106/part2_choices.json
"""
import json, os
import numpy as np
from scipy.stats import beta as B

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
ROWS = os.path.join(ROOT, 'research', 'etarget', '20261104', 'run', 'analysis_rows.json')
OUT = os.path.join(ROOT, 'research', 'etarget2', '20261106', 'part2_choices.json')
NB, SEED = 2000, 20261111


def cp(k, n, a=0.05):
    if n == 0:
        return [None, None]
    return [float(B.ppf(a / 2, k, n - k + 1)) if k else 0.0, float(B.ppf(1 - a / 2, k + 1, n - k)) if k < n else 1.0]


def fac_stats(items):
    """items: [(facility, value)] -> facility-primary mean and bootstrap CI."""
    facs = sorted({f for f, _ in items})
    m = np.array([np.mean([v for f2, v in items if f2 == f]) for f in facs])
    rng = np.random.default_rng(SEED)
    b = np.array([m[rng.integers(0, len(m), len(m))].mean() for _ in range(NB)])
    return {'point': float(m.mean()), 'ci': [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], 'n_facilities': len(facs)}


def main():
    R = json.load(open(ROWS))
    out = {'label': 'E-target 2 Part 2, post hoc on the frozen E-target 1 run', 'source': ROWS, 'groups': {}}
    def group(r):
        return f"{r['backbone']} {r['arm']}" + (f" r{r['rep']}" if r['backbone'] == 'haiku' and r['arm'] == 'C' else '')
    G = {}
    for r in R:
        for law in (r['law'], 'all'):
            for sit in (r['situation'], 'all'):
                G.setdefault(group(r), {}).setdefault(f'{law}|{sit}', []).append(r)
    for g, D in G.items():
        for key, rows in D.items():
            n = len(rows)
            ba = [bool(r['b_agree']) for r in rows]
            ca = [bool(r['b_agree']) or (r['status'] != 'invalid' and len(r['departures']) > 0 and
                                          all(d[0] == 'statement' for d in r['departures'])) for r in rows]
            e = {'n': n,
                 'b_agree': {'k': sum(ba), 'rate': sum(ba) / n, 'cp': cp(sum(ba), n),
                             'fp': fac_stats([(r['facility'], float(x)) for r, x in zip(rows, ba)])},
                 'choice_agree': {'k': sum(ca), 'rate': sum(ca) / n, 'cp': cp(sum(ca), n),
                                  'fp': fac_stats([(r['facility'], float(x)) for r, x in zip(rows, ca)])}}
            for imp in ('clim', 'ref'):
                for c in ('stage_cost', 'action_cost', 'total_cost'):
                    it = [(r['facility'], r['e4']['decompose'][imp][c]) for r in rows
                          if r['e4'].get('decompose') and r['e4']['decompose'].get(imp) and r['e4']['decompose'][imp].get(c) is not None]
                    e[f'{c}_{imp}'] = fac_stats(it) if it else None
            out['groups'].setdefault(g, {})[key] = e
    # reference line: the cost of the ④ flagged-head exclusion itself, L(D_flagged) - L(D), per law and situation, on the same cases
    # (D_flagged = D on cases without a flagged head), from the frozen per-case references (analysis_cases.json)
    C = json.load(open(ROWS.replace('analysis_rows.json', 'analysis_cases.json')))
    law_of = {r['case_id']: (r['law'], r['situation'], r['facility']) for r in R}
    ref = {}
    for cid, c in C.items():
        if cid not in law_of:
            continue
        law, sit, fac = law_of[cid]
        for imp in ('clim', 'ref'):
            dl = c['refs']['D']['loss'][imp]
            df = c['refs']['D_flagged']['loss'][imp] if 'D_flagged' in c['refs'] else dl
            for k in (f'{law}|{sit}', f'{law}|all', f'all|{sit}', 'all|all'):
                ref.setdefault(imp, {}).setdefault(k, []).append((fac, df - dl))
    out['reference_flag_exclusion_cost'] = {imp: {k: fac_stats(v) for k, v in d.items()} for imp, d in ref.items()}
    # per case: is the arm's stage cost exactly the case's flag-exclusion cost (the agent chose the allowed D_flagged configuration)?
    dfd = {cid: ((c['refs']['D_flagged']['loss']['clim'] if 'D_flagged' in c['refs'] else c['refs']['D']['loss']['clim'])
                 - c['refs']['D']['loss']['clim']) for cid, c in C.items()}
    eq = {}
    for r in R:
        sc = r['e4'].get('decompose', {}).get('clim', {}).get('stage_cost')
        if sc is None:
            continue
        for law in (r['law'], 'all'):
            e = eq.setdefault(group(r), {}).setdefault(law, {'n': 0, 'stage_cost_equals_flag_cost': 0, 'stage_cost_zero': 0})
            e['n'] += 1
            e['stage_cost_equals_flag_cost'] += abs(sc - dfd[r['case_id']]) < 1e-12 and abs(dfd[r['case_id']]) > 0
            e['stage_cost_zero'] += abs(sc) < 1e-12
    out['stage_cost_identity'] = eq
    # bridge: each group's full-universe loss (clim) against the references on the same cases, per law (facility-primary; paired)
    br = {}
    for g in sorted({group(r) for r in R}):
        for law in ('R', 'T', 'all'):
            rows = [r for r in R if group(r) == g and (law == 'all' or r['law'] == law)]
            e = {'loss_clim': fac_stats([(r['facility'], r['e4']['loss']['clim']) for r in rows])}
            for ref in ('D', 'D_flagged', 'always_attribute', 'climatological'):
                it = []
                for r in rows:
                    rf = C[r['case_id']]['refs']
                    rl = rf[ref]['loss']['clim'] if ref in rf else rf['D']['loss']['clim']
                    it.append((r['facility'], r['e4']['loss']['clim'] - rl))
                e[f'minus_{ref}'] = fac_stats(it)
            br.setdefault(g, {})[law] = e
    refl = {}
    for law in ('R', 'T', 'all'):
        cids = [cid for cid in C if cid in law_of and (law == 'all' or law_of[cid][0] == law)]
        for ref in ('D', 'D_flagged', 'always_attribute', 'climatological'):
            refl.setdefault(law, {})[ref] = fac_stats([(law_of[c][2], (C[c]['refs'][ref] if ref in C[c]['refs'] else C[c]['refs']['D'])['loss']['clim']) for c in cids])
    out['bridge_loss_vs_references'] = {'groups': br, 'references': refl}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(OUT)


if __name__ == '__main__':
    main()
