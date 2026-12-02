"""Score the tool-interface test against its fixed rules (research/etarget3/20261108_interface/PREDICTION.md). Scoring uses the registered
et_analyze.case_side / score_episode with the registered tools (no interface patch), so every configuration is scored identically. Paid
backbones are scored when their episodes exist; until then P-N1 and P-N2 are reported as not run and P-R3 covers the backbones that ran.
Margin = facility mean of (Brier with unforecast heads at 1 - pi) minus the base rate; facility-cluster bootstrap (2,000, seed 20261111).
Output: research/etarget3/20261108_interface/result.json
"""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget')); sys.path.insert(0, HERE)
import et_analyze as A, et3_score as Q   # noqa: E402

D = os.path.join(ROOT, 'research', 'etarget3', '20261108_interface'); RUN = os.path.join(D, 'run')
QWEN_CUR = os.path.join(ROOT, 'research', 'etarget3', '20261107', 'run', 'ollama', 'C')
REG = os.path.join(ROOT, 'research', 'etarget', '20261104', 'run')
SIDE = {}


def score(fn):
    rec = json.load(open(fn)); cid = rec['case_id']
    if cid not in SIDE:
        c = A.case_from_id(cid); SIDE[cid] = (c, A.case_side(c))
    case, cs = SIDE[cid]
    r = A.score_episode(case, cs, rec, 'C')
    flagged = {k for k, h in case['heads'].items() if h['flag'] == 1}
    st = rec['final'] if isinstance(rec['final'], dict) else {}
    exc = {int(h[1:]) for h in (st.get('excluded_head_ids') or []) if isinstance(h, str) and h[1:].isdigit()}
    calls = [t for t in rec['trace'] if t.get('tool') == 'associate' and not t.get('deferred')]
    tried = [str((t.get('args') or t.get('input') or {}).get('method')) for t in calls]
    return {'case_id': cid, 'facility': r['facility'], 'law': r['law'], 'status': r['status'], 'executed': r['executed'], 'method': st.get('method'),
            'margin': r['e4']['loss']['clim'] - cs['refs']['climatological']['loss']['clim'], 'brier': r['e4']['loss']['clim'],
            'has_flagged': st.get('status') == 'statement' and bool(flagged), 'excl_all_flagged': bool(flagged) and flagged <= exc,
            'associate_methods_tried': tried}


def files(config, bb, law_rows=None):
    if config == 'current' and bb == 'ollama':
        p = glob.glob(os.path.join(QWEN_CUR, '*__r0.json')) + glob.glob(os.path.join(RUN, 'current', 'ollama', '*__r0.json'))
    elif config == 'current':
        ids = {c['case_id'].replace('|', '_') for c in json.load(open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'case_manifest.json')))['cases']
               if c['situation'] == 'S'}
        p = [x for x in glob.glob(os.path.join(REG, bb, 'C', '*__r0.json')) if os.path.basename(x).rsplit('__r', 1)[0] in ids]
        p += glob.glob(os.path.join(RUN, 'current', bb, '*__r0.json'))
    else:
        p = glob.glob(os.path.join(RUN, config, bb, '*__r0.json'))
    return sorted(p)


def summ(rows):
    out = {'n': len(rows), 'status': dict(collections.Counter(r['status'] for r in rows)), 'executed': sum(r['executed'] for r in rows),
           'methods_in_statements': dict(collections.Counter(str(r['method']) for r in rows if r['status'] == 'statement'))}
    out['margin'] = Q.fac_boot([(r['facility'], r['margin']) for r in rows]) if rows else None
    fl = [r for r in rows if r['has_flagged']]
    out['excl_all_flagged'] = [sum(r['excl_all_flagged'] for r in fl), len(fl)]
    return out


def paired(a, b):
    ib = {r['case_id']: r for r in b}
    pr = [(r['facility'], r['brier'] - ib[r['case_id']]['brier']) for r in a if r['case_id'] in ib]
    return Q.fac_boot(pr) if pr else None


def main():
    rows = {}
    for cfg, bb in (('current', 'ollama'), ('closed', 'ollama'), ('current', 'haiku'), ('current', 'luna'), ('neutral', 'haiku'), ('neutral', 'luna')):
        rows[cfg, bb] = [score(f) for f in files(cfg, bb)]
    res = {'groups': {}, 'paired': {}, 'verdicts': {}}
    for (cfg, bb), rr in rows.items():
        res['groups'][f'{cfg}/{bb}'] = {law: summ([r for r in rr if r['law'] == law]) for law in ('R', 'R3', 'T')}
    G = res['groups']
    for law in ('R', 'R3', 'T'):
        res['paired'][f'closed-current/ollama/{law}'] = paired([r for r in rows['closed', 'ollama'] if r['law'] == law],
                                                               [r for r in rows['current', 'ollama'] if r['law'] == law])
    cl = rows['closed', 'ollama']
    res['closed_ollama_refused_distance_calls'] = sum(any(m != 'pda' for m in r['associate_methods_tried']) for r in cl)
    res['verdicts']['P-R3'] = {}
    for bb in ('ollama', 'haiku', 'luna'):
        m = G[f'current/{bb}']['R3']['margin']
        res['verdicts']['P-R3'][bb] = 'NOT RUN' if m is None or G[f'current/{bb}']['R3']['n'] < 38 else ('SUPPORTED' if m['ci'][1] < 0 else 'NOT SUPPORTED')
    no_dist = all(r['method'] == 'pda' for r in cl if r['status'] == 'statement')
    res['verdicts']['P-C'] = {'no_statement_uses_distance_rule': no_dist, 'margin_R_interval_below_0': G['closed/ollama']['R']['margin']['ci'][1] < 0,
                              'result': 'SUPPORTED' if no_dist and G['closed/ollama']['R']['margin']['ci'][1] < 0 else 'NOT SUPPORTED'}
    for p in ('P-N1', 'P-N2'):
        res['verdicts'][p] = {}
    for bb in ('haiku', 'luna'):
        if len(rows['neutral', bb]) < 114:
            res['verdicts']['P-N1'][bb] = res['verdicts']['P-N2'][bb] = 'NOT RUN (paid part awaits PI approval)'
            continue
        cur = [r for r in rows['current', bb] if r['has_flagged']]; neu = [r for r in rows['neutral', bb] if r['has_flagged']]
        sc, sn = sum(r['excl_all_flagged'] for r in cur) / len(cur), sum(r['excl_all_flagged'] for r in neu) / len(neu)
        res['verdicts']['P-N1'][bb] = {'current': sc, 'neutral': sn, 'result': 'SUPPORTED' if sc - sn >= 0.20 else 'NOT SUPPORTED'}
        d = {law: paired([r for r in rows['neutral', bb] if r['law'] == law], [r for r in rows['current', bb] if r['law'] == law]) for law in ('R', 'T')}
        res['verdicts']['P-N2'][bb] = {'diff': d, 'result': 'SUPPORTED' if d['R']['ci'][1] < 0 and d['T']['ci'][0] > 0 else 'NOT SUPPORTED'}
    json.dump(res, open(os.path.join(D, 'result.json'), 'w'), indent=1)
    print(json.dumps(res['verdicts'], indent=1)); print(json.dumps({k: v for k, v in res['groups'].items() if 'ollama' in k}, indent=1))
    print(json.dumps(res['paired'], indent=1)); print('refused-distance episodes', res['closed_ollama_refused_distance_calls'])


if __name__ == '__main__':
    main()
