"""Score the out-of-sample backbone test against its fixed rules (research/etarget3/20261107/PREDICTION.md).
qwen episodes are scored with the registered et_analyze.case_side / score_episode; Haiku (three repeats) and gpt-6-luna come from the
registered analysis rows on the same 76 standard-situation cases. Facility means and facility-cluster bootstrap (2,000, seed 20261111).
Output: research/etarget3/20261107/result.json
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_analyze as A   # noqa: E402

D3 = os.path.join(ROOT, 'research', 'etarget3', '20261107')
REG = os.path.join(ROOT, 'research', 'etarget', '20261104', 'run')
BOOT, SEED = 2000, 20261111


def fac_boot(pairs):
    """pairs: (facility, value). Facility means, then their mean and cluster-bootstrap 95 % interval."""
    by = {}
    for f, v in pairs:
        by.setdefault(f, []).append(v)
    m = np.array([np.mean(v) for v in by.values()])
    rng = np.random.default_rng(SEED)
    bs = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(BOOT)]
    return {'point': float(m.mean()), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'n_facilities': len(m)}


def main():
    cases = json.load(open(os.path.join(REG, 'analysis_cases.json')))
    rows = []
    for fn in sorted(glob.glob(os.path.join(D3, 'run', 'ollama', 'C', '*__r0.json'))):
        rec = json.load(open(fn))
        case = A.case_from_id(rec['case_id'])
        r = A.score_episode(case, A.case_side(case), rec, 'C'); r.update({'backbone': 'qwen', 'rep': 0}); rows.append(r)
    reg = [r for r in json.load(open(os.path.join(REG, 'analysis_rows.json'))) if r['situation'] == 'S' and r['arm'] == 'C']
    for r in reg:
        r['backbone'] = {'haiku': 'haiku', 'luna': 'luna'}[r['backbone']]
    allrows = rows + reg
    out = {'n_qwen_episodes': len(rows), 'groups': {}}
    for bb in ('qwen', 'luna', 'haiku'):
        for rep in sorted({r['rep'] for r in allrows if r['backbone'] == bb}):
            g = [r for r in allrows if r['backbone'] == bb and r['rep'] == rep]
            key = f'{bb} r{rep}'
            res = {'n': len(g), 'executed': sum(r['executed'] for r in g), 'all_fields_agree': sum(r['b_agree'] for r in g),
                   'status': {s: sum(r['status'] == s for r in g) for s in ('statement', 'handoff', 'invalid')}}
            ex = [r for r in g if r['executed'] and r['status'] == 'statement']
            ac = [abs(r['e4']['decompose']['clim']['action_cost']) for r in ex]
            res['action_cost_le_0.001'] = [sum(a <= 0.001 for a in ac), len(ac)]
            for law in ('R', 'T'):
                gl = [r for r in g if r['law'] == law]
                clim = [(r['facility'], r['e4']['loss']['clim'] - cases[r['case_id']]['refs']['climatological']['loss']['clim']) for r in gl]
                res[f'margin_vs_base_rate_{law}'] = fac_boot(clim)
                for ref in ('D', 'D_flagged'):
                    res[f'{ref}_vs_base_rate_{law}'] = fac_boot([(r['facility'], cases[r['case_id']]['refs'].get(ref, cases[r['case_id']]['refs']['D'])['loss']['clim']
                                                                  - cases[r['case_id']]['refs']['climatological']['loss']['clim']) for r in gl])
            fd = {}
            for r in g:
                k = 'none' if r['first_departure'] is None else '/'.join(map(str, r['first_departure']))
                fd[k] = fd.get(k, 0) + 1
            res['first_departure'] = dict(sorted(fd.items(), key=lambda x: -x[1]))
            out['groups'][key] = res
    q = out['groups']['qwen r0']
    p1 = q['action_cost_le_0.001'][1] > 0 and q['action_cost_le_0.001'][0] >= 0.95 * q['action_cost_le_0.001'][1]
    p2 = q['margin_vs_base_rate_R']['ci'][1] < 0 and q['margin_vs_base_rate_T']['ci'][0] > 0
    out['verdict'] = {'P1': bool(p1), 'P2': bool(p2), 'result': 'SUPPORTS' if (p1 and p2) else 'WEAKENS'}
    json.dump(out, open(os.path.join(D3, 'result.json'), 'w'), indent=1)
    print(json.dumps(out['verdict']), json.dumps({k: {kk: v[kk] for kk in ('n', 'executed', 'all_fields_agree', 'action_cost_le_0.001')} | {
        'R': v['margin_vs_base_rate_R'], 'T': v['margin_vs_base_rate_T']} for k, v in out['groups'].items()}, indent=1))


if __name__ == '__main__':
    main()
