"""Post hoc split (not a decision rule of PREDICTION.md): qwen3.5:9b margin against the base rate restricted to statements that used the
probabilistic association, per error law, and without the single statement with the largest loss, with the same facility-cluster
bootstrap as et3_score.py.
Output: research/etarget3/20261107/posthoc_method_split.json
"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget')); sys.path.insert(0, HERE)
import et_analyze as A, et3_score as Q   # noqa: E402

D3 = os.path.join(ROOT, 'research', 'etarget3', '20261107')


def main():
    cases = json.load(open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'run', 'analysis_cases.json')))
    out = {}
    for law in 'RT':
        allp, pda = [], []
        for fn in sorted(glob.glob(os.path.join(D3, 'run', 'ollama', 'C', '*__r0.json'))):
            rec = json.load(open(fn)); case = A.case_from_id(rec['case_id'])
            if case['private']['law'] != law:
                continue
            r = A.score_episode(case, A.case_side(case), rec, 'C')
            m = r['e4']['loss']['clim'] - cases[r['case_id']]['refs']['climatological']['loss']['clim']
            allp.append((r['facility'], m))
            if (rec['final'] or {}).get('method') == 'pda':
                pda.append((r['facility'], m))
        worst = max(range(len(allp)), key=lambda i: allp[i][1])      # the single statement with the largest loss against the base rate
        out[law] = {'all': Q.fac_boot(allp), 'pda_only': Q.fac_boot(pda), 'n_pda': len(pda),
                    'without_largest_loss_case': Q.fac_boot([x for i, x in enumerate(allp) if i != worst]), 'largest_loss': allp[worst][1]}
    json.dump(out, open(os.path.join(D3, 'posthoc_method_split.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
