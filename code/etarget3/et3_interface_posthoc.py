"""Post hoc, descriptive (not a decision rule of PREDICTION.md): paired closed - current Brier difference for qwen3.5:9b, split by whether the
current-configuration statement used a distance rule; and the closed-configuration episode that did not count as executed.
Output: research/etarget3/20261108_interface/posthoc_closed_split.json
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import et3_interface_score as S, et3_score as Q   # noqa: E402


def main():
    cur = {r['case_id']: r for r in map(S.score, S.files('current', 'ollama'))}
    cl = [S.score(f) for f in S.files('closed', 'ollama')]
    out = {'not_executed_closed': [r['case_id'] for r in cl if not r['executed']]}
    for law in ('R', 'R3', 'T'):
        g = [r for r in cl if r['law'] == law and r['case_id'] in cur]
        out[law] = {}
        for name, keep in (('current_used_pda', lambda m: m == 'pda'), ('current_used_distance_rule', lambda m: m != 'pda')):
            pr = [(r['facility'], r['brier'] - cur[r['case_id']]['brier']) for r in g if keep(cur[r['case_id']]['method'])]
            out[law][name] = {'n': len(pr), 'sum_over_38_facilities': sum(v for _, v in pr) / 38, 'diff': Q.fac_boot(pr) if pr else None}
    json.dump(out, open(os.path.join(S.D, 'posthoc_closed_split.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
