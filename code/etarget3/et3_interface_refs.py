"""Descriptive companion to et3_interface_score.py: the procedure's own margins against the base rate on the same 114 cases (no exclusion,
D; flagged heads excluded, D_flagged), and the reasons for episodes not counted as executed. Output: research/etarget3/20261108_interface/refs.json
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import et3_interface_score as S, et3_score as Q, et_analyze as A   # noqa: E402


def main():
    out = {'procedure': {}, 'not_executed': []}
    ids = {json.load(open(f))['case_id'] for f in S.files('closed', 'ollama')}
    for law in ('R', 'R3', 'T'):
        for ref in ('D', 'D_flagged'):
            pr = []
            for cid in sorted(ids):
                c = A.case_from_id(cid)
                if c['private']['law'] != law:
                    continue
                cs = A.case_side(c); rf = cs['refs'].get(ref, cs['refs']['D'])
                pr.append((c['fac'].sid, rf['loss']['clim'] - cs['refs']['climatological']['loss']['clim']))
            out['procedure'][f'{ref}/{law}'] = Q.fac_boot(pr)
    for cfg, bb in (('neutral', 'haiku'), ('neutral', 'luna'), ('closed', 'ollama'), ('current', 'haiku'), ('current', 'luna')):
        for f in S.files(cfg, bb):
            rec = json.load(open(f)); c = A.case_from_id(rec['case_id']); r = A.score_episode(c, A.case_side(c), rec, 'C')
            if not r['executed']:
                out['not_executed'].append({'config': cfg, 'backbone': bb, 'case_id': rec['case_id'], 'status': r['status'],
                                            'schema_issues': r['schema_issues'], 'malformed': r['malformed'],
                                            'unrecovered_tool_errors': r['unrecovered_tool_errors']})
    json.dump(out, open(os.path.join(S.D, 'refs.json'), 'w'), indent=1)
    for k, v in out['procedure'].items():
        print(k, f"{v['point']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    for x in out['not_executed']:
        print(json.dumps(x)[:300])


if __name__ == '__main__':
    main()
