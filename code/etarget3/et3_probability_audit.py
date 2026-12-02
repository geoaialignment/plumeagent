"""Probability audit of the registered evaluation (manuscript Sect. 4.3): for every executed arm-C statement of Claude Haiku 5.5 and
gpt-6-luna, compare each reported head probability with the probability the association tool returns on the statement's own choices
(et_analyze.d_on_choices), and list heads that the tool computed but the statement left out.
Output: research/etarget3/20261107/probability_audit.json
"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_analyze as A, et_tools as T   # noqa: E402

RUN = os.path.join(ROOT, 'research', 'etarget', '20261104', 'run')
TOL = 5e-5


def main():
    n, beyond, omitted = 0, [], []
    for bb in ('haiku', 'luna'):
        for fn in sorted(glob.glob(os.path.join(RUN, bb, 'C', '*__r[0-9].json'))):
            rec = json.load(open(fn)); st = rec.get('final')
            if not isinstance(st, dict) or st.get('status') != 'statement':
                continue
            case = A.case_from_id(rec['case_id'])
            try:
                resp = T.structured(case, st, revision=2 if case['withheld'] is not None else 1, arm='C')
            except Exception:
                continue
            if resp['status'] != 'statement':
                continue
            n += 1
            cf = A.d_on_choices(case, st, resp); hp = st.get('head_probabilities') or {}
            rep = {}
            for h, v in hp.items():
                try:
                    rep[int(h[1:])] = float(v)
                except (TypeError, ValueError):
                    pass
            d = max((abs(v - cf[k]) for k, v in rep.items() if k in cf), default=0.0)
            if d > TOL:
                beyond.append({'backbone': bb, 'rep': rec.get('rep'), 'case': rec['case_id'], 'max_abs_diff': round(d, 6)})
            miss = sorted(k for k in cf if k not in rep)
            if miss:
                omitted.append({'backbone': bb, 'rep': rec.get('rep'), 'case': rec['case_id'], 'heads': miss})
    out = {'statements': n, 'tolerance': TOL, 'beyond_tolerance': beyond, 'heads_left_out': omitted}
    json.dump(out, open(os.path.join(ROOT, 'research', 'etarget3', '20261107', 'probability_audit.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
