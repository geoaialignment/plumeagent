"""Post hoc classification of the first malformed-statement departures of the agent with domain tools (frozen run).

For every episode whose first departure under the frozen comparator is ('statement', 'malformed'), the final submitted statement is
read and put in the first matching category (mutually exclusive, in this order):
  no_head      a probability or likelihood term in a statement without a forecast head
  range_ok     the site probability equals 1 - prod(1 - p) within 5e-5 and the term field starts with an IPCC term whose range
               contains it, followed by appended text (a numeric range, a note or both)
  range_round  as range_ok, but the site probability differs from the product by more than 5e-5
  inconsistent the leading IPCC term of the field does not contain the probability, or the field starts with no IPCC term
  other        anything else
Inputs: run/<backbone>/C/*.json and run/analysis_rows.json. Output: research/etarget2/20261106/term_form.json
"""
import glob, json, os, re, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_score as S  # noqa: E402

RUN = os.path.join(ROOT, 'research', 'etarget', '20261104', 'run')
OUT = os.path.join(ROOT, 'research', 'etarget2', '20261106', 'term_form.json')


def lead(term):
    t = re.sub(r'\s+', ' ', str(term or '').strip().lower())
    hits = [k for k in S.IPCC_TERMS if t.startswith(k)]
    return max(hits, key=len) if hits else None


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def classify(st):
    hp = st.get('head_probabilities') or {}
    p = num(st.get('site_probability'))
    term = st.get('likelihood_term')
    if not hp:
        return 'no_head' if (p is not None or (term and str(term).strip())) else 'other'
    vals = [num(v) for v in hp.values()]
    if any(v is None for v in vals) or p is None:
        return 'other'
    prod = 1.0
    for v in vals:
        prod *= (1 - v)
    t = lead(term)
    if t is not None and S.term_consistent(t, p):
        return 'range_ok' if abs(p - (1 - prod)) <= 5e-5 else 'range_round'
    return 'inconsistent'


def main():
    rows = json.load(open(os.path.join(RUN, 'analysis_rows.json')))
    first = {(r['backbone'], r['arm'], r.get('rep', 0), r['case_id']): r['first_departure'] for r in rows}
    out = {}
    for fn in sorted(glob.glob(os.path.join(RUN, '*', 'C', '*__r[0-9].json'))):
        rec = json.load(open(fn))
        bb = os.path.basename(os.path.dirname(os.path.dirname(fn)))
        key = (bb, 'C', rec.get('rep', 0), rec['case_id'])
        if first.get(key) != ['statement', 'malformed']:
            continue
        st = rec['final'] if isinstance(rec.get('final'), dict) else {}
        g = f"{bb} C r{rec.get('rep', 0)}"
        out.setdefault(g, Counter())[classify(st)] += 1
    res = {g: dict(c, total=sum(c.values())) for g, c in sorted(out.items())}
    json.dump(res, open(OUT, 'w'), indent=1)
    for g, c in res.items():
        print(g, c)


if __name__ == '__main__':
    main()
