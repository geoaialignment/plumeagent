"""Tests for E-target 2 Part 1 code."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
from pb_extra import brier_exact
import et2_part1_summary as P

fails = 0
def check(name, cond):
    global fails
    print(('ok  ' if cond else 'FAIL') + ' ' + name)
    fails += 0 if cond else 1

rng = np.random.default_rng(1)
for trial in range(5):
    f = rng.random(500) ** (trial + 1); o = (rng.random(500) < f * 0.9).astype(float)
    st = np.zeros((P.NBIN, 5)); P.add_stats(st, f, o)
    t = P.terms(st); e = brier_exact(f, o)
    check(f'terms = brier_exact (trial {trial})', all(abs(float(t[a]) - e[b]) < 1e-12 for a, b in
          (('brier', 'brier'), ('reliability', 'reliability'), ('resolution', 'resolution'), ('uncertainty', 'uncertainty'),
           ('wbv', 'within_bin_variance'), ('wbc', 'within_bin_covariance'))))
    check(f'identity BS = REL - RES + UNC + WBV - 2 WBC (trial {trial})',
          abs(float(t['brier'] - (t['reliability'] - t['resolution'] + t['uncertainty'] + t['wbv'] - 2 * t['wbc']))) < 1e-12)
st = np.zeros((P.NBIN, 5)); P.add_stats(st, np.full(200, 0.95), (rng.random(200) < 0.9).astype(float))
check('constant forecast has GRES 0', abs(float(P.terms(st)['gres'])) < 1e-12)
# split additivity: stats of two halves sum to the whole
f = rng.random(300); o = (rng.random(300) < f).astype(float)
a = np.zeros((P.NBIN, 5)); b = np.zeros((P.NBIN, 5)); w = np.zeros((P.NBIN, 5))
P.add_stats(a, f[:100], o[:100]); P.add_stats(b, f[100:], o[100:]); P.add_stats(w, f, o)
check('sufficient statistics add', np.allclose(a + b, w))
# facility rows on replicate 99: D equals et_score.script; Df drops exactly the flagged heads
import et_generate as G, et_score as S
import et2_factorial as X
import json, glob
fac = G.load_facilities()[0]
rows = X.facility_rows(fac, (0, 1))
nh = sum(len(r['h']) for r in rows)
check(f'rows built for {fac.sid}: {len(rows)} rows, {nh} heads', len(rows) == 2 * len(G.cells(fac)) and nh > 0)
ok_df = all((h[5] is None) == (h[2] == 1) for r in rows for h in r['h'])
check('Df unforecast exactly on flag == 1 heads', ok_df)
ok_df2 = all(h[5] is None or abs(h[5] - h[4]) < 1e-12 for r in rows for h in r['h'])
check('Df equals D on kept heads (single-measurement PDA per head)', ok_df2)
# reproduction of the registered AF factorial v2.1 outline-prior squared errors (same draws, same prior seed)
ref = json.load(open(os.path.join(ROOT, 'data', 'interim', 'etarget', 'af_factorial_v21', f'{fac.sid}.json')))
R = {(r['cell'], r['rep']): r for r in ref['rows']}
mx, nrow = 0.0, 0
for r in rows:
    q = R[(r['ci'], r['rep'])]
    if q['n']:
        sse = sum((h[4] - h[1]) ** 2 for h in r['h']); mx = max(mx, abs(sse - q['p']['outline'][0])); nrow += 1
        assert [h[1] for h in r['h']] == q['y']
check(f'D reproduces the frozen factorial outline SSE on {nrow} rows (max diff {mx:.2e})', mx < 1e-9)
mx2 = 0.0
for r in rows:
    q = R[(r['ci'], r['rep'])]
    if q['n'] and q['pos'][0] == 'AF':
        sse = sum((h[7] - h[1]) ** 2 for h in r['h']); mx2 = max(mx2, abs(sse - q['p'][f"rec:{q['pos'][2]}"][0]))
check(f'Drec reproduces the frozen factorial rec:<truth level> SSE (max diff {mx2:.2e})', mx2 < 1e-9)
ok_err = all((h[9] is None) == (h[1] == 0) for r in rows for h in r['h'])
check('along-wind error present exactly for site heads', ok_err)
print('failures:', fails)
sys.exit(1 if fails else 0)
