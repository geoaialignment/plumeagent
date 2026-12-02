"""Scripted (no LLM) active-face factorial v2, DESIGN_DRAFT.md v7 §4, after reviews D7 and Codex-D7. Free; run before any agent case.
v2: the noise floor uses K = 8 further prior seeds on the same truth rows (matched populations, rates per head opportunity); MCSE over
replicates; decisions by law x pi; code hashes recorded. v1 kept as af_factorial_v1_superseded.py.

Per outline facility with valid overpasses, law in (R, T, R3), pi in et_generate.PIS, replicate 0..19 (generator seeds, et_generate):
- AF truth cells (Omidi pair lf, truth level lt): priors scored on the same heads
    'outline'           ③ PDA, uniform prior on the outline (D, the S reference)
    'noise:<k>'         the same outline prior drawn with seed 20261104 + k, k = 1..8: the prior-sampling noise floor of the tool
                        (NPRIOR 2,000; C), on the same heads as every other prior of the row
    'rec:<lr>'          evidence prior from the record at level lr (lr = lt: AF-c; lr != lt: AF-m), tool share 0.5585
    'oracle'            generating prior with the truth share at lt (labelled diagnostic)
    'loo:<lt>'          evidence prior at the truth level with the share = median of the other 7 Omidi pairs (leave-own-pair-out
                        sensitivity of the in-sample tool share; v2.1 after D7R2 m4)
- U truth cells: 'outline' and 'rec:<lf>:<lr>' for every feasible (lf, lr) record (AF-u).
Per (case, prior): n heads, sum of squared errors, and per IPCC level c the attributed head ids split by truth.
Output: data/interim/etarget/af_factorial/<facility>.json (compact rows), then `summary` -> research/etarget/20261104/af_factorial.json.
Usage: envs/mapl/bin/python experiments/etarget/af_factorial.py run [workers] | summary
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import et_generate as G      # noqa: E402
import af_prior as AP        # noqa: E402
from mapl_twin.attribution import core   # noqa: E402

ROOT = G.ROOT
OUTD = os.path.join(ROOT, 'data', 'interim', 'etarget', 'af_factorial_v21')
SUMMARY = os.path.join(ROOT, 'research', 'etarget', '20261104', 'af_factorial.json')
NREP = 20
LEVELS_C = (0.66, 0.90, 0.99)
PRIOR_SEED = 20261104                # as ④ and et_score
K_NOISE = 8


def score(heads, y, sup):
    hd = [{'xy': h['xy'], 'u10': u, 'v10': v} for h, u, v in heads]
    b = core.associate(hd, 'pda', support=sup)
    att = {str(c): [int(i) for i in np.nonzero(b >= c)[0]] for c in LEVELS_C}
    return [float(((b - y) ** 2).sum()), att]


def case_heads(case):
    H = [(o['head'], o['u10'], o['v10']) for o in case['overpasses'] if o['head'] is not None]
    y = np.array([h['y_site'] for h, _, _ in H], float)
    return H, y


def run_facility(fi):
    F = G.load_facilities(); fac = F[fi]
    out = os.path.join(OUTD, f'{fac.sid}.json')
    if os.path.exists(out) or fac.support != 'outline' or not fac.ops:
        return fac.sid, 'skip'
    t0 = time.time()
    cells = G.cells(fac)
    sup_out = core.Support(fac.geom, PRIOR_SEED)
    sup_noise = [core.Support(fac.geom, PRIOR_SEED + k) for k in range(1, K_NOISE + 1)]
    recs = {}                                         # (lf, level) -> record AFSupport (tool share)
    for lf in AP.AFP.OMIDI_AF:
        p = fac.placement(lf)
        for lev in (p or {}):
            recs[(lf, lev)] = AP.AFSupport(fac.geom, AP.record_polygon(fac, lf, lev), AP.TOOL_SHARE, PRIOR_SEED)
    rows = []
    for ci, (law, pi, pos) in enumerate(cells):
        kind, lf, lt = pos
        if kind == 'AF':
            orc = AP.GeneratingSupport(fac.geom, AP.record_polygon(fac, lf, lt), AP.AFP.OMIDI_AF[lf][0], PRIOR_SEED)
            s_loo = float(np.median([v[0] for k2, v in AP.AFP.OMIDI_AF.items() if k2 != lf]))
            loo = AP.AFSupport(fac.geom, AP.record_polygon(fac, lf, lt), s_loo, PRIOR_SEED)
        for r in range(NREP):
            case = G.generate(fac, ci, (law, pi, pos), r)
            H, y = case_heads(case)
            row = {'cell': ci, 'law': law, 'pi': pi, 'pos': [kind, lf, lt], 'rep': r, 'n': len(H), 'y': y.astype(int).tolist(),
                   'af_in_patch': [h.get('in_patch') for h, _, _ in H], 'p': {}}
            if H:
                row['p']['outline'] = score(H, y, sup_out)
                for k, sn in enumerate(sup_noise, 1):
                    row['p'][f'noise:{k}'] = score(H, y, sn)
                if kind == 'AF':
                    for (l2, lr), s in recs.items():
                        if l2 == lf:
                            row['p'][f'rec:{lr}'] = score(H, y, s)
                    row['p']['oracle'] = score(H, y, orc)
                    row['p'][f'loo:{lt}'] = score(H, y, loo)
                else:
                    for (l2, lr), s in recs.items():
                        row['p'][f'rec:{l2}:{lr}'] = score(H, y, s)
            rows.append(row)
    os.makedirs(OUTD, exist_ok=True)
    tmp = out + '.tmp'
    json.dump({'facility': fac.sid, 'tool_share': AP.TOOL_SHARE, 'nrep': NREP, 'n_cells': len(cells),
               'face_area_fraction': {f'{a}:{b}': AP.record_polygon(fac, a, b).area / fac.geom.area for (a, b) in recs},
               'records': {f'{a}:{b}': AP.frac_in(s, AP.record_polygon(fac, a, b)) for (a, b), s in recs.items()},
               'seconds': round(time.time() - t0, 1), 'rows': rows}, open(tmp, 'w'), separators=(',', ':'))
    os.replace(tmp, out)
    return fac.sid, f'{len(rows)} rows {time.time() - t0:.0f} s'


def run(workers):
    from concurrent.futures import ProcessPoolExecutor
    F = G.load_facilities()
    idx = [f.idx for f in F if f.support == 'outline' and f.ops]
    with ProcessPoolExecutor(workers) as ex:
        for sid, msg in ex.map(run_facility, idx):
            print(time.strftime('%H:%M:%S'), sid, msg, flush=True)


def _state(pos, key):
    """State of a prior key in a row. Noise keys are labelled by the truth population (AF rows or U rows), so each record state has
    a noise floor on the same heads."""
    if key.startswith('noise:'):
        return 'noise|U' if pos[0] == 'U' else 'noise|AF'
    if key.startswith('loo:'):
        return 'AF-c-loo'
    if not key.startswith('rec:'):
        return 'oracle' if key == 'oracle' else None
    if pos[0] == 'U':
        return 'AF-u'
    return 'AF-c' if key == f'rec:{pos[2]}' else 'AF-m'


def _boot(v, rng):
    B = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)])
    return [float(np.quantile(B, 0.025)), float(np.quantile(B, 0.975))]


def summary():
    """Per state (and per state x law x pi): facility-primary mean per-head Brier difference (prior − outline prior; positive =
    worse) with site-cluster bootstrap CI (2,000; seed 20261111, C) and MCSE over replicates (sd of the 20 replicate-level
    facility-primary means / sqrt(20)); decision changes per level as per-head rates (facility-primary) and pooled counts, split
    toward / away from truth. Noise states pool the K seeds; their per-seed rates are kept for the band (max over seeds, C)."""
    import hashlib
    acc = {}                                         # key -> facility -> rep -> [sse diff, n]
    dec = {}                                         # key -> c -> facility -> [heads, changed, toward, away]
    seed_rate = {}                                   # noise state -> c -> k -> facility -> [heads, changed]
    res_af = {}; AF_FRAC = {}
    files = sorted(f for f in os.listdir(OUTD) if f.endswith('.json'))
    for fn in files:
        D = json.load(open(os.path.join(OUTD, fn))); sid = D['facility']
        res_af.setdefault(sid, D['records']); AF_FRAC[sid] = D.get('face_area_fraction')
        for row in D['rows']:
            if not row['n']:
                continue
            y = np.array(row['y']); base = row['p']['outline']
            for key, val in row['p'].items():
                st = _state(row['pos'], key)
                if st is None:
                    continue
                for kk in (st, f"{st}|{row['law']}|{row['pi']:.4f}"):
                    a = acc.setdefault(kk, {}).setdefault(sid, {}).setdefault(row['rep'], [0.0, 0])
                    a[0] += val[0] - base[0]; a[1] += row['n']
                for c in map(str, LEVELS_C):
                    A0, A1 = set(base[1][c]), set(val[1][c]); ch = A0 ^ A1
                    tw = sum(1 for i in ch if (i in A1) == bool(y[i]))
                    for kk in (st, f"{st}|{row['law']}|{row['pi']:.4f}"):
                        d = dec.setdefault(kk, {}).setdefault(c, {}).setdefault(sid, [0, 0, 0, 0])
                        d[0] += row['n']; d[1] += len(ch); d[2] += tw; d[3] += len(ch) - tw
                    if st.startswith('noise'):
                        e = seed_rate.setdefault(st, {}).setdefault(c, {}).setdefault(key, {}).setdefault(sid, [0, 0])
                        e[0] += row['n']; e[1] += len(ch)
    rng = np.random.default_rng(20261111)
    code = {f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in ('af_factorial.py', 'af_prior.py')}
    res = {'version': '2.1', 'code_sha256': code, 'tool_share': AP.TOOL_SHARE, 'nrep': NREP, 'k_noise': K_NOISE,
           'n_facilities': len(files), 'brier_diff': {}, 'decisions': {}, 'noise_band': {}}
    for kk in sorted(acc):
        src = acc[kk]; sids = sorted(src)
        v = np.array([sum(x[0] for x in src[s].values()) / sum(x[1] for x in src[s].values()) for s in sids])
        reps = sorted({r for s in sids for r in src[s]})
        rm = np.array([np.mean([src[s][r][0] / src[s][r][1] for s in sids if r in src[s] and src[s][r][1]]) for r in reps])
        res['brier_diff'][kk] = {'n_facilities': len(v), 'mean': float(v.mean()), 'ci95': _boot(v, rng),
                                 'mcse': float(rm.std(ddof=1) / np.sqrt(len(rm))), 'facility_min': float(v.min()),
                                 'facility_max': float(v.max())}
    for kk in sorted(dec):
        res['decisions'][kk] = {}
        for c, F in dec[kk].items():
            r = np.array([x[1] / x[0] for x in F.values()])
            res['decisions'][kk][c] = {'rate_changed': float(r.mean()),
                                       'rate_toward': float(np.mean([x[2] / x[0] for x in F.values()])),
                                       'rate_away': float(np.mean([x[3] / x[0] for x in F.values()])),
                                       'heads': int(sum(x[0] for x in F.values())), 'changed': int(sum(x[1] for x in F.values())),
                                       'toward_truth': int(sum(x[2] for x in F.values())), 'away': int(sum(x[3] for x in F.values()))}
    for st, C in seed_rate.items():
        res['noise_band'][st] = {c: {'per_seed_rate': [float(np.mean([x[1] / x[0] for x in K[k].values()])) for k in sorted(K)],
                                     'band_max_over_seeds': float(max(np.mean([x[1] / x[0] for x in K[k].values()]) for k in K))}
                                 for c, K in C.items()}
    res['record_mass_in_face'] = res_af             # per facility and record: share of tool prior points in F (= round(sN)/N)
    res['face_area_fraction'] = AF_FRAC
    json.dump(res, open(SUMMARY, 'w'), indent=1)
    for kk in ('noise|AF', 'noise|U', 'AF-c', 'AF-c-loo', 'AF-m', 'AF-u', 'oracle'):
        b = res['brier_diff'][kk]; print(kk, f"{b['mean']:+.5f}", [round(x, 5) for x in b['ci95']], f"mcse {b['mcse']:.5f}")


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif sys.argv[1] == 'one':
        print(run_facility(int(sys.argv[2])))
    else:
        summary()
