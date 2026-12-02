"""E-target 2 Part 1 (DESIGN_DRAFT.md v2 §1): misspecification costs of the physical procedure against the base rate, and their
mechanism. No LLM; free; post hoc analysis of the registered factorial draws (no new truth draws).

Rows: every facility with valid overpasses x every et_generate cell (law R, T, R3 x pi in et_generate.PIS x position U or AF pair x
level) x replicates 0..19, regenerated deterministically by et_generate.generate (seeds numpy Generator([20261105, facility, cell,
replicate])), i.e. the draws of the registered AF factorial v2.1 for outline facilities (reproduction checked against its stored
outline-prior squared errors) and the same generator for the 9 disc facilities.
Per head of a row: y (site head), flag, coverage, and the forecasts
  D      ③ PDA, outline prior (500 m disc where no outline), prior seed 20261104, no exclusion (et_score.script)
  Df     D with the ④ flagged-head exclusion (flag == 1 heads unforecast)
  Drec   AF cells only: ③ PDA with the evidence prior from the record at the truth level (af_prior.AFSupport, tool share 0.5585)
  A      fixed 500 m rule at the Table S3 point on overpasses valid at the point (et_analyze.arm_a_beta); others unforecast
Per head also: U10, the truth error along and across the wind (site heads: (z - x*) . d and . n; et_generate), the T out-of-wind-range
flag. Unforecast heads are imputed at 1 - pi-hat in the summary (the forecaster's share). Constants are formed in the summary.
Usage: envs/mapl/bin/python experiments/etarget2/et2_factorial.py run [workers] | summary
"""
import hashlib, json, os, sys, time
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
import et_generate as G                 # noqa: E402
import et_score as S                    # noqa: E402
import af_prior as AP                   # noqa: E402

OUTD = os.path.join(ROOT, 'data', 'interim', 'etarget2', 'factorial_r0_19')
SUMMARY = os.path.join(ROOT, 'research', 'etarget2', '20261106', 'part1_factorial.json')
REPS = tuple(range(0, 20))
CODE = ['et2_factorial.py']
DEP = ['et_generate.py', 'et_score.py', 'et_analyze.py']


def facility_rows(fac, reps):
    import et_analyze as AN
    rows = []
    for ci, cell in enumerate(G.cells(fac)):
        law, pi, pos = cell
        rec = AP.AFSupport(fac.geom, AP.record_polygon(fac, pos[1], pos[2]), AP.TOOL_SHARE, S.PRIOR_SEED) if pos[0] == 'AF' else None
        for rep in reps:
            g = G.generate(fac, ci, cell, rep)
            case = {'overpasses': [o for o in g['overpasses']]}
            H = S.heads_of(case)
            if not H:
                rows.append({'ci': ci, 'rep': rep, 'h': []}); continue
            key = ('ref', fac.sid)
            d = S.script(case, fac.geom, key)
            fl = [k for k, h in H if h.get('flag') == 1]
            df = S.script(case, fac.geom, key, exclude_k=fl) if fl else d
            a = AN.arm_a_beta({'fac': fac, 'heads': {k: h for k, h in H}})
            U = {o['k']: o for o in case['overpasses']}
            if rec is not None:
                hd = [{'xy': h['xy'], 'u10': U[k]['u10'], 'v10': U[k]['v10']} for k, h in H]
                dr = {k: float(v) for (k, _), v in zip(H, AP.associate_with(hd, rec))}
            else:
                dr = {}
            out = []
            for k, h in H:
                u, v = U[k]['u10'], U[k]['v10']; sp = float(np.hypot(u, v))
                ea = ec = None
                if h['y_site']:
                    e = np.asarray(h['xy']) - np.asarray(h['x_src']); dd = np.array([u, v]) / sp; nn = np.array([dd[1], -dd[0]])
                    ea, ec = float(e @ dd), float(e @ nn)
                out.append([k, h['y_site'], h.get('flag'), h['coverage'], d[k], df.get(k), a.get(k), dr.get(k), sp, ea, ec,
                            bool(h.get('t_out_of_wind_range', False))])
            rows.append({'ci': ci, 'rep': rep, 'h': out})
    return rows


def run_facility(fi):
    F = G.load_facilities(); fac = F[fi]
    t0 = time.time()
    rows = facility_rows(fac, REPS)
    cells = [[law, pi, list(pos)] for law, pi, pos in G.cells(fac)]
    json.dump({'facility': fac.sid, 'support': fac.support, 'cells': cells, 'reps': list(REPS), 'rows': rows},
              open(os.path.join(OUTD, f'{fac.sid}.json'), 'w'))
    return f'{time.strftime("%H:%M:%S")} {fac.sid} {len(rows)} rows {time.time() - t0:.0f} s'


def run(workers):
    os.makedirs(OUTD, exist_ok=True)
    n = len(G.load_facilities())
    with Pool(workers) as p:
        for msg in p.imap_unordered(run_facility, range(n)):
            print(msg, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == 'summary':
        import et2_part1_summary as P
        P.main(OUTD, SUMMARY)
