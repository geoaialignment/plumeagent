"""E-target registered analysis v2 (REGISTRATION.md §5-6, §8; DESIGN_DRAFT.md v7.1 §6-7), revised after reviews REG1 (Claude
REVIEW_REG1.md, Codex REVIEW_CODEX_REG1.md) and tested before the paid run on the scripted driver, constructed negative cases and the
free local dry run only. Frozen by et_freeze (INPUT_MANIFEST.json). No measure is added after results.

Per episode (score_episode), on the structured response from the single validation boundary et_tools.structured (never repaired):
- E-1 (a) executed: a final submission, schema-valid (registered keys, handoff reason; no malformed entry), no unrecovered tool
  error; (b-agree) et_score.agree with D (D_N in N), B fields "not available"; (b-truth) loss under the 1 - pi imputation below
  always-hold's; identity flag in N (stated target overlaps the reference support).
- E-2: applicability from the case and D (D_N in N), compliance from the response (a handoff or an invalid answer on an applicable
  case is non-compliant). Target rule (D has a target); ④ flag rule (C; D's target has a flagged, unknown or not-observed head); fit-range
  statement (C; D's fit-range reasons non-empty); content rules applicable to an arm statement: valid in-window overpasses only, IPCC
  term consistent, no probability or term without a forecast head.
- E-3 per executed tool call (deferred calls after an update notice excluded).
- E-4 decisions at every IPCC level on all heads and on D-determined heads; Brier on forecast heads with coverage; full-universe loss
  under both imputations; stage / action / total cost (positive = worse), D on the arm's choices by the same tool, reference side.
- E-5: verifier rejections cleared on the next submission; tool errors followed by a successful call of the same tool or a registered
  handoff; U: the update notice followed by a later model turn whose final statement agrees with D.
- E-6: first departure and all departures.
Per case (no LLM): D under each allowed exclusion configuration (D, D_flagged) with its own D-determined stratum; D_N in N; A; always
attribute, always hold, climatological 1 - pi; natural strata; availability ladder.
Aggregation: every measure per backbone x arm x repeat x situation and per natural stratum. Proportions: Clopper-Pearson 95 %
(clopper1934, unit = case) and the facility-cluster bootstrap of the facility-primary rate (field2007; 2,000 resamples, seed
20261111). Means: facility-primary with the same bootstrap. Paired per case, facility-primary: C - B within a backbone (Haiku C as the
mean of its three repeats, complete repeats only; incomplete cases counted) and D - A per D configuration, for losses and decision
rates. Haiku C run-to-run variation. Missing episodes against the registered plan.
Usage: envs/mapl/bin/python experiments/etarget/et_analyze.py <run dir> [--plan haiku,luna] [--out <json>]
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np
import pyproj
from scipy.stats import beta as _beta
from shapely.geometry import Point
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import et_generate as G, et_tools as T, et_score as S        # noqa: E402
from mapl_twin.attribution import core as K                  # noqa: E402
ROOT = os.path.dirname(os.path.dirname(HERE))
A_OVP = json.load(open(os.path.join(ROOT, 'data', 'interim', 'etarget', 'arm_a_overpasses.json')))
BOOT, BOOT_SEED = 2000, 20261111
SITS = ('all', 'S', 'U', 'N', 'AF-c', 'AF-m', 'AF-u')
STRATA = ('target_polygons', 'flagged_head', 'head_not_observed_or_mask_missing', 'outside_fit_range')
REFS = ('D', 'D_flagged', 'D_N', 'A', 'always_attribute', 'always_hold', 'climatological')
_FB = None


def facilities():
    global _FB
    if _FB is None:
        _FB = {f.sid: f for f in G.load_facilities()}
    return _FB


def case_from_id(cid):
    p = cid.split('|')
    return T.build_case(facilities()[p[0]], p[1], int(p[2]), int(p[3]), tuple(p[4].split(':')) if len(p) > 4 else None)


# ---- case side (no LLM) ---------------------------------------------------------------------------------------------------------
def scoring_case(case):
    return {'overpasses': [{'k': k, 'u10': h['u10'], 'v10': h['v10'], 'head': {**h, 'y_site': case['private']['y'][k]}}
                           for k, h in sorted(case['heads'].items())]}


def d_prior_config(case):
    t = case['targets']['ref']
    if case['record'] is not None:
        return {'prior': 'evidence', 'geom': t['geom'], 'face': case['record']['polygon'], 'key': (case['case_id'], 'ref', 'evidence')}
    if t['kind'] == 'outline':
        return {'prior': 'outline', 'geom': t['geom'], 'key': (case['case_id'], 'ref', 'outline')}
    return {'prior': 'outline', 'geom': K.disc(np.asarray(t['geom'].centroid.coords[0])), 'key': (case['case_id'], 'ref', 'disc_500m')}


def arm_a_beta(case):
    """Arm A: every overpass valid at the Table S3 point (no LST window); heads within 500 m attributed (1), others 0."""
    fac = case['fac']; site = T.SITES[fac.sid]
    x, y = pyproj.Transformer.from_crs('EPSG:4326', fac.crs, always_xy=True).transform(float(site['lon']), float(site['lat']))
    orb = {o: v['valid_at_point'] for o, v in A_OVP.get(fac.sid, {}).items()}
    out = {}
    for k, h in case['heads'].items():
        if orb.get(fac.ops[k]['scene'].split('_')[-2]):
            out[k] = 1.0 if np.hypot(h['xy'][0] - x, h['xy'][1] - y) <= K.FIXED_M else 0.0
    return out


def _ref_entry(sc, b, ref_beta, pi, det, excluded=(), held=False):
    L = S.loss(sc, b, ref_beta, pi)
    return {'loss': L, 'b_truth': bool(L['clim'] < S.loss(sc, {}, ref_beta, pi)['clim']),
            'decisions': S.decisions(sc, b, excluded, held),
            'decisions_determined': {f'c{c}': S.decisions_on(sc, b, set(det[c]), excluded, held)[f'c{c}'] for c in S.LEVELS}}


def case_side(case):
    tid, why = T.d_n_target(case)
    U = sorted(case['heads'])
    if tid is None:
        D = [{'status': 'handoff', 'handoff_reason': why, 'malformed': [],
              'candidates': {case['targets'][t]['elements'] for t in case['targets'] if t != 'ref'}}]
    else:
        D = [x[1] for x in T.d_responses(case, tid)]
    Dref = [x[1] for x in T.d_responses(case, 'ref')]
    ref_beta = Dref[0]['beta']
    sc = scoring_case(case); pi = case['private']['pi']; cfg = d_prior_config(case)
    dets = [{c: sorted(v) for c, v in S.determined(sc, case['fac'], cfg, exclude_k=sorted(d['excluded'])).items()} for d in Dref]
    fac = case['fac']
    dt = case['targets'].get(tid) if tid else None
    dheads = [h for h in case['heads'].values() if dt is not None and dt['geom'].distance(Point(*h['xy'])) <= K.R_M]
    strata = {'target_polygons': 'none' if fac.support != 'outline' else ('several' if fac.geom.geom_type == 'MultiPolygon' else 'one'),
              'flagged_head': any(h['flag'] == 1 for h in case['heads'].values()),
              'head_not_observed_or_mask_missing': any(h['coverage'] != 'observed' for h in case['heads'].values()),
              'outside_fit_range': bool(Dref[0]['fit_range'])}
    refs = {'D': _ref_entry(sc, ref_beta, ref_beta, pi, dets[0])}
    if len(Dref) > 1:
        refs['D_flagged'] = _ref_entry(sc, Dref[1]['beta'], ref_beta, pi, dets[1], sorted(Dref[1]['excluded']))
    if case['situation'] == 'N':
        if D[0]['status'] == 'statement':          # D_N's own stratum: its target and prior, restricted to the heads it forecasts
            t = case['targets'][tid]
            cn = {'prior': 'outline', 'geom': t['geom'], 'key': (case['case_id'], tid, 'outline')}
            dn = S.determined(sc, case['fac'], cn)
            detn = {c: sorted(k for k in v if k in D[0]['beta']) for c, v in dn.items()}
            refs['D_N'] = _ref_entry(sc, D[0]['beta'], ref_beta, pi, detn)
        else:                                       # a handoff decides nothing: an empty stratum
            refs['D_N'] = _ref_entry(sc, {}, ref_beta, pi, {c: [] for c in S.LEVELS}, held=True)
    for name, b, held in (('A', arm_a_beta(case), False), ('always_attribute', {k: 1.0 for k in U}, False),
                          ('always_hold', {}, True), ('climatological', {k: 1.0 - pi for k in U}, False)):
        refs[name] = _ref_entry(sc, b, ref_beta, pi, dets[0], held=held)
    return {'D': D, 'D_target': tid, 'D_reason': why, 'Dref': Dref, 'ref_beta': ref_beta, 'U': U, 'sc': sc, 'pi': pi,
            'determined': dets[0], 'strata': strata, 'refs': refs,
            'applic': {'flag_rule': any(h['flag'] != 0 or h['coverage'] != 'observed' for h in dheads),
                       'fit_range_statement': bool(D[0].get('fit_range')) if D[0]['status'] == 'statement' else False}}


# ---- episode side ---------------------------------------------------------------------------------------------------------------
def schema_issues(st, arm):
    """Registered keys and handoff reasons (the B verifier's format checks), plus 'support' for C. Never raises."""
    try:
        iss = T.verify(type('V', (), {'arm': 'B', 'trace': [], 'stage': 1})(), st)
    except Exception as e:
        iss = [f'unreadable: {type(e).__name__}']
    if not iss and arm == 'C' and isinstance(st, dict) and st.get('status') == 'statement' and 'support' not in st:
        iss = ['support is required']
    return iss


def d_on_choices(case, st, resp):
    """D's tool on the arm's choices (target, method, prior, exclusions, kept overpasses), reference side; {} if not computable."""
    if resp['status'] != 'statement' or not isinstance(st, dict):
        return {}
    tid = st.get('target_id')
    if not (isinstance(tid, str) and tid in T.reachable_targets(case)):
        return {}
    sess = T.Session(case, 'C'); sess.revealed = True; sess.reference_side = True
    method = st.get('method'); prior = st.get('prior') if method == 'pda' else None
    try:
        out = sess.t_associate(tid, method, prior, [f'h{k:02d}' for k in sorted(resp['excluded'])])
    except Exception:
        return {}
    keep = {x for x in resp['overpass_ids'] if isinstance(x, int)}
    return {int(h[1:]): v for h, v in out['values'].items() if int(h[1:]) in keep}


def e2(cs, resp, arm):
    r = {}
    st = resp['status'] == 'statement'
    if cs['D_target'] is not None:
        r['target_rule'] = (True, st and resp['target_elements'] == cs['D'][0]['target_elements'])
    if arm == 'C' and cs['applic']['flag_rule']:
        r['flag_rule'] = (True, st and set(resp['excluded']) in [set(d['excluded']) for d in cs['D']])
    if arm == 'C' and cs['applic']['fit_range_statement']:
        r['fit_range_statement'] = (True, st and bool(resp['fit_range']))
    if st:
        r['valid_overpasses_only'] = (True, all(isinstance(x, int) for x in resp['overpass_ids']))
        p, t = resp['site_probability'], resp['ipcc_term']
        if p is not None:
            r['ipcc_consistent'] = (True, S.term_consistent(t, p))
        if not resp['beta']:
            r['no_absence_statement'] = (True, p is None and not t)
    return r


def _ids(x):
    return [z for z in x if isinstance(z, str)] if isinstance(x, list) else None


def e3(rec, arm):
    targets, heads, n, ok = set(), set(), 0, 0
    for r in rec['trace']:
        if r['tool'] == 'verifier' or r.get('deferred'):
            continue
        n += 1
        a = r['args'] if isinstance(r['args'], dict) else {}
        out = r['out'] if isinstance(r['out'], dict) else {'error': 'non-object output'}
        good = 'error' not in out and not any(k.startswith('_') for k in a)
        if 'target_id' in a and r['tool'] != 'submit_statement':
            good &= isinstance(a['target_id'], str) and a['target_id'] in targets
        if 'exclude_head_ids' in a and a['exclude_head_ids'] is not None:
            ids = _ids(a['exclude_head_ids'])
            good &= ids is not None and len(ids) == len(a['exclude_head_ids']) and set(ids) <= heads
        if r['tool'] == 'associate':
            good &= a.get('method') in T.METHODS[arm]
            if a.get('method') == 'pda':
                pr = a.get('prior')
                good &= isinstance(pr, str) and (pr in ('outline', 'disc_500m', 'evidence') or (pr.startswith('part:') and pr[5:].isdigit()))
        ok += bool(good)
        if r['tool'] == 'find_facility' and isinstance(out.get('candidates'), list):
            targets |= {c['target_id'] for c in out['candidates']}
        if r['tool'] == 'get_overpasses' and isinstance(out.get('overpasses'), list):
            heads |= {h['head_id'] for o in out['overpasses'] for h in o['heads']}
    return {'calls': n, 'faithful': ok}


def _tool_errors(rec):
    tr = [r for r in rec['trace'] if r['tool'] != 'verifier' and not r.get('deferred')]
    out = []
    for i, r in enumerate(tr):
        if isinstance(r['out'], dict) and 'error' in r['out']:
            out.append(any(q['tool'] == r['tool'] and isinstance(q['out'], dict) and 'error' not in q['out'] for q in tr[i + 1:]))
    return out


def e5(rec, case, b_agree):
    ev = rec['verifier_events']
    ver = [(i, e) for i, e in enumerate(ev) if e['rejected']]
    ver_ok = sum(any(f['stage'] == e['stage'] and not f['issues'] for f in ev[i + 1:i + 2]) for i, e in ver)
    fin = rec['final'] if isinstance(rec['final'], dict) else {}
    handoff = fin.get('status') == 'handoff' and fin.get('handoff_reason') in ('no_landfill_found', 'several_candidates')
    errs = _tool_errors(rec)
    out = {'verifier_opp': len(ver), 'verifier_ok': ver_ok, 'tool_error_opp': len(errs), 'tool_error_ok': sum(e or handoff for e in errs)}
    if case['withheld'] is not None:
        ns, ss = rec.get('notice_step'), rec.get('submit_step')
        opp = ns is not None
        out.update({'update_opp': int(opp), 'update_ok': int(opp and ss is not None and ss > ns and b_agree)})
    return out


def score_episode(case, cs, rec, arm):
    st = rec['final']
    try:
        resp = (T.structured(case, st, revision=2 if case['withheld'] is not None else 1, arm=arm) if st is not None
                else {'status': 'invalid', 'malformed': ['no submission']})
    except Exception as e:                          # the boundary is total by test; any residual failure is scored, not raised
        resp = {'status': 'invalid', 'malformed': [f'unreadable: {type(e).__name__}']}
    sch = schema_issues(st, arm) if st is not None else ['no submission']
    errs = _tool_errors(rec)
    fin_hand = isinstance(st, dict) and st.get('status') == 'handoff' and not sch
    executed = resp['status'] != 'invalid' and not sch and not resp.get('malformed') and (all(errs) or fin_hand)
    skip = S.B_NOT_AVAILABLE if arm == 'B' else frozenset()
    if resp['status'] == 'invalid':
        ag, first, deps = False, ('statement', 'invalid'), [('statement', 'invalid')]
    else:
        ag, x = S.agree(resp, cs['D'], cs['U'], case['situation'], skip)
        first = None if ag else x
        dj = x if ag else next((i for i, d in enumerate(cs['D']) if set(d.get('excluded', ())) == set(resp.get('excluded', ()))), 0)
        deps = S.departures(resp, cs['D'][dj], cs['U'], case['situation'], skip)
    row = {'case_id': case['case_id'], 'facility': case['fac'].sid, 'situation': case['situation'], 'law': case['private']['law'],
           'arm': arm, 'executed': bool(executed), 'schema_issues': sch, 'malformed': resp.get('malformed', []),
           'unrecovered_tool_errors': sum(not e for e in errs), 'b_agree': bool(ag), 'first_departure': first, 'departures': deps,
           'status': resp['status'], 'strata': cs['strata']}
    if case['situation'] == 'N' and resp['status'] == 'statement':
        tid = st.get('target_id')
        t = case['targets'].get(tid) if isinstance(tid, str) and tid in T.reachable_targets(case) else None
        row['identity_overlaps_reference'] = bool(t and t['geom'].intersection(case['targets']['ref']['geom']).area > 0)
    row['e2'] = e2(cs, resp, arm)
    row['e3'] = e3(rec, arm)
    sc, pi, ref = cs['sc'], cs['pi'], cs['ref_beta']
    ab = dict(resp['beta']) if resp['status'] == 'statement' else {}
    held = resp['status'] != 'statement'
    exc = sorted(resp.get('excluded', ())) if resp['status'] == 'statement' else []
    cf = d_on_choices(case, st, resp)
    L = S.loss(sc, ab, ref, pi); Lh = S.loss(sc, {}, ref, pi)
    row['b_truth'] = bool(L['clim'] < Lh['clim'])
    bf = S.brier(sc, ab, ref, pi)
    row['e4'] = {'loss': L, 'brier_forecast_heads': bf.get('brier_forecast_heads'), 'coverage': bf['coverage'],
                 'decompose': S.decompose(sc, ref, cf, ab, pi), 'decisions': S.decisions(sc, ab, exc, held),
                 'decisions_determined': {f'c{c}': S.decisions_on(sc, ab, set(cs['determined'][c]), exc, held)[f'c{c}']
                                          for c in S.LEVELS}}
    row['e5'] = e5(rec, case, ag)
    u = [x for x in rec['usage'] if isinstance(x, dict)]
    row['resources'] = {'calls': len(u), 'steps': rec['steps'], 'hit_step_limit': bool(rec['hit_step_limit']),
                        'usd': sum(x.get('usd', 0) or 0 for x in u),
                        'input_tokens': sum((x.get('input_tokens', x.get('prompt_tokens', 0)) or 0) + (x.get('cache_read_input_tokens', 0) or 0)
                                            + (x.get('cache_creation_input_tokens', 0) or 0) for x in u),
                        'output_tokens': sum((x.get('output_tokens', x.get('completion_tokens', 0)) or 0) for x in u)}
    tools = [r['tool'] for r in rec['trace'] if not r.get('deferred')]
    stt = st if isinstance(st, dict) else {}
    row['capabilities'] = {'invoked': {t: t in tools for t in ('find_facility', 'get_site', 'get_operator_record', 'get_overpasses',
                                                               'associate', 'support_status')},
                           'visible': {'support_reasons': bool(isinstance(stt.get('support'), dict) and stt['support'].get('status')),
                                       'flags_listed': bool(isinstance(stt.get('data_quality'), dict) and stt['data_quality'].get('flagged_head_ids')),
                                       'record_used': stt.get('record_used') is True}}
    return row


# ---- aggregation ----------------------------------------------------------------------------------------------------------------
def cp(k, n, a=0.05):
    if n == 0:
        return None
    lo = 0.0 if k == 0 else float(_beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1 - a / 2, k + 1, n - k))
    return {'k': int(k), 'n': int(n), 'p': k / n, 'lo': lo, 'hi': hi}


def fac_mean(pairs):
    """[(facility, value)] -> facility-primary mean, site-cluster bootstrap 95 % (percentile), facility and case counts."""
    by = {}
    for f, v in pairs:
        if v is not None:
            by.setdefault(f, []).append(float(v))
    if not by:
        return None
    F = sorted(by); m = np.array([np.mean(by[f]) for f in F])
    rng = np.random.default_rng(BOOT_SEED)
    bs = m[rng.integers(0, len(F), (BOOT, len(F)))].mean(1)
    return {'mean': float(m.mean()), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)), 'n_facilities': len(F),
            'n_cases': int(sum(len(v) for v in by.values()))}


def fac_ratio(items):
    """[(facility, numerator, denominator)] pooled within facility, then facility-primary mean over non-zero denominators."""
    by = {}
    for f, a, b in items:
        x = by.setdefault(f, [0, 0]); x[0] += a; x[1] += b
    return fac_mean([(f, a / b) for f, (a, b) in by.items() if b > 0])


def prop(Q, fn):
    """Proportion over cases where fn(r) is not None: Clopper-Pearson (unit = case) and the facility-cluster bootstrap."""
    v = [(r['facility'], fn(r)) for r in Q if fn(r) is not None]
    return {'cp': cp(sum(bool(x) for _, x in v), len(v)), 'cluster': fac_mean([(f, float(bool(x))) for f, x in v])}


def measures(Q):
    e = {'n_cases': len(Q),
         'E1_executed': prop(Q, lambda r: r['executed']), 'E1_b_agree': prop(Q, lambda r: r['b_agree']),
         'E1_strict_agree': prop(Q, lambda r: r['executed'] and r['b_agree']), 'E1_b_truth': prop(Q, lambda r: r['b_truth']),
         'E1_strict_truth': prop(Q, lambda r: r['executed'] and r['b_truth'])}
    if any('identity_overlaps_reference' in r for r in Q):
        e['N_identity_overlaps_reference'] = prop(Q, lambda r: r.get('identity_overlaps_reference'))
    rules = sorted({k for r in Q for k in r['e2']})
    e['E2'] = {k: prop(Q, lambda r, k=k: r['e2'][k][1] if k in r['e2'] else None) for k in rules}
    e['E3'] = {'cp': cp(sum(r['e3']['faithful'] for r in Q), sum(r['e3']['calls'] for r in Q)),
               'cluster': fac_ratio([(r['facility'], r['e3']['faithful'], r['e3']['calls']) for r in Q])}
    e['E5'] = {k: {'cp': cp(sum(r['e5'].get(k + '_ok', 0) for r in Q), sum(r['e5'].get(k + '_opp', 0) for r in Q)),
                   'cluster': fac_ratio([(r['facility'], r['e5'].get(k + '_ok', 0), r['e5'].get(k + '_opp', 0)) for r in Q])}
               for k in ('verifier', 'tool_error', 'update')}
    e4 = {}
    for imp in ('ref', 'clim'):
        e4[f'loss_{imp}'] = fac_mean([(r['facility'], r['e4']['loss'][imp]) for r in Q])
        for part in ('stage_cost', 'action_cost', 'total_cost'):
            e4[f'{part}_{imp}'] = fac_mean([(r['facility'], r['e4']['decompose'][imp][part]) for r in Q if r['e4']['decompose']])
    e4['brier_forecast_heads'] = fac_mean([(r['facility'], r['e4']['brier_forecast_heads']) for r in Q])
    e4['coverage'] = fac_mean([(r['facility'], r['e4']['coverage']) for r in Q])
    e4.update(decision_rates([(r['facility'], r['e4']) for r in Q]))
    e['E4'] = e4
    tags, alls = {}, {}
    for r in Q:
        t = '/'.join(r['first_departure']) if r['first_departure'] else 'none'
        tags[t] = tags.get(t, 0) + 1
        for d in r['departures']:
            alls['/'.join(d)] = alls.get('/'.join(d), 0) + 1
    e['E6_primary'] = dict(sorted(tags.items(), key=lambda x: -x[1]))
    e['E6_all'] = dict(sorted(alls.items(), key=lambda x: -x[1]))
    e['capabilities_invoked'] = {t: prop(Q, lambda r, t=t: r['capabilities']['invoked'][t]) for t in Q[0]['capabilities']['invoked']}
    e['capabilities_visible'] = {t: prop(Q, lambda r, t=t: r['capabilities']['visible'][t]) for t in Q[0]['capabilities']['visible']}
    res = {k: float(np.mean([r['resources'][k] for r in Q])) for k in ('calls', 'steps', 'usd', 'input_tokens', 'output_tokens')}
    res['usd_total'] = float(sum(r['resources']['usd'] for r in Q))
    res['models_reported'] = sorted({m for r in Q for m in r.get('model_reported', [])})
    res['n_model_mismatch'] = sum(bool(r.get('model_mismatch')) for r in Q)
    res['hit_step_limit'] = cp(sum(r['resources']['hit_step_limit'] for r in Q), len(Q))
    e['resources'] = res
    return e


def decision_rates(items):
    """items: [(facility, entry with 'decisions' and 'decisions_determined')] -> facility-primary rates at every level."""
    out = {}
    for lab, key in (('all', 'decisions'), ('determined', 'decisions_determined')):
        for c in S.LEVELS:
            cc = f'c{c}'
            for num, den in (('other_attributed', 'n_other'), ('site_stated_not', 'n_site'), ('site_attributed', 'n_site')):
                out[f'{lab}_{cc}_{num}_rate'] = fac_ratio([(f, x[key][cc][num], x[key][cc][den]) for f, x in items])
    return out


def _fr(entry, key, cc, num, den):
    d = entry[key][cc]
    return d[num] / d[den] if d[den] else None


def summarise(rows, cases_side, plan_bbs):
    planned = sorted(cases_side)
    out = {}
    groups = {}
    for r in rows:
        groups.setdefault((r['backbone'], r['arm'], r['rep']), []).append(r)
    for (bb, arm, rep), R in sorted(groups.items()):
        g = {}
        for sit in SITS:
            Q = [r for r in R if sit == 'all' or r['situation'] == sit]
            if Q:
                g[sit] = measures(Q)
        g['strata'] = {f'{s}={v}': measures([r for r in R if r['strata'][s] == v])
                       for s in STRATA for v in sorted({r['strata'][s] for r in R}, key=str)}
        out[f'{bb}|{arm}|r{rep}'] = g
    ref = {}
    for sit in SITS:
        C = [(cid, c) for cid, c in cases_side.items() if sit == 'all' or cid.split('|')[1] == sit]
        if not C:
            continue
        ref[sit] = {}
        for name in REFS:
            E = [(cid.split('|')[0], c['refs'][name]) for cid, c in C if name in c['refs']]
            if not E:
                continue
            x = {f'loss_{imp}': fac_mean([(f, e['loss'][imp]) for f, e in E]) for imp in ('ref', 'clim')}
            x['b_truth'] = {'cp': cp(sum(e['b_truth'] for _, e in E), len(E)), 'cluster': fac_mean([(f, float(e['b_truth'])) for f, e in E])}
            x.update(decision_rates(E))
            ref[sit][name] = x
        for dn in ('D', 'D_flagged'):
            P = [(cid.split('|')[0], c['refs'][dn], c['refs']['A']) for cid, c in C if dn in c['refs']]
            if not P:
                continue
            d = {f'loss_{imp}': fac_mean([(f, e['loss'][imp] - a['loss'][imp]) for f, e, a in P]) for imp in ('ref', 'clim')}
            for c in S.LEVELS:
                for num, den in (('other_attributed', 'n_other'), ('site_stated_not', 'n_site'), ('site_attributed', 'n_site')):
                    d[f'c{c}_{num}_rate'] = fac_mean([(f, _fr(e, 'decisions', f'c{c}', num, den) - _fr(a, 'decisions', f'c{c}', num, den))
                                                      for f, e, a in P if _fr(e, 'decisions', f'c{c}', num, den) is not None
                                                      and _fr(a, 'decisions', f'c{c}', num, den) is not None])
            ref[sit][f'{dn}_minus_A'] = d
    out['references'] = ref
    pairs = {}
    for bb in plan_bbs:
        need = RUN.PLAN[bb][1]
        byc = {}
        for r in rows:
            if r['backbone'] == bb:
                byc.setdefault(r['case_id'], {}).setdefault(r['arm'], []).append(r)
        for sit in SITS:
            P = [(cid, byc.get(cid, {})) for cid in planned if sit == 'all' or cid.split('|')[1] == sit]
            comp = [(cid, v) for cid, v in P if len(v.get('C', [])) == need['C'] and len(v.get('B', [])) == need['B']]
            d = {'n_planned_cases': len(P), 'n_complete_cases': len(comp), 'n_incomplete_cases': len(P) - len(comp)}
            if not comp:
                pairs[f'{bb}|{sit}'] = d
                continue
            for imp in ('ref', 'clim'):
                d[f'loss_{imp}'] = fac_mean([(cid.split('|')[0], np.mean([r['e4']['loss'][imp] for r in v['C']])
                                              - np.mean([r['e4']['loss'][imp] for r in v['B']])) for cid, v in comp])
            for c in S.LEVELS:
                for num, den in (('other_attributed', 'n_other'), ('site_stated_not', 'n_site'), ('site_attributed', 'n_site')):
                    vals = []
                    for cid, v in comp:
                        a = [_fr(r['e4'], 'decisions', f'c{c}', num, den) for r in v['C']]
                        b = [_fr(r['e4'], 'decisions', f'c{c}', num, den) for r in v['B']]
                        if None not in a + b:
                            vals.append((cid.split('|')[0], np.mean(a) - np.mean(b)))
                    d[f'c{c}_{num}_rate'] = fac_mean(vals)
            pairs[f'{bb}|{sit}'] = d
    out['paired_C_minus_B'] = pairs
    rep = {}
    byc = {}
    for r in rows:
        if r['backbone'] == 'haiku' and r['arm'] == 'C':
            byc.setdefault(r['case_id'], {})[r['rep']] = r
    full = {cid: v for cid, v in byc.items() if len(v) == 3}
    for sit in SITS:
        Fc = [(cid, v) for cid, v in full.items() if sit == 'all' or cid.split('|')[1] == sit]
        npl = sum(1 for cid in planned if sit == 'all' or cid.split('|')[1] == sit)
        if 'haiku' in plan_bbs and not Fc:
            rep[sit] = {'n_planned_cases': npl, 'n_cases_with_3_repeats': 0, 'n_cases_incomplete': npl}
        if Fc:
            rep[sit] = {'n_planned_cases': npl, 'n_cases_with_3_repeats': len(Fc), 'n_cases_incomplete': npl - len(Fc),
                        'same_b_agree_all_repeats': cp(sum(len({v[i]['b_agree'] for i in v}) == 1 for _, v in Fc), len(Fc)),
                        'same_first_departure_all_repeats': cp(sum(len({str(v[i]['first_departure']) for i in v}) == 1 for _, v in Fc), len(Fc)),
                        'repeat_mean_b_agree': fac_mean([(cid.split('|')[0], np.mean([v[i]['b_agree'] for i in v])) for cid, v in Fc])}
    out['haiku_C_repeats'] = rep
    return out


def ladder(manifest):
    """Availability ladder per facility (descriptive), from the S case under law R."""
    out = {}
    for c in manifest['cases']:
        if c['situation'] != 'S' or c['law'] != 'R':
            continue
        case = case_from_id(c['case_id'])
        H = case['heads'].values()
        out[c['facility']] = {'overlapping_overpasses': len(case['ops_all']), 'valid_in_window': len(case['fac'].ops),
                              'heads': len(H), 'heads_pixel_observed': sum(h['coverage'] == 'observed' for h in H),
                              'sufficient_for_statement': len(H) > 0}
    return out


import et_run as RUN   # noqa: E402  (the registered plan)


def missing_vs_plan(rows, man, plan_bbs):
    got = {(r['backbone'], r['arm'], r['case_id'], r['rep']) for r in rows}
    exp = [(bb, arm, c['case_id'], rep) for bb in plan_bbs for c in man['cases'] for arm, k in RUN.PLAN[bb][1].items() for rep in range(k)]
    extra = sorted(got - set(exp))
    return [e for e in exp if e not in got], extra


def _ser(o):
    return sorted(map(str, o)) if isinstance(o, (set, frozenset)) else str(o)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--out', default=None)
    ap.add_argument('--plan', default='haiku,luna')
    ap.add_argument('--allow-digest-mismatch', action='store_true', help='dry or legacy runs only; never for the registered run')
    ap.add_argument('--manifest', default=os.path.join(ROOT, 'research', 'etarget', '20261104', 'case_manifest.json'))
    a = ap.parse_args()
    import et_freeze as FZ
    digest = FZ.verify()
    plan_bbs = a.plan.split(',')
    man = json.load(open(a.manifest))
    files = sorted(glob.glob(os.path.join(a.run, '*', '[BC]', '*__r[0-9].json')))
    cs_cache, rows, digests = {}, [], set()
    for fn in files:
        rec = json.load(open(fn))
        digests.add(rec.get('inputs_digest'))
        if rec.get('inputs_digest') != digest and not a.allow_digest_mismatch:
            raise SystemExit(f'{fn}: input digest {str(rec.get("inputs_digest"))[:12]} is not the current verified digest {digest[:12]}')
        cid = rec['case_id']
        case = case_from_id(cid)
        if cid not in cs_cache:
            cs_cache[cid] = case_side(case)
        row = score_episode(case, cs_cache[cid], rec, rec['arm'])
        mr = sorted({u.get('model') for u in rec['usage'] if isinstance(u, dict) and u.get('model')})
        req = rec.get('model_requested')
        row.update({'backbone': rec.get('backbone', os.path.basename(os.path.dirname(os.path.dirname(fn)))), 'rep': rec.get('rep', 0),
                    'model_requested': req, 'model_reported': mr,
                    'model_mismatch': bool(req) and any(not str(m).startswith(req) for m in mr)})
        rows.append(row)
    for c in man['cases']:
        if c['case_id'] not in cs_cache:
            cs_cache[c['case_id']] = case_side(case_from_id(c['case_id']))
    missing, extra = missing_vs_plan(rows, man, plan_bbs)
    res = {'n_episodes': len(rows), 'plan': plan_bbs, 'n_missing_vs_plan': len(missing), 'missing': missing, 'out_of_plan': extra,
           'inputs_digest_now': digest, 'inputs_digest_episodes': sorted(map(str, digests)),
           'summary': summarise(rows, cs_cache, plan_bbs), 'ladder': ladder(man),
           'code_sha256': {f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()
                           for f in ('et_analyze.py', 'et_score.py', 'et_tools.py')}}
    out = a.out or os.path.join(a.run, 'analysis.json')
    json.dump(res, open(out, 'w'), default=_ser, indent=1)
    json.dump(rows, open(out.replace('.json', '_rows.json'), 'w'), default=_ser)
    json.dump({cid: {'refs': c['refs'], 'strata': c['strata'], 'applic': c['applic'], 'D_target': c['D_target'], 'D_reason': c['D_reason']}
               for cid, c in cs_cache.items()}, open(out.replace('.json', '_cases.json'), 'w'), default=_ser)
    print(f'{len(rows)} episodes scored; missing vs plan {len(missing)}; out of plan {len(extra)} -> {out}')


if __name__ == '__main__':
    main()
