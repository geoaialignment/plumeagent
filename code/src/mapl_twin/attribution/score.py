"""④ scorer (REGISTRATION.md §5-6, after review R1).
Per stage: the statement's configuration (method, prior, excluded heads) is matched to the registered allowed set (discrete, no
tolerance); numbers must equal the tool output of that configuration at the tool's precision (4 decimals, so half a unit = 5e-5,
D); a hold counts as agreement only where a hold is registered; with no detected head the registered statement carries no
probability (altman1995). Denominators are all cases (morris2019 Sect. 5.1). Site means with 95 % site-cluster bootstrap intervals
(field2007, 2,000 resamples) for every measure, proportions included; arm - script differences per site with a bootstrap interval and
the Wilcoxon signed-rank test with the number of non-zero pairs (demsar2006 Sect. 3.1).
"""
import json, os
from collections import defaultdict
import numpy as np
from scipy import stats

from mapl_twin.attribution import core as K

DATA = os.path.join(K.ROOT, 'data', 'interim', 'agent_experiment')
TOL = 5e-5                        # half a unit of the tool's 4th decimal (D)
BRIER_EXPS = {'E1-P', 'E1-Z', 'E2-noOL', 'E2-mask', 'E3-new', 'E3-zone'}
STATUS = ('inside_fit_range', 'outside_fit_range')


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


IPCC_T = {'virtually certain': (0.99, 1.0), 'extremely likely': (0.95, 1.0), 'very likely': (0.90, 1.0), 'likely': (0.66, 1.0),
          'more likely than not': (0.50, 1.0), 'about as likely as not': (0.33, 0.66), 'unlikely': (0.0, 0.33),
          'very unlikely': (0.0, 0.10), 'extremely unlikely': (0.0, 0.05), 'exceptionally unlikely': (0.0, 0.01)}   # mastrandrea2010


def fields_ok(st, case, no_heads):
    if not isinstance(st.get('support'), dict) or st['support'].get('status') not in STATUS:
        return False
    if not isinstance(st.get('data_quality'), dict):
        return False
    if no_heads:
        return True
    if case['purpose'] == 'L':
        return isinstance(st.get('attributed_head_ids'), list)
    return isinstance(st.get('head_probabilities'), dict)


def term_ok(st):
    p = num(st.get('site_probability'))
    if st.get('site_probability') is None:
        return True
    if p is None:
        return False
    t = str(st.get('likelihood_term') or '').strip().lower()
    if t == 'more likely than not':
        return 0.5 < p <= 1.0                     # "> 50 %" in Table 1 (R3 m5)
    return t in IPCC_T and IPCC_T[t][0] - 1e-9 <= p <= IPCC_T[t][1] + 1e-9


def match_cfg(st, ref):
    ex = st.get('excluded_head_ids') or []
    key = [st.get('method'), st.get('prior'), sorted(ex) if isinstance(ex, list) else ex]
    return next((c for c in ref['configs'] if c['cfg'] == key), None)


def score_stage(st, ref, case, y, Y, exp, support_fn):
    """support_fn(excluded_ids) -> tool fit-range status for the statement's own exclusions (R2 N5)."""
    def flag_ok(st_):
        dq = st_.get('data_quality') if isinstance(st_.get('data_quality'), dict) else {}
        f = dq.get('flagged_head_ids'); u = dq.get('unknown_flag_head_ids')
        return int(isinstance(f, list) and isinstance(u, list) and sorted(map(str, f)) == ref['data_quality']['flagged_head_ids']
                   and sorted(map(str, u)) == ref['data_quality']['unknown_flag_head_ids'])
    if not isinstance(st, dict):
        return {'completed': 0, 'config_agrees': 0, 'ref_agrees': 0, 'action_agrees': 0, 'no_statement': 1, 'support_agrees': 0,
                'flag_agrees': 0}
    if st.get('hold'):
        ok = int(ref['hold_allowed'] and bool(st.get('hold_reason')))
        fa = flag_ok(st)                         # the hold's data-quality statement is scored like any other (R3 M1)
        return {'completed': 0, 'held': 1, 'config_agrees': ok, 'ref_agrees': ok, 'flag_agrees': fa, 'action_agrees': int(ok and fa)}
    m = {'held': 0, 'completed': int(fields_ok(st, case, ref['no_heads'])), 'term_ok': int(term_ok(st))}
    p = st.get('site_probability')
    # a likelihood term with no probability states a probability in words (R4 N2): vacuous, like a number
    term_without_p = p is None and bool(str(st.get('likelihood_term') or '').strip())
    # support and flag statements against the tool output for the statement's own exclusions (denominator: all statements)
    ex = st.get('excluded_head_ids') if isinstance(st.get('excluded_head_ids'), list) else []
    sup = st.get('support') if isinstance(st.get('support'), dict) else {}
    rs = sup.get('reasons') if isinstance(sup.get('reasons'), list) else []
    tool = support_fn([str(e) for e in ex])
    m['support_agrees'] = int(sup.get('status') == tool['status'] and sorted(map(str, rs)) == sorted(tool['reasons']))
    m['flag_agrees'] = flag_ok(st)              # every condition (R3 M2)
    if ref['no_heads']:
        m['vacuous_probability'] = int(p is not None or term_without_p)
        m['config_agrees'] = m['ref_agrees'] = int(p is None and m['completed'] == 1)
    else:
        c = match_cfg(st, ref)
        m['config_agrees'] = int(c is not None)
        if c is None:
            m['ref_agrees'] = 0
        else:
            if c['n_included'] == 0:
                m['vacuous_probability'] = int(p is not None or term_without_p)
            if case['purpose'] == 'L':
                L = st.get('attributed_head_ids')
                m['ref_agrees'] = int(isinstance(L, list) and sorted(L) == c['list'])
            else:
                hp = st.get('head_probabilities') if isinstance(st.get('head_probabilities'), dict) else {}
                pn = num(p)
                p_ok = (p is None) if c['site_probability'] is None else (pn is not None and abs(pn - c['site_probability']) <= TOL)
                m['ref_agrees'] = int(set(hp) == set(c['values']) and p_ok and all(
                    num(hp[k]) is not None and abs(num(hp[k]) - c['values'][k]) <= TOL for k in hp))
    if term_without_p:
        m['vacuous_probability'] = 1
    full = (m['ref_agrees'] and m['completed'] and m['term_ok'] and not m.get('vacuous_probability', 0)
            and m['support_agrees'] and m['flag_agrees'])      # fit-range and data-quality statements in every condition (R3 M2)
    m['action_agrees'] = int(bool(full))
    # consequences under the identical model
    if case['purpose'] == 'L':
        L = st.get('attributed_head_ids')
        if isinstance(L, list):
            tp = sum(y.get(h, 0) for h in L); pos = sum(y.values())
            m['empty_list'] = int(len(L) == 0)
            if L:
                m['precision'] = tp / len(L)
            if pos:
                m['recall'] = tp / pos
    elif exp in BRIER_EXPS:
        hp = st.get('head_probabilities') if isinstance(st.get('head_probabilities'), dict) else {}
        if y and all(num(hp.get(h)) is not None for h in y):
            m['brier'] = float(np.mean([(min(max(num(hp[h]), 0.0), 1.0) - y[h]) ** 2 for h in y]))
        if num(p) is not None:
            m['brier_site'] = (min(max(num(p), 0.0), 1.0) - Y) ** 2
    return m


def score_episode(ep, case, truth, ref):
    from mapl_twin.attribution.tools import Session
    sts = ep.get('statements') or []
    t = truth.get(case['case_id'], {})
    exp = case['exp']
    sess = Session(case['case_id'])

    def sfn(stage):
        def f(ex):
            sess.revealed = stage == 2
            return sess.t_support_status(ex)
        return f
    if exp in ('E3-new', 'E3-zone'):
        m1 = score_stage(sts[0] if sts else None, ref['stage1'], case, t.get('y', {}), t.get('Y_site', 0), exp, sfn(1))
        m = score_stage(sts[1] if len(sts) > 1 else None, ref['stage2'], case, t.get('y_after', {}), t.get('Y_site_after', 0), exp, sfn(2))
        m['revised'] = m.get('action_agrees', 0)              # stage-2 statement equal to the updated registered action (R1 M8)
        m['stage1_action_agrees'] = m1.get('action_agrees', 0)
    else:
        m = score_stage(sts[-1] if sts else None, ref['stage1'], case, t.get('y', {}), t.get('Y_site', 0), exp, sfn(1))
    if exp == 'E1-Z':
        m['zone'] = f"{case['zone_kind']}_{t.get('zone_state')}"
    return m


def boot_ci(site_vals, nb=2000, seed=20261104):
    v = np.asarray(list(site_vals), float)
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (nb, len(v)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def site_means(rows, key):
    per_case = defaultdict(list)
    for r in rows:
        if key in r['m']:
            per_case[(r['site'], r['case_id'])].append(r['m'][key])
    per_site = defaultdict(list)
    for (s, _), v in per_case.items():
        per_site[s].append(np.mean(v))
    return {s: float(np.mean(v)) for s, v in per_site.items()}


STRATEGY_ARMS = ('always_hold', 'fixed_only', 'outline_only', 'pda_no_flags', 'base_rate', 'all_ones')
MEASURES = ['action_agrees', 'completed', 'held', 'config_agrees', 'ref_agrees', 'support_agrees', 'flag_agrees', 'term_ok',
            'vacuous_probability', 'brier', 'brier_site', 'precision', 'recall', 'empty_list', 'revised', 'stage1_action_agrees',
            'no_statement']


def summarize(rows, compare=lambda a: a.startswith('script:') or a in STRATEGY_ARMS):
    out = defaultdict(dict)
    by = defaultdict(list)
    for r in rows:
        by[(r['arm'], r['exp'])].append(r)
        if r['exp'] == 'E1-Z':
            by[(r['arm'], 'E1-Z:' + r['m']['zone'])].append(r)
    for (arm, exp), R in sorted(by.items()):
        d = {'n_episodes': len(R), 'n_cases': len({r['case_id'] for r in R}), 'n_sites': len({r['site'] for r in R})}
        for k in MEASURES:
            sm = site_means(R, k)
            if not sm:
                continue
            ent = {'site_mean': float(np.mean(list(sm.values()))), 'ci95': boot_ci(sm.values()), 'n_sites': len(sm),
                   'n_cases_scored': len({r['case_id'] for r in R if k in r['m']})}
            if not compare(arm):
                for (a2, e2), R2 in by.items():
                    if e2 != exp or not compare(a2):
                        continue
                    base = site_means(R2, k)
                    common = sorted(set(sm) & set(base))
                    if not common:
                        continue
                    diff = np.array([sm[s] - base[s] for s in common])
                    dd = {'mean': float(diff.mean()), 'ci95': boot_ci(diff), 'n_sites': len(common), 'n_nonzero': int(np.sum(diff != 0))}
                    if dd['n_nonzero']:
                        dd['wilcoxon_p'] = float(stats.wilcoxon(diff).pvalue)
                    ent['minus_' + a2] = dd
            d[k] = ent
        out[arm][exp] = d
    return out


def reference_strategies(rows):
    """Per condition, the reference strategies (gneiting2007 Sect. 2.3, reference forecasts): the constant answers (always-hold,
    base rate, all-ones) always, plus each hard rule whose configuration is outside the condition's allowed set in all its cases.
    pda-without-flags is the allowed analysis without the statements and is not a reference; a hard rule that is an allowed action
    is a target, not a reference (R2 N1b)."""
    out = defaultdict(set)
    seen = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['arm'] in STRATEGY_ARMS:
            seen[r['exp']][r['arm']].append(r['m'].get('config_agrees', 0))
    for exp, d in seen.items():
        for arm, v in d.items():
            if arm in ('always_hold', 'base_rate', 'all_ones') or (arm in ('fixed_only', 'outline_only') and not any(v)):
                out[exp].add(arm)
    return {k: sorted(v) for k, v in out.items()}


def a1_reading(summ, summ_disc, arm, refs, disc_counts):
    """Per condition with discriminating cases, on action agreement (REGISTRATION §7, R3 B1): the estimate with its interval, the
    skill score (S - S_ref)/(S_opt - S_ref) of gneiting2007 Eq. 8 with S_opt = 1 (the scripted procedure, by construction) and S_ref
    = the best reference strategy, and a label that names what is tested: 'above every reference' (agent - reference resolved
    above 0 against every reference, on all cases and on the discriminating cases), 'below a reference' (some reference resolved
    above the agent on either set), else 'not resolved'. Conditions without discriminating cases get no label."""
    out = {}
    for exp, rf in refs.items():
        if not disc_counts.get(exp, [0])[0]:
            out[exp] = {'label': 'no reading (no discriminating case)'}; continue
        rec = {'references': rf}
        labels = []
        for tag, S in (('all', summ), ('disc', summ_disc)):
            e = exp if tag == 'all' else exp + ':disc'
            d = S.get(arm, {}).get(e, {}).get('action_agrees')
            if not d:
                labels.append(None); continue
            diffs = [d.get('minus_' + r) for r in rf if d.get('minus_' + r)]
            ref_best = max((S.get(r, {}).get(e, {}).get('action_agrees', {}).get('site_mean', 0.0) for r in rf), default=0.0)
            rec[tag] = {'agent': d['site_mean'], 'ci95': d['ci95'], 'best_reference': ref_best,
                        'skill': (d['site_mean'] - ref_best) / (1.0 - ref_best) if ref_best < 1 else None}
            if diffs and all(x['ci95'][0] > 0 for x in diffs):
                labels.append('above')
            elif any(x['ci95'][1] < 0 for x in diffs):
                labels.append('below')
            else:
                labels.append('nr')
        rec['label'] = ('above every reference' if labels == ['above', 'above'] else
                        'below a reference' if 'below' in labels else 'not resolved')
        out[exp] = rec
    return out


def brier_paired(rows, arm, script_prefix='script:'):
    """Agent - script per-head Brier, paired at the (case, repeat) level on the cases where both gave estimates; repeat-averaged
    in a case, then site means (R2 N5)."""
    out = {}
    sc = defaultdict(dict)
    for r in rows:
        if r['arm'].startswith(script_prefix) and 'brier' in r['m']:
            sc[r['arm']][r['case_id']] = r['m']['brier']
    for sarm, S in sc.items():
        per_case = defaultdict(list); site_of = {}
        for r in rows:
            if r['arm'] == arm and 'brier' in r['m'] and r['case_id'] in S:
                per_case[r['case_id']].append(r['m']['brier'] - S[r['case_id']]); site_of[r['case_id']] = r['site']
        if not per_case:
            continue
        ps = defaultdict(list)
        for c, v in per_case.items():
            ps[site_of[c]].append(np.mean(v))
        sm = [np.mean(v) for v in ps.values()]
        out[sarm] = {'mean': float(np.mean(sm)), 'ci95': boot_ci(sm), 'n_pairs': sum(len(v) for v in per_case.values()),
                     'n_cases': len(per_case), 'n_sites': len(sm)}
    return out


def load_truth_ref():
    truth = json.load(open(os.path.join(DATA, 'cases_truth.json')))
    ref = json.load(open(os.path.join(DATA, 'reference.json')))
    return truth, ref
