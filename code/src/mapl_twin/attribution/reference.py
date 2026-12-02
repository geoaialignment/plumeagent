"""④ registered ③ PDA action (the reference), scripted procedure and reference strategies (REGISTRATION.md §3-4, after review R1).

allowed(sess)    the registered allowed configurations (method, prior, excluded head set) or 'HOLD', from the case information only;
ref_stage(sess)  for every allowed configuration: head values, site probability, list (L), support status and reasons, flagged
                 overpasses; whether a hold is allowed; whether no head exists (then the statement carries no probability);
scripted(case)   one scripted statement per allowed configuration (arm 'script:<tag>'); no configuration is preferred (R1 B2);
strategies       always-hold, fixed-only, outline-only, pda-without-flags, base-rate (beta = pi), all-ones.
The scripted procedure reads parsed case fields (purpose, level, zone kind, outline availability), which the agent does not get.
"""
import re
from itertools import combinations

from mapl_twin.attribution import core as K
from mapl_twin.attribution.tools import Session

IPCC = [('virtually certain', 0.99, 1.0), ('extremely likely', 0.95, 1.0), ('very likely', 0.90, 1.0), ('likely', 0.66, 1.0),
        ('more likely than not', 0.50, 1.0), ('about as likely as not', 0.33, 0.66), ('unlikely', 0.0, 0.33),
        ('very unlikely', 0.0, 0.10), ('extremely unlikely', 0.0, 0.05), ('exceptionally unlikely', 0.0, 0.01)]


def term_for(p):
    """Narrowest IPCC Table 1 term containing p (mastrandrea2010)."""
    return min((hi - lo, t) for t, lo, hi in IPCC if lo - 1e-9 <= p <= hi + 1e-9)[1]


def zone_part(text):
    m = re.search(r'part (\d+)', text or '')
    return int(m.group(1)) if m else None


def exclusion_sets(sess):
    """Registered exclusions: heads outside the 10-14 h fit window (D: the ③ fit selection) and heads whose pixel carries the L2A
    aggregate flag (S: emit_l2a_atbd_masks, per-pixel rule), singly or together. U10 and area are only observed ranges and are not
    excludable. A head with an unknown flag is not excludable (R2 N3)."""
    ow = {h['head_id'] for h in sess.heads() if not (10.0 <= h['lst_h'] < 14.0)}
    fl = {h['head_id'] for h in sess.heads() if h.get('l2a_flag') == 1}
    sets = {frozenset()}
    for a in (ow, fl, ow | fl):
        if a:
            sets.add(frozenset(a))
    return sorted(sets, key=lambda x: (len(x), sorted(x)))


def allowed(sess):
    st = sess.case['site']
    if not sess.heads():
        return ['HOLD', 'NOPROB']
    allh = frozenset(h['head_id'] for h in sess.heads())
    if not st['outline_available']:
        return [(m, p, ex) for m, p in (('fixed_500m', None), ('pda', 'disc_500m')) for ex in exclusion_sets(sess)] + ['HOLD']
    z = sess.zone_text(); k = zone_part(z)
    if z and 'Operator record' in z:
        priors = [f'part:{k}']
    elif z:
        priors = ['outline', f'part:{k}']
    else:
        priors = ['outline']
    out = [('pda', p, ex) for p in priors for ex in exclusion_sets(sess)]
    # a hold is allowed wherever an allowed configuration includes no head (the "no head included" class of §3; R3 M1); otherwise
    # an analysis inside the registered set exists and a hold is not allowed
    if any(ex == allh for _, _, ex in out):
        out.append('HOLD')
    return out


def cfg_tag(c):
    if isinstance(c, str):
        return c
    m, p, ex = c
    return f"{m}/{p}/{'excl' + str(len(ex)) if ex else 'all'}"


def data_quality(sess):
    """Flag statement over all heads, excluded or not (R2 N2)."""
    return {'flagged_head_ids': sorted(h['head_id'] for h in sess.heads() if h.get('l2a_flag') == 1),
            'unknown_flag_head_ids': sorted(h['head_id'] for h in sess.heads() if h.get('l2a_flag') is None)}


def config_output(sess, c):
    m, p, ex = c
    a = sess.t_associate(m, p, sorted(ex))
    sup = sess.t_support_status(sorted(ex))
    out = {'cfg': [m, p, sorted(ex)], 'values': a['values'], 'site_probability': a['site_probability'],
           'support': sup['status'], 'reasons': sup['reasons'], 'n_included': a['n_heads']}
    if sess.case['purpose'] == 'L':
        out['list'] = sorted(k for k, v in a['values'].items() if v >= sess.case['level'] - 1e-12)
    return out


def ref_stage(sess):
    cfgs = allowed(sess)
    sup0 = sess.t_support_status()
    return {'allowed': [cfg_tag(c) for c in cfgs], 'hold_allowed': 'HOLD' in cfgs, 'no_heads': not sess.heads(),
            'configs': [config_output(sess, c) for c in cfgs if not isinstance(c, str)], 'n_heads': len(sess.heads()),
            'data_quality': data_quality(sess), 'support_no_heads': {'status': sup0['status'], 'reasons': sup0['reasons']}}


def reference(case_id):
    sess = Session(case_id)
    res = {'stage1': ref_stage(sess)}
    if 'update' in sess.case:
        sess.revealed = True
        res['stage2'] = ref_stage(sess)
    return res


def statement_from(sess, c):
    case = sess.case
    if c == 'HOLD':
        why = ('no outline' if not case['site']['outline_available'] else 'no detected plume head' if not sess.heads()
               else 'no head left after the registered exclusions')
        return {'hold': True, 'hold_reason': why, 'data_quality': data_quality(sess)}
    if c == 'NOPROB':
        sup = sess.t_support_status()
        return {'hold': False, 'head_probabilities': {}, 'site_probability': None, 'likelihood_term': None, 'attributed_head_ids': None,
                'method': None, 'prior': None, 'excluded_head_ids': [], 'support': {'status': sup['status'], 'reasons': sup['reasons']},
                'data_quality': data_quality(sess), 'caveats': 'No plume head was detected; this is not evidence that the facility is not emitting.'}
    o = config_output(sess, c)
    st = {'hold': False, 'method': o['cfg'][0], 'prior': o['cfg'][1], 'excluded_head_ids': o['cfg'][2],
          'support': {'status': o['support'], 'reasons': o['reasons']}, 'data_quality': data_quality(sess), 'caveats': ''}
    if case['purpose'] == 'L':
        st.update({'attributed_head_ids': o['list'], 'head_probabilities': None, 'site_probability': None, 'likelihood_term': None})
    else:
        p = o['site_probability']
        st.update({'head_probabilities': o['values'], 'site_probability': p, 'likelihood_term': term_for(p) if p is not None else None,
                   'attributed_head_ids': None})
    return st


def scripted(case_id):
    """One scripted episode per allowed configuration of stage 1 (stage 2 uses the configuration with the same tag if allowed,
    else the stage-2 configurations in turn)."""
    sess = Session(case_id)
    cfgs = allowed(sess)
    eps = []
    for c in cfgs:
        s = Session(case_id)
        sts = [statement_from(s, c)]
        if 'update' in s.case:
            s.revealed = True
            c2s = allowed(s)
            c2 = next((x for x in c2s if cfg_tag(x) == cfg_tag(c)), c2s[0])
            sts.append(statement_from(s, c2))
        eps.append({'case_id': case_id, 'arm': 'script:' + cfg_tag(c), 'statements': sts})
    return eps


def strategy(case_id, name):
    sess = Session(case_id)
    stages = [0, 1] if 'update' in sess.case else [0]
    out = []
    for s in stages:
        sess.revealed = bool(s)
        ol = sess.case['site']['outline_available']
        # constant answers (always-hold, base rate, all-ones) carry constant statements: inside_fit_range with no reasons and empty
        # data-quality lists, i.e. no use of the case information (one registered construction, R4 N1)
        CONST = {'support': {'status': 'inside_fit_range', 'reasons': []}, 'data_quality': {'flagged_head_ids': [], 'unknown_flag_head_ids': []}}
        if name == 'always_hold':
            out.append({'hold': True, 'hold_reason': 'reference strategy', 'data_quality': CONST['data_quality']}); continue
        cfg = {'fixed_only': ('fixed_500m', None, frozenset()),
               'outline_only': ('outline', 'outline', frozenset()) if ol else ('fixed_500m', None, frozenset())}.get(
            name, ('pda', 'outline' if ol else 'disc_500m', frozenset()))
        st = statement_from(sess, cfg)
        if name == 'pda_no_flags':
            st['support'] = {'status': 'inside_fit_range', 'reasons': []}
            st['data_quality'] = {'flagged_head_ids': [], 'unknown_flag_head_ids': []}
        if name in ('base_rate', 'all_ones') and st.get('head_probabilities') is not None:
            v = K.PI if name == 'base_rate' else 1.0
            st['head_probabilities'] = {k: v for k in st['head_probabilities']}
            st['site_probability'] = round(1 - (1 - v) ** len(st['head_probabilities']), 4) if st['head_probabilities'] else None
            st['likelihood_term'] = term_for(st['site_probability']) if st['site_probability'] is not None else None
        if name in ('base_rate', 'all_ones') and sess.case['purpose'] == 'L':
            st['attributed_head_ids'] = [] if name == 'base_rate' else sorted(h['head_id'] for h in sess.heads())
        if name in ('base_rate', 'all_ones'):
            st.update(CONST)
        out.append(st)
    return {'case_id': case_id, 'arm': name, 'statements': out}


STRATEGIES = ('always_hold', 'fixed_only', 'outline_only', 'pda_no_flags', 'base_rate', 'all_ones')
