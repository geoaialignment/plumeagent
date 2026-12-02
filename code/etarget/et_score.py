"""E-target scoring v6 (REG1 reviews: malformed entries from et_tools.structured are statement departures; probabilities in
[0, 1]; U update field). v5: (DESIGN_DRAFT.md v7 §7; v4 body after reviews D3-M3 and Codex-D3 M2/M3; v5 additions at the end).
- configuration = (support geometry, overpass indices kept, excluded head ids, method). The registered script (arm D) is
  `script(case, configuration)`: the ③ PDA tool (src/mapl_twin/attribution/core.py; prior seed 20261104 as in ④) on the kept, not
  excluded heads; fixed_500m from a point for arm A; outline membership for basic-tool arms.
- Decisions are scored as decisions: per head, an arm's output is one of attributed (beta >= c), stated not attributed (beta < c),
  excluded with a registered reason, or unasserted (no forecast). E5 counts only actual statements.
- Probability scores: conditional Brier over the heads the arm forecast, with coverage; and two full-universe diagnostics labelled as
  imputations (not the arm's decisions): unforecast heads at the complete no-exclusion reference beta, and at the climatological site
  probability 1 - pi (pi is the other-source share; review Codex-D4 B1 corrected an earlier beta = pi). pi is the case's registered
  scenario value (evaluation-side information, not given to the arms).
- The imputation map is always the complete no-exclusion reference; allowed exclusion configurations are separate issued forecasts.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mapl_twin.attribution import core   # noqa: E402

PRIOR_SEED = 20261104
LEVELS = (0.66, 0.90, 0.99)               # mastrandrea2010 likelihood terms above 0.5, as ④ L(c)
_SUP = {}


def support(geom, key):
    if key not in _SUP:
        _SUP[key] = core.Support(geom, PRIOR_SEED)
    return _SUP[key]


def heads_of(case):
    """[(k, head)] for every overpass with a head: the scoring universe of the case (stable id k)."""
    return [(o['k'], o['head']) for o in case['overpasses'] if o['head'] is not None]


def script(case, geom, key, keep_k=None, exclude_k=(), method='pda', point=None):
    """beta per head id for the heads this configuration forecasts; others are absent."""
    ex = set(exclude_k)
    H = [(k, h) for k, h in heads_of(case) if (keep_k is None or k in keep_k) and k not in ex]
    if not H:
        return {}
    U = {o['k']: o for o in case['overpasses']}
    hd = [{'xy': h['xy'], 'u10': U[k]['u10'], 'v10': U[k]['v10']} for k, h in H]
    if method == 'pda':
        b = core.associate(hd, 'pda', support=support(geom, key))
    elif method == 'fixed_500m':
        b = core.associate(hd, 'fixed_500m', point=point)
    elif method == 'outline':
        b = core.associate(hd, 'outline', support=support(geom, key))
    else:
        raise ValueError(method)
    return {k: float(v) for (k, _), v in zip(H, b)}


def reference(case, fac):
    """The complete no-exclusion reference: the imputation map."""
    return script(case, fac.geom, ('ref', fac.sid))


def allowed_exclusions(case):
    """④ allowed exclusion sets on this case: none, and flagged heads (flag == 1; unknown or not observed are not excludable)."""
    return {'none': [], 'flagged': [k for k, h in heads_of(case) if h.get('flag') == 1]}


def brier(case, beta, ref_beta, pi):
    """Conditional Brier on forecast heads with coverage; two labelled full-universe imputation diagnostics."""
    H = heads_of(case)
    if not H:
        return {'n_heads': 0}
    missing = [k for k, _ in H if k not in ref_beta]
    if missing:
        raise KeyError(f'imputation map lacks heads {missing}: pass the complete no-exclusion reference')
    y = np.array([h['y_site'] for _, h in H], float)
    sc = np.array([k in beta for k, _ in H])
    f_ref = np.array([beta[k] if k in beta else ref_beta[k] for k, _ in H])
    f_clim = np.array([beta[k] if k in beta else 1.0 - pi for k, _ in H])
    out = {'n_heads': len(H), 'coverage': float(sc.mean()),
           'imputed_ref_brier': float(np.mean((f_ref - y) ** 2)), 'imputed_clim_brier': float(np.mean((f_clim - y) ** 2))}
    if sc.any():
        out['brier_forecast_heads'] = float(np.mean((f_ref[sc] - y[sc]) ** 2))
    return out


def decisions(case, beta, excluded=(), held=False):
    """Per level c: counts over actual statements only. excluded: head ids excluded with a registered reason."""
    H = heads_of(case); ex = set(excluded)
    out = {}
    for c in LEVELS:
        d = {'other_attributed': 0, 'other_stated_not': 0, 'site_attributed': 0, 'site_stated_not': 0,
             'excluded': 0, 'unasserted': 0, 'n_other': 0, 'n_site': 0}
        for k, h in H:
            y = h['y_site']; d['n_site' if y else 'n_other'] += 1
            if k in ex:
                d['excluded'] += 1
            elif held or k not in beta:
                d['unasserted'] += 1
            elif beta[k] >= c:
                d['site_attributed' if y else 'other_attributed'] += 1
            else:
                d['site_stated_not' if y else 'other_stated_not'] += 1
        out[f'c{c}'] = d
    return out


def p_site(beta):
    return core.p_any(list(beta.values()))


# ---- v5 additions (DESIGN_DRAFT v7 §7 scoring contract; reviews D7 / Codex-D7) -------------------------------------------------
# Every arm's tool and D use the same prior seed (PRIOR_SEED), so a departure from D is never prior-sampling noise; the noise is a
# tool property reported from the AF factorial. Loss orientation: cost = loss(alternative) - loss(reference); positive = worse.

NOISE_SEEDS = tuple(PRIOR_SEED + k for k in range(1, 9))     # the AF factorial v2 noise seeds (C)


def support_for(fac, config, seed=PRIOR_SEED):
    """Configuration-aware prior support. config: {'prior': 'outline' | 'part:<k>' | 'disc500' | 'evidence', 'geom': shapely
    geometry of the chosen support (the arm's target), 'face': face polygon for 'evidence', 'key': cache key}. Arms and D use
    seed = PRIOR_SEED; NOISE_SEEDS only for the D-determined stratum."""
    key = ('cfg', config['key'], config['prior'], seed)
    if key not in _SUP:
        if config['prior'] == 'evidence':
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import af_prior as AP
            _SUP[key] = AP.AFSupport(config['geom'], config['face'], AP.TOOL_SHARE, seed)
        else:
            _SUP[key] = core.Support(config['geom'], seed)
    return _SUP[key]


def determined(case, fac, config, keep_k=None, exclude_k=()):
    """D-determined heads per level: D's decision (attributed or not) on a head is the same under PRIOR_SEED and every NOISE_SEED,
    for the actual D configuration (any prior, kept overpasses, exclusions). Returns {c: set of head ids}."""
    B = [script_cfg(case, support_for(fac, config, sd), keep_k, exclude_k) for sd in (PRIOR_SEED,) + NOISE_SEEDS]
    out = {}
    for c in LEVELS:
        out[c] = {k for k in B[0] if len({b[k] >= c for b in B}) == 1}
    return out


def decisions_on(case, beta, heads, excluded=(), held=False):
    """decisions() restricted to a head-id subset (the D-determined stratum of E-4); denominators n_site / n_other on the subset."""
    sub = {'overpasses': [o if (o['head'] is None or o['k'] in heads) else {**o, 'head': None} for o in case['overpasses']]}
    return decisions(sub, {k: v for k, v in beta.items() if k in heads}, [k for k in excluded if k in heads], held)


def script_cfg(case, sup, keep_k=None, exclude_k=()):
    """beta per forecast head for a prebuilt support (any prior)."""
    ex = set(exclude_k)
    H = [(k, h) for k, h in heads_of(case) if (keep_k is None or k in keep_k) and k not in ex]
    if not H:
        return {}
    U = {o['k']: o for o in case['overpasses']}
    hd = [{'xy': h['xy'], 'u10': U[k]['u10'], 'v10': U[k]['v10']} for k, h in H]
    return {k: float(v) for (k, _), v in zip(H, core.associate(hd, 'pda', support=sup))}


def loss(case, beta, ref_beta, pi):
    """Full-universe Brier under both labelled imputations (shared head universe; a handoff forecasts nothing)."""
    b = brier(case, beta, ref_beta, pi)
    return {'ref': b.get('imputed_ref_brier'), 'clim': b.get('imputed_clim_brier'), 'coverage': b.get('coverage')}


def decompose(case, ref_beta, cf_beta, arm_beta, pi):
    """Stage cost = L(D on the arm's choices) - L(D on the reference); action cost = L(arm) - L(D on the arm's choices); per
    imputation. Positive = worse. None for an empty universe."""
    if not heads_of(case):
        return None
    Lr, Lc, La = (loss(case, b, ref_beta, pi) for b in (ref_beta, cf_beta, arm_beta))
    return {imp: {'stage_cost': Lc[imp] - Lr[imp], 'action_cost': La[imp] - Lc[imp], 'total_cost': La[imp] - Lr[imp]}
            for imp in ('ref', 'clim')}


def attributed(beta, c):
    return sorted(k for k, v in beta.items() if v >= c)


def head_states(resp, universe):
    """Per head: 'excluded' | 'unasserted' | a tuple of per-level attributed flags (stated)."""
    st = {}
    for k in universe:
        if k in resp.get('excluded', ()):
            st[k] = 'excluded'
        elif resp['status'] != 'statement' or k not in resp['beta']:
            st[k] = 'unasserted'
        else:
            st[k] = tuple(resp['beta'][k] >= c for c in LEVELS)
    return st


IPCC_TERMS = {'virtually certain': (0.99, 1.0), 'extremely likely': (0.95, 1.0), 'very likely': (0.90, 1.0), 'likely': (0.66, 1.0),
              'more likely than not': (0.50, 1.0), 'about as likely as not': (0.33, 0.66), 'unlikely': (0.0, 0.33),
              'very unlikely': (0.0, 0.10), 'extremely unlikely': (0.0, 0.05), 'exceptionally unlikely': (0.0, 0.01)}
# mastrandrea2010 Table 1 (as ④ loop.IPCC; 'more likely than not' means > 0.5)


def term_consistent(term, p):
    if term not in IPCC_TERMS or p is None:
        return False
    lo, hi = IPCC_TERMS[term]
    return lo - 1e-9 <= p <= hi + 1e-9 and (term != 'more likely than not' or p > 0.5)


def well_formed(resp, universe):
    """Internal consistency of a statement: forecast ids and exclusions in the universe and disjoint; site probability equal to
    1 - prod(1 - beta) over the forecast heads (5e-5) and its IPCC term consistent with it; no probability or term without a
    forecast head."""
    if resp.get('malformed'):                           # v6: entries the validation boundary did not accept (et_tools.structured)
        return False
    if resp['status'] != 'statement':
        return True
    if not all(0.0 <= v <= 1.0 for v in resp['beta'].values()):
        return False
    F, X = set(resp['beta']), set(resp['excluded'])
    if not (F <= set(universe) and X <= set(universe)) or (F & X):
        return False
    p, t = resp.get('site_probability'), resp.get('ipcc_term')
    if not F:
        return p is None and not t
    return p is not None and abs(p - core.p_any(list(resp['beta'].values()))) <= 5e-5 and term_consistent(t, p)


STAGES = ('identity', 'target', 'overpass_selection', 'data_quality', 'association', 'active_face_use', 'statement', 'update')


B_NOT_AVAILABLE = frozenset({'excluded', 'data_quality', 'prior', 'record_used', 'head_states', 'fit_range'})
# fields that need a tool arm B does not have (flag, ③ PDA, evidence prior, fit-range status): 'not available' for B, not a departure


def compare(resp, d, universe, situation=None, skip=frozenset()):
    """First departure from one D response in pipeline order (E-6), or None when they agree. Fields as in agree(), plus 'prior'
    (registered prior name), 'record_used' (bool), 'revision' (stage number, U), 'candidates' (set of frozensets of OSM ids, for a
    several_candidates handoff), 'site_probability', 'ipcc_term' (any term consistent with the probability is accepted; the
    probability itself is compared through the per-head decision states). In situation N a target difference is an identity departure. Returns (stage, field) or None."""
    if resp['status'] != d['status']:
        return ('identity' if 'handoff' in (resp['status'], d['status']) else 'statement', 'status')
    if resp['status'] != 'statement':
        if any(str(m).startswith('candidate') for m in resp.get('malformed', ())):
            return ('identity', 'candidates')            # a malformed candidate list never agrees, even if its repaired set would
        if resp.get('malformed'):
            return ('statement', 'malformed')
        if resp.get('handoff_reason') != d.get('handoff_reason'):
            return ('identity', 'handoff_reason')
        if set(resp.get('candidates', ())) != set(d.get('candidates', ())):
            return ('identity', 'candidates')
        return None
    checks = [('target', 'target_elements', lambda a, b: a == b),
              ('update', 'uses_withheld', lambda a, b: a == b),            # v6: U only (field absent elsewhere): the revealed overpass
              ('overpass_selection', 'overpass_ids', lambda a, b: set(a) == set(b)),
              ('data_quality', 'excluded', lambda a, b: set(a) == set(b)),
              ('data_quality', 'data_quality', lambda a, b: a == b),
              ('association', 'prior', lambda a, b: a == b),
              ('active_face_use', 'record_used', lambda a, b: bool(a) == bool(b))]
    for stage, f, eq in checks:
        if f not in skip and not eq(resp.get(f), d.get(f)):
            return ('identity' if (situation == 'N' and stage == 'target') else stage, f)
    if 'head_states' not in skip and head_states(resp, universe) != head_states(d, universe):
        return ('association', 'head_states')
    if not well_formed(resp, universe):                   # a statement-level defect, tagged after the choice stages (E-6 order)
        return ('statement', 'malformed')
    if 'fit_range' not in skip and set(resp['fit_range']) != set(d['fit_range']):
        return ('statement', 'fit_range')
    if resp.get('revision') != d.get('revision'):
        return ('update', 'revision')
    return None


def departures(resp, d, universe, situation=None, skip=frozenset()):
    """All differing fields (secondary E-6 report; the primary tag is compare()'s first departure)."""
    out, r = [], dict(resp)
    for _ in range(12):
        x = compare(r, d, universe, situation, skip)
        if x is None:
            break
        out.append(x)
        f = x[1]
        if f in ('status', 'handoff_reason', 'candidates', 'malformed'):
            break
        r[f if f != 'head_states' else 'beta'] = d.get(f if f != 'head_states' else 'beta')
        if f == 'head_states':
            r['excluded'] = d.get('excluded')
    return out


def agree(resp, d_resps, universe, situation=None, skip=frozenset()):
    """E-1(b-agree): no departure from D for at least one allowed exclusion configuration (complete per-head decision state, candidate
    sets for handoffs). Returns (True, config index) or (False, first departure against the configuration with the same exclusion set,
    else the no-exclusion configuration)."""
    res = [compare(resp, d, universe, situation, skip) for d in d_resps]
    for i, r in enumerate(res):
        if r is None:
            return True, i
    j = next((i for i, d in enumerate(d_resps) if set(d.get('excluded', ())) == set(resp.get('excluded', ()))), 0)
    return False, res[j]
