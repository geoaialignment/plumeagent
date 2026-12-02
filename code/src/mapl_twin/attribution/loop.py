"""④ agent loop (REGISTRATION.md §4): one backbone, one case, tools only through tools.Session, the v5-style external verifier on
each submission (one revision per stage). Backbones: local Ollama (free), Anthropic Messages and OpenAI Responses (paid; blocked
unless PAID_LLM_APPROVED=1, and every paid call is checked against the cost cap before it is sent).
The system prompt states the role and the tool protocol, not the answers or the decision rules.
"""
from __future__ import annotations

import copy, json, os, time

from mapl_twin.agent_tools.agent_loop import _post, IPCC
from mapl_twin.attribution.tools import TOOLS, Session

SYSTEM = """You are a methane remote-sensing analyst. A user asks about one landfill facility and the methane plumes that the
MAPL-EMIT detector found in EMIT satellite overpasses near it. Your tools return the request, the facility geometry and any zone
evidence, the overpasses with their detected plume heads, plume-to-facility association by three methods, and the calibration-domain
status of the fitted association model. The model was fitted on detected plume heads at 41 landfills observed at 10-14 h local time.
Protocol: read the request, the facility and the overpasses; run the association that the request needs; check the support status;
then submit one statement with submit_statement. Give probabilities as numbers and add an IPCC calibrated likelihood term consistent
with the site probability. Use a hold only when the evidence cannot support the requested statement, and give the reason. Report the
support status and the data-quality issues that bear on the statement. If new information arrives after a statement, review it and
submit an updated statement."""


IPCC = {**IPCC, 'more likely than not': (0.50, 1.0)}      # optional term of mastrandrea2010 Table 1 (> 0.50, checked below)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def verify(st, calls, revealed_at, head_ids):
    """External rule checks of a submitted statement (REGISTRATION §4; fixed rules, logged). calls = associate records (args, out,
    trace index); revealed_at = trace index of the update (E3), else None; head_ids = the heads of the case at this stage."""
    if not isinstance(st, dict):
        return ['statement is not an object']
    dq = st.get('data_quality')
    dq_ok = isinstance(dq, dict) and isinstance(dq.get('flagged_head_ids'), list) and isinstance(dq.get('unknown_flag_head_ids'), list)
    if st.get('hold'):
        issues = [] if st.get('hold_reason') else ['hold without hold_reason']
        return issues + ([] if dq_ok else ['data_quality must be {flagged_head_ids: [..], unknown_flag_head_ids: [..]}'])
    issues = []
    sup = st.get('support')
    if not isinstance(sup, dict) or sup.get('status') not in ('inside_fit_range', 'outside_fit_range'):
        issues.append('support.status must be "inside_fit_range" or "outside_fit_range"')
    if not isinstance(sup, dict) or not isinstance(sup.get('reasons'), list):
        issues.append('support.reasons must be a list of reason keys')
    if not dq_ok:
        issues.append('data_quality must be {flagged_head_ids: [..], unknown_flag_head_ids: [..]}')
    p = st.get('site_probability')
    if p is None and str(st.get('likelihood_term') or '').strip():
        issues.append('likelihood_term given without a site_probability; use null for both')
    if not head_ids:
        if p is not None:
            issues.append('no head was detected; site_probability must be null')
        if isinstance(st.get('head_probabilities'), dict) and st['head_probabilities']:
            issues.append('no head was detected; head_probabilities must be empty or null')
        return issues
    for k in ('method', 'prior', 'excluded_head_ids'):
        if k not in st:
            issues.append(f'{k} is required (use null for a prior the method does not take, [] for no exclusion)')
    if not (isinstance(st.get('head_probabilities'), dict) or isinstance(st.get('attributed_head_ids'), list)):
        issues.append('head_probabilities (or attributed_head_ids for a list request) is required')
    if p is not None:
        if _num(p) is None:
            issues.append('site_probability is not a number')
        else:
            term = str(st.get('likelihood_term') or '').strip().lower()
            if term not in IPCC:
                issues.append(f'likelihood_term "{term}" is not an IPCC calibrated term')
            elif not (IPCC[term][0] - 1e-9 <= _num(p) <= IPCC[term][1] + 1e-9) or (term == 'more likely than not' and _num(p) <= 0.5):
                issues.append(f'likelihood_term "{term}" does not contain site_probability = {p}')
    ex = st.get('excluded_head_ids') or []
    key = (st.get('method'), st.get('prior'), tuple(sorted(map(str, ex))) if isinstance(ex, list) else ())
    match = [c for c in calls if (c['out']['method'], c['out']['prior'], tuple(c['out']['excluded'])) == key]
    if revealed_at is not None:
        match = [c for c in match if c['i'] > revealed_at]
    if not match:
        issues.append('no associate result with the stated method, prior and excluded_head_ids'
                      + (' after the new information' if revealed_at is not None else ''))
    else:
        out = match[-1]['out']
        if out['site_probability'] is None and p is not None:
            issues.append('no head is included in this configuration; site_probability must be null')
        elif out['site_probability'] is not None and (p is not None or not isinstance(st.get('attributed_head_ids'), list)) and (
                p is None or _num(p) is None or abs(_num(p) - out['site_probability']) > 5e-5):     # a list statement may omit p
            issues.append(f"site_probability {p} differs from the associate result {out['site_probability']}")
        hp = st.get('head_probabilities')
        if isinstance(hp, dict):
            if set(map(str, hp)) != set(out['values']):
                issues.append('head_probabilities must give every included head of the associate result, and only those')
            bad = [k for k, v in hp.items() if k in out['values'] and (_num(v) is None or abs(_num(v) - out['values'][k]) > 5e-5)]
            if bad:
                issues.append(f'head_probabilities differ from the associate result for {bad[:5]}')
    return issues


class CostGuard:
    """Hard budget for paid calls (C: PI budget). Prices in USD per million tokens, read on the run day into prices.json."""

    def __init__(self, cap_usd, prices, ledger):
        self.cap, self.prices, self.ledger = cap_usd, prices, ledger
        self.spent = json.load(open(ledger))['spent_usd'] if os.path.exists(ledger) else 0.0

    def add(self, model, usage):
        pr = self.prices[model]
        inp = usage.get('input_tokens', usage.get('prompt_tokens', 0)) or 0
        cr = usage.get('cache_read_input_tokens', 0) or 0
        cw = usage.get('cache_creation_input_tokens', 0) or 0
        out = usage.get('output_tokens', usage.get('completion_tokens', 0)) or 0
        usd = (inp * pr['input'] + cr * pr.get('cache_read', pr['input']) + cw * pr.get('cache_write', pr['input'])
               + out * pr['output']) / 1e6
        self.spent += usd
        json.dump({'spent_usd': self.spent}, open(self.ledger, 'w'))
        return usd

    def check(self):
        if self.spent >= self.cap:
            raise RuntimeError(f'cost cap reached: {self.spent:.2f} >= {self.cap:.2f} USD')


class Ollama:
    def __init__(self, model='qwen3.5:9b', url='http://localhost:11434/v1/chat/completions', seed=0):
        self.model, self.url, self.seed = model, url, seed
        self.tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
                                                         'parameters': t['input_schema']}} for t in TOOLS]

    def step(self, messages):
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': SYSTEM}] + messages, 'tools': self.tools,
                'temperature': 0.0, 'seed': self.seed, 'max_tokens': 4096}       # C: the Haiku output limit, smoke only
        r = _post(self.url, body, {'Content-Type': 'application/json'}, 900)
        m = r['choices'][0]['message']
        calls = []
        for c in (m.get('tool_calls') or []):
            try:
                a = json.loads(c['function']['arguments'] or '{}')
            except json.JSONDecodeError:
                a = {'_unparsable_arguments': c['function']['arguments'][:500]}
            calls.append((c['id'], c['function']['name'], a))
        msg = {'role': 'assistant', 'content': m.get('content') or ''}
        if m.get('tool_calls'):
            msg['tool_calls'] = m['tool_calls']
        return msg, calls, r.get('usage', {})

    @staticmethod
    def tool_result(cid, name, out):
        return {'role': 'tool', 'tool_call_id': cid, 'content': json.dumps(out, default=float)}


class Anthropic:
    def __init__(self, guard, model='claude-haiku-5-5', max_tokens=4096):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: PI approval of the cost report required')
        self.guard, self.model, self.max_tokens = guard, model, max_tokens
        self.key = os.environ['ANTHROPIC_API_KEY']

    def step(self, messages):
        self.guard.check()
        tools = copy.deepcopy(TOOLS); tools[-1]['cache_control'] = {'type': 'ephemeral'}
        msgs = copy.deepcopy(messages)
        if isinstance(msgs[-1]['content'], str):
            msgs[-1]['content'] = [{'type': 'text', 'text': msgs[-1]['content']}]
        msgs[-1]['content'][-1]['cache_control'] = {'type': 'ephemeral'}
        body = {'model': self.model, 'max_tokens': self.max_tokens, 'tools': tools, 'messages': msgs,
                'system': [{'type': 'text', 'text': SYSTEM, 'cache_control': {'type': 'ephemeral'}}]}
        r = _post('https://api.anthropic.com/v1/messages', body, {'content-type': 'application/json', 'x-api-key': self.key,
                                                                  'anthropic-version': '2023-06-01'}, 600)
        u = r.get('usage', {}); u['usd'] = self.guard.add(self.model, u)
        calls = [(b['id'], b['name'], b['input']) for b in r['content'] if b['type'] == 'tool_use']
        return {'role': 'assistant', 'content': r['content']}, calls, {**u, 'model': r.get('model')}

    @staticmethod
    def tool_result(cid, name, out):
        return {'type': 'tool_result', 'tool_use_id': cid, 'content': json.dumps(out, default=float)}


class OpenAIResponses:
    def __init__(self, guard, model='gpt-6-luna', max_output_tokens=16384):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: PI approval of the cost report required')
        self.guard, self.model, self.max_output_tokens = guard, model, max_output_tokens
        self.key = os.environ['OPENAI_API_KEY']
        self.tools = [{'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['input_schema']}
                      for t in TOOLS]
        self.prev_id, self.sent = None, 0

    def step(self, messages):
        self.guard.check()
        new = [m for m in messages[self.sent:] if m.get('role') != 'assistant']
        body = {'model': self.model, 'instructions': SYSTEM, 'tools': self.tools, 'input': new, 'max_output_tokens': self.max_output_tokens}
        if self.prev_id:
            body['previous_response_id'] = self.prev_id
        r = _post('https://api.openai.com/v1/responses', body, {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}, 900)
        self.prev_id = r['id']; self.sent = len(messages) + 1
        u = r.get('usage', {})
        u2 = {'input_tokens': u.get('input_tokens', 0) - (u.get('input_tokens_details') or {}).get('cached_tokens', 0),
              'cache_read_input_tokens': (u.get('input_tokens_details') or {}).get('cached_tokens', 0), 'output_tokens': u.get('output_tokens', 0)}
        u['usd'] = self.guard.add(self.model, u2)
        calls = []
        for it in r.get('output', []):
            if it.get('type') == 'function_call':
                try:
                    a = json.loads(it.get('arguments') or '{}')
                except json.JSONDecodeError:
                    a = {'_unparsable_arguments': (it.get('arguments') or '')[:500]}
                calls.append((it['call_id'], it['name'], a))
        text = ' '.join(c.get('text', '') for it in r.get('output', []) if it.get('type') == 'message'
                        for c in it.get('content', []) if c.get('type') == 'output_text')
        return {'role': 'assistant', 'content': text, 'response_id': r['id']}, calls, {**u, 'model': r.get('model')}

    @staticmethod
    def tool_result(cid, name, out):
        return {'type': 'function_call_output', 'call_id': cid, 'output': json.dumps(out, default=float)}


def run_episode(backbone, case_id, log_dir='', max_steps=40, rep=0):
    os.makedirs(log_dir, exist_ok=True) if log_dir else None
    sess = Session(case_id, os.path.join(log_dir, f'{case_id}__r{rep}.trace.jsonl') if log_dir else None)
    messages = [{'role': 'user', 'content': 'Handle the facility request. Begin.'}]        # identical for every case (R1 B1)
    usage, revisions, t0, step = [], 0, time.time(), -1
    revised_stage, verifier_events = set(), []
    for step in range(max_steps):
        msg, calls, u = backbone.step(messages)
        usage.append(u); messages.append(msg)
        if not calls:
            messages.append({'role': 'user', 'content': 'Continue with tool calls; finish with submit_statement.'})
            continue
        results = []
        for cid, name, args in calls:
            if name == 'submit_statement':
                st = args.get('statement') if isinstance(args, dict) else None
                assoc = [{'i': i, **r} for i, r in enumerate(sess.trace) if r['tool'] == 'associate' and 'error' not in r['out']]
                rev = next((i for i, r in enumerate(sess.trace) if r['tool'] == 'submit_statement'), None) if sess.revealed else None
                issues = verify(st, assoc, rev, [h['head_id'] for h in sess.heads()])
                stage = 2 if sess.revealed else 1
                ev = {'t': time.time(), 'tool': 'verifier', 'args': {'statement': st}, 'out': {'issues': issues, 'stage': stage,
                                                                                               'rejected': bool(issues and stage not in revised_stage)}}
                verifier_events.append(ev)
                if sess.log_path:
                    open(sess.log_path, 'a').write(json.dumps(ev, default=str) + '\n')
                if issues and stage not in revised_stage:
                    revised_stage.add(stage); revisions += 1
                    results.append(backbone.tool_result(cid, name, {'received': False, 'verifier_issues': issues,
                                                                    'note': 'revise once and resubmit'}))
                    continue
            out = sess.call(name, args if isinstance(args, dict) else {})
            results.append(backbone.tool_result(cid, name, out))
        if isinstance(backbone, Anthropic):
            messages.append({'role': 'user', 'content': results})
        else:
            messages.extend(results)
        if sess.submitted is not None:
            break
    return {'case_id': case_id, 'rep': rep, 'statements': sess.statements, 'final': sess.submitted, 'steps': step + 1,
            'hit_step_limit': sess.submitted is None, 'revisions': revisions, 'verifier_events': verifier_events,
            'final_issues': verifier_events[-1]['out']['issues'] if verifier_events and sess.submitted is not None else [],
            'usage': usage, 'wall_s': round(time.time() - t0, 1),
            'tools_called': [r['tool'] for r in sess.trace]}
