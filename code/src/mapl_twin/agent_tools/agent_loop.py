"""Domain agent loop (AS-1): one model, one case, tool calls only through api.Session; external verifier on submission.

Roles (validation_route v2.1 §2): Planner (record_plan before data/model tools, enforced by the Session), Executor (tool calls),
Verifier (external rule checks of the submitted statement — numeric faithfulness to the last estimate, IPCC term-probability
consistency (Mastrandrea et al. 2010 Table 1), required fields; one revision allowed), Case memory (get_memo), Reporter (statement).
Backbones: local Ollama (OpenAI-compatible chat API, zero cost), Anthropic Messages API and OpenAI Chat Completions API (paid; only
after the cost report). v5 (2026-10-16): API prompt caching is enabled for the paid backbones. Caching is a billing feature: the model
receives the same system prompt, tool cards and messages, and only the price of re-sent prefix tokens changes.
The system prompt is fixed and released with the study; it states the domain role and the tool protocol, not answers.
"""
from __future__ import annotations

import copy
import json
import os
import time
import urllib.error
import urllib.request

from mapl_twin.agent_tools.api import TOOLS, Session

SYSTEM = """You are a methane remote-sensing analyst assessing one facility from EMIT satellite overpasses.
Your tools run the MAPL-EMIT plume detector on scenes, MicroHH large-eddy simulations of plumes, and a Bayesian facility estimator.
The standard response library was simulated for typical convective conditions (z_i = 1200 m; point source and a 275 m area source;
five winds 0.86-6.96 m/s with heat flux tied to wind). A case-specific simulation costs about 1 core-hour of LES plus injections; use
it when the case's conditions make the library response doubtful for the decision, not by default.
Protocol: first record a plan (record_plan). Then gather evidence, run the models you judge necessary, call estimate, and submit one
statement with submit_statement. State probabilities with an IPCC calibrated likelihood term consistent with the number. Use a hold
only when the evidence cannot support the requested statement, and give the reason. List caveats that bear on the decision."""

IPCC = {'virtually certain': (0.99, 1.0), 'extremely likely': (0.95, 1.0), 'very likely': (0.90, 1.0), 'likely': (0.66, 1.0),
        'about as likely as not': (0.33, 0.66), 'unlikely': (0.0, 0.33), 'very unlikely': (0.0, 0.10), 'extremely unlikely': (0.0, 0.05),
        'exceptionally unlikely': (0.0, 0.01)}


def verify(statement: dict, last_estimate: dict | None) -> list[str]:
    issues = []
    if statement.get('hold'):
        if not statement.get('hold_reason'):
            issues.append('hold without hold_reason')
        return issues
    p = statement.get('p_exceed')
    if p is None:
        issues.append('p_exceed missing')
    term = str(statement.get('likelihood_term') or '').strip().lower()
    if term not in IPCC:
        issues.append(f'likelihood_term "{term}" is not an IPCC calibrated term')
    elif p is not None and not (IPCC[term][0] - 1e-9 <= p <= IPCC[term][1] + 1e-9):
        issues.append(f'likelihood_term "{term}" does not contain p_exceed = {p}')
    if last_estimate and 'Q1_p_exceed' in last_estimate and p is not None and abs(p - last_estimate['Q1_p_exceed']) > 0.005:
        issues.append(f"p_exceed {p} differs from the last estimate {last_estimate['Q1_p_exceed']:.3f}")
    if last_estimate and 'Q2_median_kg_h' in last_estimate and statement.get('median_kg_h') is not None:
        if abs(statement['median_kg_h'] / last_estimate['Q2_median_kg_h'] - 1) > 0.01:
            issues.append('median_kg_h differs from the last estimate')
    if last_estimate and statement.get('interval_kg_h') and 'Q2_q05_q95' in last_estimate:
        if any(abs(a / b - 1) > 0.01 for a, b in zip(statement['interval_kg_h'], last_estimate['Q2_q05_q95'])):
            issues.append('interval_kg_h differs from the last estimate')
    if last_estimate and statement.get('ub90_class') and statement['ub90_class'] != last_estimate.get('Q3_class'):
        issues.append('ub90_class differs from the last estimate')
    if last_estimate and statement.get('evidence') and isinstance(statement['evidence'], dict):
        if statement['evidence'] != last_estimate.get('response_used'):
            issues.append('evidence map differs from the response models used in the last estimate')
    return issues


# ---- backbones ------------------------------------------------------------------------------------------------------------------
def _post(url, body, headers, timeout, tries=6):
    """POST with retries on transient HTTP errors (429, 5xx, timeouts); other errors are raised to the harness."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529) or k == tries - 1:
                raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}')
        except (urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise
        time.sleep(min(120, 10 * 2 ** k))


class Ollama:
    def __init__(self, model='qwen3.5:9b', url='http://localhost:11434/v1/chat/completions', temperature=0.0, seed=0):
        self.model, self.url, self.temperature, self.seed = model, url, temperature, seed
        self.tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
                                                         'parameters': t['input_schema']}} for t in TOOLS]

    def step(self, messages):
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': SYSTEM}] + messages, 'tools': self.tools,
                'temperature': self.temperature, 'seed': self.seed}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        r = json.load(urllib.request.urlopen(req, timeout=1800))
        m = r['choices'][0]['message']
        calls = [(c['id'], c['function']['name'], json.loads(c['function']['arguments'] or '{}')) for c in (m.get('tool_calls') or [])]
        return m, calls, r.get('usage', {})

    @staticmethod
    def tool_result(call_id, name, out):
        return {'role': 'tool', 'tool_call_id': call_id, 'content': json.dumps(out, default=float)}


class Anthropic:
    """Paid backbone. Instantiation requires PAID_LLM_APPROVED=1 (set only after the PI approves the cost report)."""

    def __init__(self, model='claude-haiku-5-5', max_tokens=4096, temperature=0.0):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: cost report and PI approval required (feedback-llm-cost-stop-and-report)')
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.key = os.environ['ANTHROPIC_API_KEY']

    def step(self, messages):
        # Haiku 5.5 rejects the temperature parameter (API: "deprecated for this model"); sampling uses the model default and
        # run-to-run variability is measured by the k = 3 repeats
        # prompt caching (v5): breakpoints on the last tool card, the system prompt and the newest message block; content unchanged
        tools = copy.deepcopy(TOOLS); tools[-1]['cache_control'] = {'type': 'ephemeral'}
        msgs = copy.deepcopy(messages)
        last = msgs[-1]
        if isinstance(last['content'], str):
            last['content'] = [{'type': 'text', 'text': last['content']}]
        last['content'][-1]['cache_control'] = {'type': 'ephemeral'}
        body = {'model': self.model, 'max_tokens': self.max_tokens, 'tools': tools, 'messages': msgs,
                'system': [{'type': 'text', 'text': SYSTEM, 'cache_control': {'type': 'ephemeral'}}]}
        r = _post('https://api.anthropic.com/v1/messages', body, {'content-type': 'application/json', 'x-api-key': self.key,
                                                                  'anthropic-version': '2023-06-01'}, 600)
        calls = [(b['id'], b['name'], b['input']) for b in r['content'] if b['type'] == 'tool_use']
        return {'role': 'assistant', 'content': r['content']}, calls, {**r.get('usage', {}), 'model': r.get('model')}

    @staticmethod
    def tool_result(call_id, name, out):
        return {'type': 'tool_result', 'tool_use_id': call_id, 'content': json.dumps(out, default=float)}


class OpenAIChat:
    """Paid backbone (OpenAI Chat Completions; v5 second backbone gpt-6-luna). Same system prompt, tool cards and loop as the other
    backbones; provider-default sampling and reasoning settings (as for Haiku 5.5). Prompt caching is automatic on this API."""

    def __init__(self, model='gpt-6-luna', max_completion_tokens=16384):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: cost report and PI approval required (feedback-llm-cost-stop-and-report)')
        self.model, self.max_completion_tokens = model, max_completion_tokens
        self.key = os.environ['OPENAI_API_KEY']
        self.tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
                                                         'parameters': t['input_schema']}} for t in TOOLS]

    def step(self, messages):
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': SYSTEM}] + messages, 'tools': self.tools,
                'max_completion_tokens': self.max_completion_tokens}
        r = _post('https://api.openai.com/v1/chat/completions', body,
                  {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}, 900)
        m = r['choices'][0]['message']
        calls = []
        for c in (m.get('tool_calls') or []):
            try:
                a = json.loads(c['function']['arguments'] or '{}')
            except json.JSONDecodeError:
                a = {'_unparsable_arguments': c['function']['arguments'][:500]}
            calls.append((c['id'], c['function']['name'], a))
        msg = {'role': 'assistant', 'content': m.get('content')}
        if m.get('tool_calls'):
            msg['tool_calls'] = m['tool_calls']
        return msg, calls, r.get('usage', {})

    @staticmethod
    def tool_result(call_id, name, out):
        return {'role': 'tool', 'tool_call_id': call_id, 'content': json.dumps(out, default=float)}


class OpenAIResponses:
    """Paid backbone (OpenAI Responses API; v5 second backbone gpt-6-luna). The Chat Completions API rejects function tools with the
    model's default reasoning, and the Responses API is the provider's interface for reasoning models with tools. Same system prompt
    (as instructions on every call), tool cards and loop as the other backbones; provider-default sampling and reasoning effort.
    The conversation state, including the model's reasoning items, is kept server-side and chained by previous_response_id; each call
    sends only the items added since the previous call. Prompt caching is automatic on this API."""

    def __init__(self, model='gpt-6-luna', max_output_tokens=16384):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: cost report and PI approval required (feedback-llm-cost-stop-and-report)')
        self.model, self.max_output_tokens = model, max_output_tokens
        self.key = os.environ['OPENAI_API_KEY']
        self.tools = [{'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['input_schema']}
                      for t in TOOLS]
        self.prev_id, self.sent = None, 0

    def step(self, messages):
        new = [m for m in messages[self.sent:] if m.get('role') != 'assistant']
        body = {'model': self.model, 'instructions': SYSTEM, 'tools': self.tools, 'input': new,
                'max_output_tokens': self.max_output_tokens}
        if self.prev_id:
            body['previous_response_id'] = self.prev_id
        r = _post('https://api.openai.com/v1/responses', body,
                  {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}, 900)
        self.prev_id = r['id']
        self.sent = len(messages) + 1          # run_episode appends the assistant placeholder returned below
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
        return {'role': 'assistant', 'content': text, 'response_id': r['id']}, calls, {**r.get('usage', {}), 'model': r.get('model')}

    @staticmethod
    def tool_result(call_id, name, out):
        return {'type': 'function_call_output', 'call_id': call_id, 'output': json.dumps(out, default=float)}


def run_episode(backbone, case_id: str, arm: str = 'A', disabled=(), log_dir: str = '', max_steps: int = 40) -> dict:
    os.makedirs(log_dir, exist_ok=True) if log_dir else None
    sess = Session(case_id, arm, disabled, os.path.join(log_dir, f'{case_id}__{arm}.trace.jsonl') if log_dir else None)
    messages = [{'role': 'user', 'content': f'Assess facility case {case_id}. Begin.'}]
    usage, revised, t0 = [], False, time.time()
    for step in range(max_steps):
        msg, calls, u = backbone.step(messages)
        usage.append(u)
        messages.append(msg)
        if not calls:
            messages.append({'role': 'user', 'content': 'Continue with tool calls; finish with submit_statement.'})
            continue
        results = []
        for cid, name, args in calls:
            args = {**args, 'case_id': case_id} if 'case_id' in [p for t in TOOLS if t['name'] == name
                                                                  for p in t['input_schema']['properties']] else args
            # schema validation as an MCP server would do it: an object-typed argument sent as a string is returned to the agent as
            # a tool error so it can correct the call (tool errors are returned, never raised; night run 10-14)
            props = next((t['input_schema']['properties'] for t in TOOLS if t['name'] == name), {})
            bad = [k for k, v in args.items() if props.get(k, {}).get('type') == 'object' and not isinstance(v, dict)]
            if bad:
                out = {'error': f'schema violation: argument(s) {bad} must be JSON objects, not {type(args[bad[0]]).__name__}'}
                sess.trace.append({'t': time.time(), 'tool': name, 'args': {k: (v if k not in bad else str(v)[:500]) for k, v in args.items()},
                                   'out': out, 'seconds': 0.0})
                if sess.log_path:
                    open(sess.log_path, 'a').write(json.dumps(sess.trace[-1], default=str) + '\n')
                results.append(backbone.tool_result(cid, name, out))
                continue
            out = sess.call(name, args)
            if name == 'submit_statement' and 'error' not in out:
                last = next((r['out'] for r in reversed(sess.trace) if r['tool'] == 'estimate' and 'error' not in r['out']), None)
                issues = verify(args.get('statement', {}), last)
                if issues and not revised:
                    revised, sess.submitted = True, None
                    out = {'received': False, 'verifier_issues': issues, 'note': 'revise once and resubmit'}
            results.append(backbone.tool_result(cid, name, out))
        if isinstance(backbone, Anthropic):
            messages.append({'role': 'user', 'content': results})
        else:
            messages.extend(results)
        if sess.submitted is not None:
            break
    return {'case_id': case_id, 'arm': arm, 'statement': sess.submitted, 'steps': step + 1, 'usage': usage,
            'wall_s': round(time.time() - t0, 1), 'n_tool_calls': len(sess.trace)}
