"""E-target agent loop (DESIGN_DRAFT.md v7.1 §5; REGISTRATION.md §4): one backbone, one case, tools only through et_tools.Session, the
external verifier on each submission (C: full; B: format), one revision per stage (④ setting). Backbones: local Ollama (free, smoke
only), Anthropic Messages and OpenAI Responses (paid; blocked unless PAID_LLM_APPROVED=1). The system prompt states the role and the
tool protocol, not the answers or the decision rules (④ convention); the registered rules are on the tool cards.

REG1 fixes (reviews REVIEW_REG1.md, REVIEW_CODEX_REG1.md):
- Turn boundary: once a call in a model response delivers the update notice (U), the later calls of that same response are not
  executed (each gets a "not executed" result), so a revision always comes from a model turn that has seen the notice.
- The verifier never raises (a statement it cannot read is returned as a verifier issue).
- Journal: every model step (raw response, usage, calls, results) is appended to <episode>.journal.jsonl before the next call; the
  episode record carries the full message list.
- Cost (REG1R2): TieredCostGuard admits every HTTP attempt separately with a request-specific upper bound, persists the open
  reservations before sending, and settles each by the measured cost, the bound (ambiguous outcome) or 0 (certainly not processed).
"""
import copy, json, math, os, socket, sys, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))
import et_tools as T                                         # noqa: E402

RETRY_CODES = (408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529)   # ④ agent_loop._post


class TieredCostGuard:
    """Hard budget for paid calls (REG1R2: per-attempt admission with a request-specific bound, persisted reservations).
    Prices in USD per million tokens (prices.json, read on the run day), with the provider's long-context tier: a call whose prompt
    (input + cache read + cache write) exceeds prices[model]['long_threshold'] is billed at prices[model]['long'].
    - Every HTTP attempt is admitted separately with bound(model, prompt_bytes, max_output): prompt tokens are bounded by the bytes
      of everything the provider holds for the request plus MARGIN_TOKENS (C: a BPE token covers at least one byte; the margin
      covers the provider's own tool and system framing), priced at the dearest input rate of either tier, plus the maximum output
      at the dearest output rate. Admission requires spent + open reservations + bound <= cap.
    - Reservations are written to the ledger (atomically) before the request is sent; settle replaces a reservation by the
      measured cost, by the bound when the outcome is ambiguous (the request may have been processed), or by 0 when the provider
      certainly did not process it (HTTP error response, connection refused, name resolution failure).
    - A guard built on a ledger with open reservations (a killed process) charges each at its bound before admitting anything."""
    MARGIN_TOKENS = 4000

    def __init__(self, cap_usd, prices, ledger):
        self.cap, self.prices, self.ledger = cap_usd, prices, ledger
        self.lock = threading.Lock()
        d = json.load(open(ledger)) if os.path.exists(ledger) else {}
        self.spent, self.calls, self.ambiguous = d.get('spent_usd', 0.0), d.get('calls', 0), d.get('ambiguous_attempts', 0)
        self.recovered = d.get('recovered_open_reservations', 0)
        self.open = {}
        stale = d.get('open', {})
        if stale:
            self.spent += sum(stale.values()); self.recovered += len(stale); self._write()
        self.n = 0

    @property
    def reserved(self):
        return sum(self.open.values())

    def cost(self, model, usage):
        pr = self.prices[model]
        inp = usage.get('input_tokens', 0) or 0
        cr = usage.get('cache_read_input_tokens', 0) or 0
        cw = usage.get('cache_creation_input_tokens', 0) or 0
        out = usage.get('output_tokens', 0) or 0
        if 'long' in pr and inp + cr + cw > pr['long_threshold']:
            pr = pr['long']
        return (inp * pr['input'] + cr * pr['cache_read'] + cw * pr.get('cache_write', pr['input']) + out * pr['output']) / 1e6

    def bound(self, model, prompt_bytes, max_output):
        tiers = [self.prices[model]] + ([self.prices[model]['long']] if 'long' in self.prices[model] else [])
        rin = max(max(t['input'], t.get('cache_write', t['input'])) for t in tiers)
        rout = max(t['output'] for t in tiers)
        return ((prompt_bytes + self.MARGIN_TOKENS) * rin + max_output * rout) / 1e6

    def admit(self, bound):
        with self.lock:
            if self.spent + self.reserved + bound > self.cap:
                raise RuntimeError(f'cost cap reached: spent {self.spent:.4f} + reserved {self.reserved:.4f} + {bound:.4f} > {self.cap:.2f} USD')
            self.n += 1
            rid = f'{os.getpid()}-{threading.get_ident()}-{self.n}-{time.time_ns()}'
            self.open[rid] = bound
            self._write()
            return rid

    def settle(self, rid, model, usage, ambiguous=False):
        with self.lock:
            b = self.open.pop(rid)
            usd = self.cost(model, usage) if usage is not None else (b if ambiguous else 0.0)
            self.spent += usd; self.calls += usage is not None; self.ambiguous += bool(ambiguous)
            self._write()
            return usd

    def _write(self):
        tmp = f'{self.ledger}.{os.getpid()}.tmp'
        with open(tmp, 'w') as f:
            json.dump({'spent_usd': self.spent, 'calls': self.calls, 'ambiguous_attempts': self.ambiguous, 'open': self.open,
                       'recovered_open_reservations': self.recovered, 'cap_usd': self.cap}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.ledger)


class PostError(RuntimeError):
    pass


def _not_sent(e):
    r = getattr(e, 'reason', e)
    return isinstance(r, (ConnectionRefusedError, socket.gaierror))


def paid_post(guard, model, url, body, headers, timeout, max_output, usage_fn, prompt_bytes=None, tries=6):
    """④ _post retry policy with one guard admission per attempt. usage_fn(response) -> billing usage dict. Returns (response,
    usd). A response whose usage cannot be read is charged at the bound."""
    data = json.dumps(body).encode()
    b = guard.bound(model, len(data) if prompt_bytes is None else prompt_bytes, max_output)
    for k in range(tries):
        rid = guard.admit(b)
        try:
            resp = json.load(urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout))
        except urllib.error.HTTPError as e:
            guard.settle(rid, model, None, ambiguous=False)
            if e.code not in RETRY_CODES or k == tries - 1:
                raise PostError(f'HTTP {e.code}: {e.read()[:300]!r}')
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, OSError) as e:
            guard.settle(rid, model, None, ambiguous=not _not_sent(e))
            if k == tries - 1:
                raise PostError(f'{type(e).__name__}: {e}')
        except BaseException:
            guard.settle(rid, model, None, ambiguous=True); raise
        else:
            try:
                u = usage_fn(resp)
            except Exception:
                guard.settle(rid, model, None, ambiguous=True); raise
            return resp, guard.settle(rid, model, u)
        time.sleep(min(120, 10 * 2 ** k))


def post_free(url, body, headers, timeout, tries=6):
    """Local backbone (no cost): ④ retry policy."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as e:
            if k == tries - 1:
                raise PostError(f'{type(e).__name__}: {e}')
        time.sleep(min(120, 10 * 2 ** k))


SYSTEM = """You are a methane remote-sensing analyst. A user names a landfill and asks which methane plumes detected by MAPL-EMIT in
EMIT satellite overpasses near it came from it. Your tools find the landfill outline, return its geometry and any operator record,
list the overpasses with the detected plume heads, associate heads with the landfill, and, where available, report whether the inputs
lie in the range of the data the association model was fitted on. Protocol: read the request; identify the landfill; read its site
and any operator record; read the overpasses; run the association the request needs; check the support status if the tool exists;
then submit one answer with submit_statement. If the landfill cannot be identified, submit a handoff with the reason. If new
information arrives after an answer, review it and submit an updated answer."""
START = 'Handle the landfill request. Begin.'


def _args(raw):
    try:
        a = json.loads(raw or '{}')
    except (json.JSONDecodeError, TypeError):
        return {'_unparsable_arguments': str(raw)[:500]}
    return a if isinstance(a, dict) else {'_non_object_arguments': a}


class Ollama:
    user_list = False

    def __init__(self, arm, model='qwen3.5:9b', url='http://localhost:11434/v1/chat/completions', seed=0):
        self.model, self.url, self.seed = model, url, seed
        self.tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
                                                         'parameters': t['input_schema']}} for t in T.tools_for(arm)]

    def step(self, messages):
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': SYSTEM}] + messages, 'tools': self.tools,
                'temperature': 0.0, 'seed': self.seed, 'max_tokens': 4096}
        r = post_free(self.url, body, {'Content-Type': 'application/json'}, 900)
        m = r['choices'][0]['message']
        calls = [(c['id'], c['function']['name'], _args(c['function']['arguments'])) for c in (m.get('tool_calls') or [])]
        msg = {'role': 'assistant', 'content': m.get('content') or ''}
        if m.get('tool_calls'):
            msg['tool_calls'] = m['tool_calls']
        return msg, calls, r.get('usage', {})

    @staticmethod
    def tool_result(cid, name, out):
        return {'role': 'tool', 'tool_call_id': cid, 'content': json.dumps(out, default=float)}


class Anthropic:
    user_list = True

    def __init__(self, arm, guard, model, max_tokens=4096):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: PI approval of the cost report required')
        self.guard, self.model, self.max_tokens, self.T = guard, model, max_tokens, T.tools_for(arm)
        self.key = os.environ['ANTHROPIC_API_KEY']

    def step(self, messages):
        tools = copy.deepcopy(self.T); tools[-1]['cache_control'] = {'type': 'ephemeral'}
        msgs = copy.deepcopy(messages)
        if isinstance(msgs[-1]['content'], str):
            msgs[-1]['content'] = [{'type': 'text', 'text': msgs[-1]['content']}]
        msgs[-1]['content'][-1]['cache_control'] = {'type': 'ephemeral'}
        body = {'model': self.model, 'max_tokens': self.max_tokens, 'tools': tools, 'messages': msgs,
                'system': [{'type': 'text', 'text': SYSTEM, 'cache_control': {'type': 'ephemeral'}}]}
        r, usd = paid_post(self.guard, self.model, 'https://api.anthropic.com/v1/messages', body,
                           {'content-type': 'application/json', 'x-api-key': self.key, 'anthropic-version': '2023-06-01'}, 600,
                           self.max_tokens, lambda r: r['usage'])
        u = dict(r.get('usage', {})); u['usd'] = usd
        calls = [(b['id'], b['name'], b['input'] if isinstance(b.get('input'), dict) else {'_non_object_arguments': b.get('input')})
                 for b in r['content'] if b['type'] == 'tool_use']
        return {'role': 'assistant', 'content': r['content']}, calls, {**u, 'model': r.get('model'), 'response_id': r.get('id'),
                                                                      'stop_reason': r.get('stop_reason')}

    @staticmethod
    def tool_result(cid, name, out):
        return {'type': 'tool_result', 'tool_use_id': cid, 'content': json.dumps(out, default=float)}


class OpenAIResponses:
    """OpenAI Responses backbone (④ loop.OpenAIResponses with the arm's tool cards; provider-default sampling, ④ token cap)."""
    user_list = False

    def __init__(self, arm, guard, model='gpt-6-luna', max_output_tokens=16384):
        if os.environ.get('PAID_LLM_APPROVED') != '1':
            raise RuntimeError('paid backbone blocked: PI approval of the cost report required')
        self.guard, self.model, self.max_output_tokens = guard, model, max_output_tokens
        self.key = os.environ['OPENAI_API_KEY']
        self.tools = [{'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['input_schema']}
                      for t in T.tools_for(arm)]
        self.prev_id, self.sent, self.ctx = None, 0, 0

    def step(self, messages):
        new = [m for m in messages[self.sent:] if m.get('role') != 'assistant']
        body = {'model': self.model, 'instructions': SYSTEM, 'tools': self.tools, 'input': new,
                'max_output_tokens': self.max_output_tokens}
        if self.prev_id:
            body['previous_response_id'] = self.prev_id
        sent = len(json.dumps(body).encode())

        def usage(r):
            u = r['usage']; c = (u.get('input_tokens_details') or {}).get('cached_tokens', 0)
            return {'input_tokens': u['input_tokens'] - c, 'cache_read_input_tokens': c, 'output_tokens': u['output_tokens']}
        # with previous_response_id the provider also holds the earlier context: bound = all bytes sent + all earlier output tokens
        r, usd = paid_post(self.guard, self.model, 'https://api.openai.com/v1/responses', body,
                           {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}, 900, self.max_output_tokens,
                           usage, prompt_bytes=self.ctx + sent)
        self.ctx += sent + (r.get('usage') or {}).get('output_tokens', 0)
        self.prev_id = r['id']; self.sent = len(messages) + 1
        u = dict(r.get('usage', {})); u['usd'] = usd
        calls = [(it['call_id'], it['name'], _args(it.get('arguments'))) for it in r.get('output', []) if it.get('type') == 'function_call']
        text = ' '.join(c.get('text', '') for it in r.get('output', []) if it.get('type') == 'message'
                        for c in it.get('content', []) if c.get('type') == 'output_text')
        return ({'role': 'assistant', 'content': text, 'response_id': r['id'], 'raw_output': r.get('output')}, calls,
                {**u, 'model': r.get('model'), 'response_id': r.get('id'), 'status': r.get('status')})

    @staticmethod
    def tool_result(cid, name, out):
        return {'type': 'function_call_output', 'call_id': cid, 'output': json.dumps(out, default=float)}


def _verify(sess, st):
    try:
        return T.verify(sess, st)
    except Exception as e:                                   # a statement the verifier cannot read is an issue, not a crash
        return [f'the statement could not be read ({type(e).__name__}: {e})']


def run_episode(backbone, case, arm, max_steps=40, log_path=None):
    sess = T.Session(case, arm)
    messages = [{'role': 'user', 'content': START}]
    usage, revised, events, t0, step = [], set(), [], time.time(), -1
    notice_step, submit_step = None, None
    jpath = (log_path + '.journal.jsonl') if log_path else None
    for step in range(max_steps):
        msg, calls, u = backbone.step(messages)
        usage.append(u); messages.append(msg)
        if not calls:
            messages.append({'role': 'user', 'content': 'Continue with tool calls; finish with submit_statement.'})
            if jpath:
                open(jpath, 'a').write(json.dumps({'step': step, 't': time.time(), 'response': msg, 'usage': u, 'calls': []},
                                                  default=str) + '\n')
            continue
        results, blocked = [], False
        for cid, name, args in calls:
            if blocked:                                     # turn boundary: the update notice arrived earlier in this response
                out = {'received': False, 'not_executed': 'new information arrived in an earlier call of this response; '
                                                          'review it before further calls'}
                sess.trace.append({'tool': name, 'args': args, 'out': out, 'stage': sess.stage, 'deferred': True, 'step': step})
                results.append(backbone.tool_result(cid, name, out)); continue
            if name == 'submit_statement':
                st = args.get('statement') if isinstance(args, dict) else None
                issues = _verify(sess, st)
                stage = sess.stage
                ev = {'tool': 'verifier', 'stage': stage, 'issues': issues, 'rejected': bool(issues and stage not in revised), 'step': step}
                events.append(ev); sess.trace.append({'tool': 'verifier', 'args': {'statement': st}, 'out': ev, 'stage': stage, 'step': step})
                if issues and stage not in revised:
                    revised.add(stage)
                    results.append(backbone.tool_result(cid, name, {'received': False, 'verifier_issues': issues,
                                                                    'note': 'revise once and resubmit'}))
                    continue
            out = sess.call(name, args if isinstance(args, dict) else {})
            sess.trace[-1]['step'] = step
            results.append(backbone.tool_result(cid, name, out))
            if name == 'submit_statement' and isinstance(out, dict) and 'update' in out:
                blocked, notice_step = True, step
            if sess.submitted is not None and submit_step is None:
                submit_step = step
        if backbone.user_list:
            messages.append({'role': 'user', 'content': results})
        else:
            messages.extend(results)
        if jpath:
            open(jpath, 'a').write(json.dumps({'step': step, 't': time.time(), 'response': msg, 'usage': u,
                                               'calls': [[c, n, a] for c, n, a in calls], 'results': results}, default=str) + '\n')
        if sess.submitted is not None:
            break
    rec = {'case_id': case['case_id'], 'arm': arm, 'final': sess.submitted, 'statements': sess.statements, 'steps': step + 1,
           'hit_step_limit': sess.submitted is None, 'verifier_events': events, 'usage': usage, 'wall_s': round(time.time() - t0, 1),
           'notice_step': notice_step, 'submit_step': submit_step, 'trace': sess.trace, 'messages': messages}
    if log_path:
        json.dump(rec, open(log_path, 'w'), default=str)
    return rec
