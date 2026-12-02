"""Tool-interface test (research/etarget3/20261108_interface/PREDICTION.md). Runs arm C on the standard-situation cases at the fitted
share with uniform sources (replicate 0, all facilities) under one interface configuration, changing the tool interface at runtime only:
  current  registered tools
  closed   association tool offers only the probabilistic association (distance rules removed from its schema and description, and refused)
  neutral  overpass tool says flagged heads may be kept or excluded, in place of the product-guide sentence that they should be excluded
The frozen tool files are not modified (et_freeze.verify() must pass). Episodes: research/etarget3/20261108_interface/run/<config>/<backbone>/
<case id>__r0.json (+ journal). Restartable. Paid backbones need PAID_LLM_APPROVED=1 and use one TieredCostGuard with a cap.
Usage: envs/mapl/bin/python experiments/etarget3/et3_interface_run.py --config closed --backbone ollama --laws R,R3,T [--workers 1]
"""
import argparse, copy, fcntl, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_freeze as FZ, et_generate as G, et_tools as T, et_loop as L   # noqa: E402

OUT = os.path.join(ROOT, 'research', 'etarget3', '20261108_interface', 'run')
MODELS = {'ollama': 'qwen3.5:9b', 'haiku': 'claude-haiku-5-5', 'luna': 'gpt-6-luna'}
CAP_USD = 2.0
OLD_FLAG = 'the EMIT L2A product guide states that flagged features should be excluded.'
NEW_FLAG = 'flagged heads may be kept or excluded (both are allowed by the registered rules).'


def apply_config(config):
    if config == 'current':
        return
    orig_tools_for, orig_assoc = T.tools_for, T.Session.t_associate

    def tools_for(arm):
        tl = copy.deepcopy(orig_tools_for(arm))
        for t in tl:
            if config == 'closed' and t['name'] == 'associate':
                t['description'] = ('Associate the plume heads with the target. method "pda": probability that each head was emitted by '
                                    'the target' + t['description'].split('"pda": probability that each head was emitted by the target', 1)[1])
                t['input_schema']['properties']['method'] = {'type': 'string', 'enum': ['pda']}
            if config == 'neutral' and t['name'] == 'get_overpasses':
                assert OLD_FLAG in t['description']
                t['description'] = t['description'].replace(OLD_FLAG, NEW_FLAG)
        return tl

    def t_associate(self, target_id, method, prior=None, exclude_head_ids=None):
        if config == 'closed' and method != 'pda':
            raise ValueError('only method "pda" is available')
        return orig_assoc(self, target_id, method, prior, exclude_head_ids)

    T.tools_for = tools_for
    L.T.tools_for = tools_for
    T.Session.t_associate = t_associate


def cases_for(laws):
    out = []
    for fac in G.load_facilities():
        cells = G.cells(fac)
        for law in laws:
            ci = [i for i, c in enumerate(cells) if c[0] == law and c[1] == G.PIS[1] and c[2][0] == 'U']
            if ci:
                out.append((fac, ci[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, choices=['current', 'closed', 'neutral'])
    ap.add_argument('--backbone', required=True, choices=list(MODELS)); ap.add_argument('--laws', default='R,R3,T')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    if a.backbone != 'ollama' and os.environ.get('PAID_LLM_APPROVED') != '1':
        raise SystemExit('paid backbone: set PAID_LLM_APPROVED=1 after PI approval')
    digest = FZ.verify()
    apply_config(a.config)
    d = os.path.join(OUT, a.config, a.backbone); os.makedirs(d, exist_ok=True)
    lockf = open(os.path.join(d, 'RUNNING.lock'), 'a'); fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pin = os.path.join(OUT, 'RUN_DIGEST.json')
    if os.path.exists(pin):
        assert json.load(open(pin))['digest'] == digest, 'input digest changed'
    else:
        json.dump({'digest': digest, 't': time.time()}, open(pin, 'w'))
    guard = None
    if a.backbone != 'ollama':
        guard = L.TieredCostGuard(CAP_USD, json.load(open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'prices.json'))),
                                  os.path.join(OUT, 'ledger.json'))
    jobs = []
    for fac, ci in cases_for(a.laws.split(',')):
        cid = f'{fac.sid}|S|{ci}|0'
        p = os.path.join(d, cid.replace('|', '_') + '__r0.json')
        if not os.path.exists(p):
            jobs.append((fac, ci, cid, p))
    print(f'{a.config}/{a.backbone}: {len(jobs)} episodes to run; inputs {digest[:12]}', flush=True)
    flog = open(os.path.join(d, 'failures.log'), 'a')

    def work(j):
        fac, ci, cid, p = j
        t0 = time.time()
        try:
            case = T.build_case(fac, 'S', ci, 0)
            assert case['case_id'] == cid
            be = (L.Ollama('C', model=MODELS['ollama']) if a.backbone == 'ollama' else
                  L.Anthropic('C', guard, MODELS['haiku']) if a.backbone == 'haiku' else L.OpenAIResponses('C', guard, MODELS['luna']))
            rec = L.run_episode(be, case, 'C', log_path=p + '.part')
            rec.update({'backbone': a.backbone, 'model_requested': MODELS[a.backbone], 'rep': 0, 'inputs_digest': digest,
                        'interface': a.config, 'law': case['private']['law']})
            with open(p + '.part', 'w') as f:
                json.dump(rec, f, default=str)
            os.replace(p + '.part', p)
            if os.path.exists(p + '.part.journal.jsonl'):
                os.replace(p + '.part.journal.jsonl', p.replace('.json', '.journal.jsonl'))
            print(time.strftime('%H:%M:%S'), cid, f'{time.time() - t0:.0f}s', flush=True)
        except Exception as e:
            flog.write(json.dumps({'t': time.time(), 'case': cid, 'error': f'{type(e).__name__}: {e}', 'tb': traceback.format_exc()[-800:]}) + '\n')
            flog.flush(); print('FAILED', cid, e, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print('done', flush=True)


if __name__ == '__main__':
    main()
