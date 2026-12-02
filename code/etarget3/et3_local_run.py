"""Out-of-sample backbone test (research/etarget3/20261107/PREDICTION.md): arm C with the local qwen3.5:9b on the 76 standard-situation
cases of the frozen case manifest. Same tools, prompt, verifier and step limit as the registered run; no cost.
Episodes: research/etarget3/20261107/run/ollama/C/<case id>__r0.json (+ journal). Restartable: existing episodes are skipped.
Usage: envs/mapl/bin/python experiments/etarget3/et3_local_run.py [--workers 2]
"""
import argparse, fcntl, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et_freeze as FZ, et_generate as G, et_tools as T, et_loop as L   # noqa: E402

MAN = os.path.join(ROOT, 'research', 'etarget', '20261104', 'case_manifest.json')
OUT = os.path.join(ROOT, 'research', 'etarget3', '20261107', 'run')
MODEL = 'qwen3.5:9b'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); a = ap.parse_args()
    digest = FZ.verify()
    os.makedirs(os.path.join(OUT, 'ollama', 'C'), exist_ok=True)
    lockf = open(os.path.join(OUT, 'RUNNING.lock'), 'a'); fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pin = os.path.join(OUT, 'RUN_DIGEST.json')
    if os.path.exists(pin):
        assert json.load(open(pin))['digest'] == digest, 'input digest changed'
    else:
        json.dump({'digest': digest, 't': time.time(), 'model': MODEL}, open(pin, 'w'))
    cases = [c for c in json.load(open(MAN))['cases'] if c['situation'] == 'S']
    FB = {f.sid: f for f in G.load_facilities()}
    jobs = [c for c in cases if not os.path.exists(os.path.join(OUT, 'ollama', 'C', c['case_id'].replace('|', '_') + '__r0.json'))]
    print(f'{len(jobs)} of {len(cases)} episodes to run; inputs {digest[:12]}', flush=True)
    flog = open(os.path.join(OUT, 'failures.log'), 'a')

    def work(c):
        p = os.path.join(OUT, 'ollama', 'C', c['case_id'].replace('|', '_') + '__r0.json')
        t0 = time.time()
        try:
            case = T.build_case(FB[c['facility']], c['situation'], c['cell'], c['rep'], tuple(c['record']) if c['record'] else None)
            assert case['case_id'] == c['case_id'] and len(case['heads']) == c['n_heads']
            rec = L.run_episode(L.Ollama('C', model=MODEL), case, 'C', log_path=p + '.part')
            rec.update({'backbone': 'ollama', 'model_requested': MODEL, 'rep': 0, 'inputs_digest': digest})
            with open(p + '.part', 'w') as f:
                json.dump(rec, f, default=str)
            os.replace(p + '.part', p)
            if os.path.exists(p + '.part.journal.jsonl'):
                os.replace(p + '.part.journal.jsonl', p.replace('.json', '.journal.jsonl'))
            print(time.strftime('%H:%M:%S'), c['case_id'], f'{time.time() - t0:.0f}s', flush=True)
        except Exception as e:
            flog.write(json.dumps({'t': time.time(), 'case': c['case_id'], 'error': f'{type(e).__name__}: {e}',
                                   'tb': traceback.format_exc()[-800:]}) + '\n'); flog.flush()
            print('FAILED', c['case_id'], e, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print('done', flush=True)


if __name__ == '__main__':
    main()
