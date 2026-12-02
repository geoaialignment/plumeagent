"""E-target registered agent run (REGISTRATION.md §4): every case of case_manifest.json in arms C and B, per backbone and repeat.
Plan (PI approval 2026-11-05, cap $10): claude-haiku-5-5 with C at repeats 0-2 and B at repeat 0; gpt-6-luna with C and B at repeat 0.
- Before any call (and on every restart): et_freeze.verify() (transitive input hashes, EFIT head model); a lock file prevents two
  runners on one directory.
- Jobs are interleaved by case across backbones, arms and repeats, so a cap stop leaves both backbones partially, not one entirely.
- Restartable: an episode file that exists is skipped. A failed episode (an infrastructure exception: model output cannot raise, see
  et_loop and et_tools.structured) keeps its journal under failed/ with the error, and is rerun from scratch on the one registered
  restart; its paid calls stay in the ledger.
- One TieredCostGuard (reservation before each call; prices.json read on the run day) across all backbones and threads.
Episodes: research/etarget/20261104/run/<backbone>/<arm>/<case id with | -> _>__r<rep>.json (+ .journal.jsonl during the episode)
Usage: PAID_LLM_APPROVED=1 envs/mapl/bin/python experiments/etarget/et_run.py [--backbones haiku,luna] [--workers 6] [--limit N]
       envs/mapl/bin/python experiments/etarget/et_run.py --backbones ollama --limit 2 --workers 1   (free plumbing check; run_dry/)
"""
import argparse, fcntl, json, os, shutil, sys, threading, time, traceback, uuid
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import et_freeze as FZ
import et_generate as G, et_tools as T, et_loop as L
R = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'research', 'etarget', '20261104')
PLAN = {'haiku': ('claude-haiku-5-5', {'C': 3, 'B': 1}), 'luna': ('gpt-6-luna', {'C': 1, 'B': 1}),
        'ollama': ('qwen3.5:9b', {'C': 1, 'B': 1})}
REGISTERED = ('haiku', 'luna')
CAP_USD = 10.0


def episode_path(out, bb, arm, cid, rep):
    return os.path.join(out, bb, arm, cid.replace('|', '_') + f'__r{rep}.json')


def archive(out, bb, arm, name, src, why):
    """Move an unfinished or failed artifact to failed/<backbone>/<arm>/ under a unique name (never overwrites)."""
    d = os.path.join(out, 'failed', bb, arm); os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, f'{why}__{time.time_ns()}__{uuid.uuid4().hex[:8]}__{name}')
    shutil.move(src, dst)
    return os.path.relpath(dst, out)


def plan_jobs(cases, bbs, out):
    jobs = []
    for c in cases:                                          # interleaved by case
        for bb in bbs:
            model, reps = PLAN[bb]
            for arm, k in reps.items():
                for rep in range(k):
                    p = episode_path(out, bb, arm, c['case_id'], rep)
                    if not os.path.exists(p):
                        jobs.append((bb, model, arm, c, rep, p))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbones', default='haiku,luna'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    bbs = a.backbones.split(',')
    dry = bbs == ['ollama']
    if not dry and not set(bbs) <= set(REGISTERED):
        raise SystemExit('unregistered backbone')
    digest = FZ.verify()
    out = os.path.join(R, 'run_dry' if dry else 'run')
    os.makedirs(out, exist_ok=True)
    lockf = open(os.path.join(out, 'RUNNING.lock'), 'a')
    try:                                                             # process-scoped lock: released by the OS if the process dies
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another runner holds this run directory')
    pin = os.path.join(out, 'RUN_DIGEST.json')                      # one input digest per run directory, pinned at creation
    if os.path.exists(pin):
        if json.load(open(pin))['digest'] != digest:
            raise SystemExit(f'input digest {digest[:12]} differs from the digest pinned for this run directory')
    else:
        json.dump({'digest': digest, 't': time.time()}, open(pin, 'w'))
    try:
        for bb in bbs:
            for arm in 'CB':
                d = os.path.join(out, bb, arm)
                if not os.path.isdir(d):
                    continue
                for f in os.listdir(d):
                    fp = os.path.join(d, f)
                    if '.part' in f:                                 # unfinished artifacts of an interrupted pass only
                        archive(out, bb, arm, f, fp, 'interrupted')
                    elif f.endswith('.json'):
                        dg = json.load(open(fp)).get('inputs_digest')
                        if dg != digest:
                            raise SystemExit(f'episode {bb}/{arm}/{f} has input digest {str(dg)[:12]}, not the run digest')
        man = json.load(open(os.path.join(R, 'case_manifest.json')))
        cases = man['cases'][:a.limit] if a.limit else man['cases']
        FB = {f.sid: f for f in G.load_facilities()}
        guard = L.TieredCostGuard(CAP_USD, json.load(open(os.path.join(R, 'prices.json'))), os.path.join(out, 'ledger.json'))
        jobs = plan_jobs(cases, bbs, out)
        print(f'{len(jobs)} episodes to run; spent so far ${guard.spent:.4f}; cap ${CAP_USD}; inputs {digest[:12]}', flush=True)
        stop = threading.Event(); lk = threading.Lock(); done = [0]
        flog = open(os.path.join(out, 'failures.log'), 'a')

        def work(j):
            bb, model, arm, c, rep, p = j
            if stop.is_set():
                return
            try:
                case = T.build_case(FB[c['facility']], c['situation'], c['cell'], c['rep'], tuple(c['record']) if c['record'] else None)
                assert case['case_id'] == c['case_id'] and len(case['heads']) == c['n_heads']
                be = (L.Anthropic(arm, guard, model) if bb == 'haiku' else L.OpenAIResponses(arm, guard, model) if bb == 'luna'
                      else L.Ollama(arm, model=model))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                rec = L.run_episode(be, case, arm, log_path=p + '.part')
                rec.update({'backbone': bb, 'model_requested': model, 'rep': rep, 'inputs_digest': digest})
                with open(p + '.part', 'w') as f:
                    json.dump(rec, f, default=str); f.flush(); os.fsync(f.fileno())
                os.replace(p + '.part', p)
                if os.path.exists(p + '.part.journal.jsonl'):
                    os.replace(p + '.part.journal.jsonl', p.replace('.json', '.journal.jsonl'))
            except Exception as e:
                with lk:
                    kept = [archive(out, bb, arm, os.path.basename(p) + suf, p + suf, 'failed')
                            for suf in ('.part.journal.jsonl', '.part') if os.path.exists(p + suf)]
                    flog.write(json.dumps({'t': time.time(), 'job': [bb, arm, c['case_id'], rep], 'error': f'{type(e).__name__}: {e}',
                                           'tb': traceback.format_exc()[-800:], 'kept_as': kept}) + '\n'); flog.flush()
                if 'cost cap' in str(e):
                    stop.set()
                return
            with lk:
                done[0] += 1
                if done[0] % 50 == 0 or done[0] == len(jobs):
                    print(f'{done[0]}/{len(jobs)} done; spent ${guard.spent:.4f}', flush=True)

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(work, jobs))
        print(f'END stop={stop.is_set()} spent ${guard.spent:.4f} remaining {len(plan_jobs(cases, bbs, out))}', flush=True)
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()


if __name__ == '__main__':
    main()
