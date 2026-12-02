"""Transitive input freeze (REG1 reviews: Codex M9/M11, Claude M7). `build` records every project file read while the registered
case set is constructed and scored (all 402 cases: build_case, D and D_N responses, the analysis case side with the D-determined
stratum and arm A), plus every project module imported, plus the registration documents and prices; it writes their SHA-256 to
research/etarget/20261104/INPUT_MANIFEST.json with one digest. `verify` recomputes every hash and raises on any mismatch, a missing
file, or an EFIT_* environment variable that differs from the frozen head model; et_run.py calls it before admitting any paid call
and on every restart, et_analyze.py before scoring, and each episode records the digest.
Usage: envs/mapl/bin/python experiments/etarget/et_freeze.py build | verify"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, 'research', 'etarget', '20261104')
OUT = os.path.join(R, 'INPUT_MANIFEST.json')
EXPLICIT = ['research/etarget/20261104/DESIGN_DRAFT.md',     # REGISTRATION.md carries this digest; its own hash is in LOG.md
            'research/etarget/20261104/case_manifest.json', 'research/etarget/20261104/prices.json',
            'experiments/etarget/et_run.py', 'experiments/etarget/et_loop.py', 'experiments/etarget/et_analyze.py',
            'experiments/etarget/et_freeze.py', 'experiments/etarget/test_analyze.py', 'experiments/etarget/test_et_tools.py',
            'experiments/etarget/test_score.py', 'experiments/etarget/test_score_v5.py', 'experiments/etarget/test_af_prior.py',
            'experiments/etarget/test_freeze_run.py']
EXCLUDE = ('envs/', 'research/etarget/20261104/run', 'research/etarget/20261104/pilot', 'research/etarget/20261104/INPUT_MANIFEST')
EFIT = {'EFIT_SRC': 'pb4c', 'EFIT_EST': 'head', 'EFIT_LST': '1014'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _rel(p):
    p = os.path.realpath(p)
    r = os.path.relpath(p, os.path.realpath(ROOT))
    return None if r.startswith('..') or '__pycache__' in r or r.startswith(EXCLUDE) or not os.path.isfile(p) else r


def check_env():
    for k, v in EFIT.items():
        if os.environ.get(k, v) != v:
            raise RuntimeError(f'{k}={os.environ[k]} differs from the frozen head model ({v})')


def build():
    seen = set()

    def hook(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            r = _rel(os.fsdecode(args[0]))
            if r:
                seen.add(r)
    sys.addaudithook(hook)
    sys.path.insert(0, HERE)
    import et_tools as T, et_analyze as A, et_run, et_loop   # noqa: F401
    man = json.load(open(os.path.join(R, 'case_manifest.json')))
    for c in man['cases']:
        case = A.case_from_id(c['case_id'])
        A.case_side(case)
    A.ladder(man)
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        r = _rel(f) if f else None
        if r:
            seen.add(r)
    files = sorted(seen | set(EXPLICIT))
    H = {f: sha(os.path.join(ROOT, f)) for f in files}
    dig = hashlib.sha256(json.dumps(H, sort_keys=True).encode()).hexdigest()
    json.dump({'digest': dig, 'efit_env': EFIT, 'files': H}, open(OUT, 'w'), indent=0)
    print(f'{len(H)} files; digest {dig}')
    return dig


def verify():
    check_env()
    d = json.load(open(OUT))
    bad = [f for f, h in d['files'].items() if not os.path.isfile(os.path.join(ROOT, f)) or sha(os.path.join(ROOT, f)) != h]
    if bad:
        raise RuntimeError(f'input freeze mismatch in {len(bad)} files: {bad[:8]}')
    if hashlib.sha256(json.dumps(d['files'], sort_keys=True).encode()).hexdigest() != d['digest']:
        raise RuntimeError('INPUT_MANIFEST digest mismatch')
    return d['digest']


if __name__ == '__main__':
    print(build() if sys.argv[1:] == ['build'] else verify())
