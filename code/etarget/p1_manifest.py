"""P1 provenance manifest (P1_REGISTRATION_DRAFT §7; review Codex-P1-check M2). Lists every input, code and model file that can change
a P1 detection or result, with its sha256. `build` writes research/etarget/20261104/p1_manifest.json once, before any detection;
`verify` recomputes every hash and stops on any difference; detection records carry the manifest digest and are checked against it.
Usage: envs/mapl/bin/python experiments/etarget/p1_manifest.py build | verify
"""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, 'research', 'etarget', '20261104', 'p1_manifest.json')
FILES = [
    # sample and inputs
    'research/etarget/20261104/p1_sample.json', 'data/interim/etarget/overpasses.json',
    'data/interim/real_application/targets.json', 'data/interim/physical_basis/pb4c_plumes_head_1014.json',
    'research/rule_arm_osse/20261103/efit_pb4c_head_1014.json', 'research/physical_basis/20261102/pb4c_result_1014.json',
    'data/interim/rule_arm_osse/twin_ar_head_vectors.npz', 'research/real_application/20261103/ra_result.json',
    # the ⑤ run records of the six FREEZE §5 B heads (their LST, read for the pooled sensitivity)
    'data/interim/real_application/runs/z25_-34.5272_-58.6259__EMIT_L1B_RAD_001_20260701T144256_2618209_023.json',
    'data/interim/real_application/runs/z25_31.3217_34.7392__EMIT_L1B_RAD_001_20260802T074114_2621405_002.json',
    'data/interim/real_application/runs/z25_31.6248_74.4176__EMIT_L1B_RAD_001_20260817T071347_2622905_037.json',
    'data/interim/real_application/runs/z25_40.2636_-3.6316__EMIT_L1B_RAD_001_20260612T133709_2616309_003.json',
    'data/interim/real_application/runs/z25_40.2636_-3.6316__EMIT_L1B_RAD_001_20260620T102921_2617107_004.json',
    'data/interim/real_application/runs/z25_40.2636_-3.6316__EMIT_L1B_RAD_001_20260810T141113_2622209_007.json',

    # acquisition code
    'experiments/etarget/p1_run.py', 'experiments/etarget/et_overpasses.py', 'experiments/physical_basis/pb1_origin_vectors.py',
    'experiments/physical_basis/pb4_real_plumes.py', 'src/mapl_twin/agent_tools/observation.py',
    # (the whole MAPL package directory is added below: inference, candidate extraction, deduplication, spectral data)
    # analysis code
    'experiments/etarget/p1_analysis.py', 'experiments/etarget/p1_manifest.py', 'experiments/stage1/oof_validation.py',
    'experiments/stage1/oof_validation2.py', 'experiments/stage1/pit_report.py', 'experiments/stage1/oof_intervals.py',
    'experiments/rule_arm_osse/efit.py', 'experiments/rule_arm_osse/osse.py', 'src/mapl_twin/attribution/core.py',
]
MODEL_DIR = 'models/mapl_emit_tf2_v4'
PACKAGE_DIR = 'tools/mapl/mapl'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def current():
    out = {f: sha(os.path.join(ROOT, f)) for f in FILES if f != 'experiments/etarget/p1_manifest.py'}
    out['experiments/etarget/p1_manifest.py'] = sha(os.path.abspath(__file__))
    for d in (MODEL_DIR, PACKAGE_DIR):
        for dp, _, fs in sorted(os.walk(os.path.join(ROOT, d))):
            if '__pycache__' in dp:
                continue
            for f in sorted(fs):
                p = os.path.join(dp, f); out[os.path.relpath(p, ROOT)] = sha(p)
    return out


def build():
    if os.path.exists(PATH):
        raise SystemExit('manifest exists; it is written once')
    json.dump({'files': current()}, open(PATH, 'w'), indent=1, sort_keys=True)
    print('manifest', digest())


def digest():
    return sha(PATH)


def verify():
    M = json.load(open(PATH))['files']; C = current()
    bad = sorted(k for k in set(M) | set(C) if M.get(k) != C.get(k))
    if bad:
        raise SystemExit(f'manifest mismatch: {bad}')
    return True


def check_record(r, sid, scene):
    if r.get('manifest_sha256') != digest() or r.get('facility') != sid or r.get('scene') != scene:
        raise SystemExit(f'record does not match the manifest or the sample: {sid} {scene}')


if __name__ == '__main__':
    {'build': build, 'verify': lambda: print('ok', verify())}[sys.argv[1]]()
