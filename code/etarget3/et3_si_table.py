"""Supplementary Table S11 for the out-of-sample language model (generated, not typed): research/etarget3/20261107/result.json,
posthoc_method_split.json and the final statements of the episodes (association method). Output: research/etarget3/20261107/TABLE_S11.md
"""
import collections, glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
D3 = os.path.join(ROOT, 'research', 'etarget3', '20261107'); REG = os.path.join(ROOT, 'research', 'etarget', '20261104', 'run')
S_IDS = {c['case_id'].replace('|', '_') for c in json.load(open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'case_manifest.json')))['cases']
         if c['situation'] == 'S'}


def methods(files):
    c = collections.Counter()
    for fn in files:
        st = json.load(open(fn)).get('final') or {}
        if st.get('status') == 'statement':
            c[st.get('method')] += 1
    return c


def f(x):
    return f"{x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"


def main():
    res = json.load(open(os.path.join(D3, 'result.json')))['groups']
    files = {'qwen r0': glob.glob(os.path.join(D3, 'run', 'ollama', 'C', '*__r0.json'))}
    for bb, rep in (('luna', 0), ('haiku', 0), ('haiku', 1), ('haiku', 2)):
        files[f'{bb} r{rep}'] = [p for p in glob.glob(os.path.join(REG, bb, 'C', f'*__r{rep}.json'))
                                 if os.path.basename(p).rsplit('__r', 1)[0] in S_IDS]
    name = {'qwen r0': 'qwen3.5:9b', 'luna r0': 'gpt-6-luna', 'haiku r0': 'Claude Haiku 5.5, run 1', 'haiku r1': 'Claude Haiku 5.5, run 2',
            'haiku r2': 'Claude Haiku 5.5, run 3'}
    L = ['| Language model | All fields agree | Statements within 0.001 of the Brier score of the procedure on the same choices | Association method in statements '
         '(probabilistic / inside outline / 500 m) | Brier − base rate, fitted law | Brier − base rate, LES-derived law |',
         '|---|---|---|---|---|---|']
    for k in ('qwen r0', 'luna r0', 'haiku r0', 'haiku r1', 'haiku r2'):
        g = res[k]; m = methods(files[k])
        L.append(f"| {name[k]} | {g['all_fields_agree']}/{g['n']} | {g['action_cost_le_0.001'][0]}/{g['action_cost_le_0.001'][1]} | "
                 f"{m.get('pda', 0)} / {m.get('outline', 0)} / {m.get('fixed_500m', 0)} | {f(g['margin_vs_base_rate_R'])} | "
                 f"{f(g['margin_vs_base_rate_T'])} |")
    q = res['qwen r0']
    L.append(f"| Procedure, no exclusion | | | | {f(q['D_vs_base_rate_R'])} | {f(q['D_vs_base_rate_T'])} |")
    L.append(f"| Procedure, flagged heads excluded | | | | {f(q['D_flagged_vs_base_rate_R'])} | {f(q['D_flagged_vs_base_rate_T'])} |")
    ph = json.load(open(os.path.join(D3, 'posthoc_method_split.json')))
    L.append('')
    L.append(f"Post hoc, statements with the probabilistic method only (qwen3.5:9b): fitted law {f(ph['R']['pda_only'])} "
             f"({ph['R']['pda_only']['n_facilities']} facilities); LES-derived law {f(ph['T']['pda_only'])} ({ph['T']['pda_only']['n_facilities']} facilities).")
    open(os.path.join(D3, 'TABLE_S11.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
