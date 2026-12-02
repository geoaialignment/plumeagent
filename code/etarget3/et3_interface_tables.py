"""Supplementary Table S12 and Figure 4 for the tool-interface test (generated, not typed). Inputs: the episodes scored by
et3_interface_score.py (same functions) and the procedure on the same cases. Paired differences agent - procedure are per case, averaged per
facility, with the facility-cluster bootstrap of et3_score.fac_boot.
Output: research/etarget3/20261108_interface/TABLE_S12.md, tables.json; manuscript/etarget_2026/figures/fig4.png
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'experiments', 'etarget'))
import et3_interface_score as S, et3_score as Q   # noqa: E402
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

GROUPS = [('current', 'haiku', 'Claude Haiku 5.5', 'product-guide wording'), ('current', 'luna', 'gpt-6-luna', 'product-guide wording'),
          ('current', 'ollama', 'qwen3.5:9b', 'product-guide wording'), ('neutral', 'haiku', 'Claude Haiku 5.5', 'neutral wording'),
          ('neutral', 'luna', 'gpt-6-luna', 'neutral wording'), ('closed', 'ollama', 'qwen3.5:9b', 'probabilistic method only')]
LAWS = [('R', 'Fitted law'), ('R3', 'Wind-tercile law'), ('T', 'LES-derived law')]


def f(x):
    return f"{x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"


def main():
    res = json.load(open(os.path.join(S.D, 'result.json')))
    tab = {}
    for cfg, bb, _, _ in GROUPS:
        rows = [S.score(p) for p in S.files(cfg, bb)]
        for law, _ in LAWS:
            rr = [r for r in rows if r['law'] == law]
            dd, dfl = [], []
            for r in rr:
                cs = S.SIDE[r['case_id']][1]['refs']
                dd.append((r['facility'], r['brier'] - cs['D']['loss']['clim']))
                dfl.append((r['facility'], r['brier'] - cs.get('D_flagged', cs['D'])['loss']['clim']))
            g = res['groups'][f'{cfg}/{bb}'][law]
            tab[f'{cfg}/{bb}/{law}'] = {'margin': g['margin'], 'excl_all_flagged': g['excl_all_flagged'], 'methods': g['methods_in_statements'],
                                       'status': g['status'], 'minus_procedure': Q.fac_boot(dd), 'minus_procedure_flagged_excluded': Q.fac_boot(dfl)}
    refs = json.load(open(os.path.join(S.D, 'refs.json')))['procedure']
    json.dump({'groups': tab, 'procedure': refs}, open(os.path.join(S.D, 'tables.json'), 'w'), indent=1)
    L = ['| Language model | Interface | Law | Statements excluding every flagged head | Distance-rule statements | Brier − base rate | '
         'Brier − procedure without exclusion | Brier − procedure with flagged heads excluded |', '|---|---|---|---|---|---|---|---|']
    for cfg, bb, name, iface in GROUPS:
        for law, lname in LAWS:
            t = tab[f'{cfg}/{bb}/{law}']
            nd = sum(v for k, v in t['methods'].items() if k != 'pda')
            L.append(f"| {name} | {iface} | {lname} | {t['excl_all_flagged'][0]}/{t['excl_all_flagged'][1]} | {nd} | {f(t['margin'])} | "
                     f"{f(t['minus_procedure'])} | {f(t['minus_procedure_flagged_excluded'])} |")
    for law, lname in LAWS:
        L.append(f"| Procedure | without exclusion | {lname} | | | {f(refs['D/' + law])} | | |")
        L.append(f"| Procedure | flagged heads excluded | {lname} | | | {f(refs['D_flagged/' + law])} | | |")
    open(os.path.join(S.D, 'TABLE_S12.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

    FONT = 'Times New Roman' if any('Times New Roman' in x.name for x in font_manager.fontManager.ttflist) else 'serif'
    plt.rcParams.update({'font.family': FONT, 'font.size': 10, 'axes.labelsize': 12, 'axes.labelweight': 'bold', 'xtick.labelsize': 9.5,
                         'ytick.labelsize': 9.5, 'legend.fontsize': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
    os.makedirs(os.path.join(ROOT, 'manuscript', 'etarget_2026', 'figures'), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    mk = {'haiku': 'o', 'luna': 's', 'ollama': '^'}
    col = {'current': '#0072B2', 'neutral': '#D55E00', 'closed': '#D55E00'}
    off = np.linspace(-0.3, 0.3, len(GROUPS))
    for j, (law, _) in enumerate(LAWS):
        for ref, ls, lab in (('D', '-', 'procedure without exclusion'), ('D_flagged', '--', 'procedure, flagged heads excluded')):
            ax.hlines(refs[f'{ref}/{law}']['point'], j - 0.4, j + 0.4, colors='0.45', linestyles=ls, lw=1.0, label=lab if j == 0 else None)
        for i, (cfg, bb, name, iface) in enumerate(GROUPS):
            m = tab[f'{cfg}/{bb}/{law}']['margin']
            ax.errorbar(j + off[i], m['point'], yerr=[[m['point'] - m['ci'][0]], [m['ci'][1] - m['point']]], fmt=mk[bb], color=col[cfg], ms=5,
                        capsize=2, lw=1.0, mfc=col[cfg] if cfg == 'current' else 'white',
                        label=f'{name}, {iface}' if j == 0 else None)
    ax.axhline(0, color='0.2', lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in LAWS]); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel('Brier − base-rate Brier')
    ax.legend(frameon=False, fontsize=7.8, loc='upper left', ncol=2, handletextpad=0.3, columnspacing=0.8)
    ax.set_ylim(-0.085, 0.16)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'manuscript', 'etarget_2026', 'figures', 'fig4.png')); plt.close(fig)


if __name__ == '__main__':
    main()
