"""Supplementary Table S8: agent proportions with exact case intervals and facility-cluster intervals, copied from the frozen
analysis (research/etarget/20261104/run/analysis.json) and, for choice agreement, part2_choices.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
A = json.load(open(os.path.join(ROOT, 'research', 'etarget', '20261104', 'run', 'analysis.json')))['summary']
P = json.load(open(os.path.join(ROOT, 'research', 'etarget2', '20261106', 'part2_choices.json')))['groups']
G = [('haiku|C|r0', 'haiku C r0', 'Haiku, run 1'), ('haiku|C|r1', 'haiku C r1', 'Haiku, run 2'), ('haiku|C|r2', 'haiku C r2', 'Haiku, run 3'),
     ('luna|C|r0', 'luna C', 'gpt-6-luna')]
M = [('Protocol completed', lambda a: a['all']['E1_executed']), ('All fields agree', lambda a: a['all']['E1_b_agree']),
     ('Choice-agreement proxy', None), ('Exact IPCC-term field compliance', lambda a: a['all']['E2']['ipcc_consistent']),
     ('Quality rule followed', lambda a: a['all']['E2']['flag_rule']), ('Fitted-range status stated', lambda a: a['all']['E2']['fit_range_statement']),
     ('No probability or term without a forecast head', lambda a: a['all']['E2']['no_absence_statement']),
     ('Verifier objections cleared in the revision', lambda a: a['all']['E5']['verifier']), ('Update agrees with the reference', lambda a: a['all']['E5']['update']),
     ('Name-only: target overlaps the reference', lambda a: a['all']['N_identity_overlaps_reference'])]
L = ['**Table S8.** Proportions for the agent with domain tools: count, exact binomial interval over cases (Clopper and Pearson, 1934; '
     'descriptive, treating cases as independent), and the facility-primary estimate with its facility-cluster bootstrap interval '
     'and the number of contributing facilities. The standard, update and name-only situations share draws within a facility. '
     'Coverage of the cluster intervals in these unbalanced, few-cluster samples has not been validated, and they may be too narrow.', '',
     '| Measure | Run | k/n | Exact 95 % interval | Facility-primary [95 %] | Facilities |', '|---|---|---|---|---|---|']
for name, fn in M:
    for gk, pk, lab in G:
        if fn is None:
            e = P[pk]['all|all']['choice_agree']; cp = e['cp']; fp = e['fp']
            L.append(f"| {name} | {lab} | {e['k']}/{P[pk]['all|all']['n']} | [{cp[0]:.3f}, {cp[1]:.3f}] | {fp['point']:.3f} [{fp['ci'][0]:.3f}, {fp['ci'][1]:.3f}] | {fp['n_facilities']} |")
        else:
            x = fn(A[gk]); c = x['cp']; u = x['cluster']
            L.append(f"| {name} | {lab} | {c['k']}/{c['n']} | [{c['lo']:.3f}, {c['hi']:.3f}] | {u['mean']:.3f} [{u['lo']:.3f}, {u['hi']:.3f}] | {u['n_facilities']} |")
open(os.path.join(ROOT, 'manuscript', 'etarget_2026', 'si_table_s8.md'), 'w').write('\n'.join(L) + '\n')
print('ok')
