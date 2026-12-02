"""Manuscript figures for the landfill attribution paper, generated only from part1_factorial.json and part2_choices.json.
Style follows MAS2 matplotlib-quantitative-figure-policy (Times New Roman or serif fallback; bold axis labels; full-width 7.2 in).
Output: manuscript/etarget_2026/figures/fig{1,2,3}.png (300 dpi)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
D = os.path.join(ROOT, 'research', 'etarget2', '20261106')
OUT = os.path.join(ROOT, 'manuscript', 'etarget_2026', 'figures')
FONT = 'Times New Roman' if any('Times New Roman' in f.name for f in font_manager.fontManager.ttflist) else 'serif'
plt.rcParams.update({'font.family': FONT, 'font.size': 10, 'axes.labelsize': 12, 'axes.labelweight': 'bold',
                     'axes.titlesize': 12, 'axes.titleweight': 'bold', 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
                     'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
LAWS = [('R', 'Fitted law'), ('R3', 'Wind-tercile law'), ('T', 'LES-derived law')]
PIS = [('pi_0.009', '0.009'), ('pi_hat', '0.055'), ('pi_0.115', '0.115')]
COL = {'U': '#0072B2', 'AF': '#D55E00', 'R': '#0072B2', 'R3': '#009E73', 'T': '#D55E00'}


def fig1(P1):
    S = P1['strata']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for ax, (law, lab) in zip(axes, LAWS):
        for j, (kind, off, mk) in enumerate((('U', -0.12, 'o'), ('AF', 0.12, 's'))):
            for i, (pl, pn) in enumerate(PIS):
                d = S[f'law_pi_pos|{law}|{pl}|{kind}']['differences']['D - clim_hat']['brier_fp']
                ax.errorbar(i + off, d['point'], yerr=[[d['point'] - d['ci'][0]], [d['ci'][1] - d['point']]], fmt=mk, color=COL[kind],
                            ms=5, capsize=2.5, lw=1.2, label=('uniform source' if kind == 'U' else 'active-face source') if i == 0 else None)
        ax.axhline(0, color='0.3', lw=0.8)
        if law == 'R':  # the cell where the truth model equals the procedure's model (positive control)
            pc = S['law_pi_pos|R|pi_hat|U']['differences']['D - clim_hat']['brier_fp']['point']
            ax.plot(1 - 0.12, pc, 'o', mfc='none', mec='k', ms=10, mew=1.0)
            ax.annotate('positive\ncontrol', xy=(1 - 0.12, pc), xytext=(-34, -30), textcoords='offset points', fontsize=8.5,
                        ha='center', arrowprops=dict(arrowstyle='-', color='k', lw=0.7))
        ax.set_xticks(range(3)); ax.set_xticklabels([p for _, p in PIS]); ax.set_xlabel('Other-source share π')
        ax.set_title(lab, fontsize=10.5)
    axes[0].set_ylabel('Brier difference,\nprocedure − base rate')
    from matplotlib.lines import Line2D  # legend below the panels, markers without error bars, so it cannot be read as data (r21)
    hd = [Line2D([], [], ls='none', marker=mk, color=COL[kind], ms=5) for kind, mk in (('U', 'o'), ('AF', 's'))]
    fig.legend(hd, ['uniform source', 'active-face source'], frameon=False, loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(OUT, 'fig1.png')); plt.close(fig)


def fig2(P1):
    M = P1['mechanism']
    labs = ['<−250', '−250–0', '0–250', '250–500', '500–750', '750–1000', '1000–1500', '>1500']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    for law, lab in LAWS:
        m = M[f'{law}|U|along_wind_error_m']
        xs = [i for i in range(8) if str(i) in m and m[str(i)]['n_site_heads'] >= 20]
        ys = [m[str(i)]['share_beta_below_0.90'] for i in xs]
        ax.plot(xs, ys, '-o', color=COL[law], ms=4, lw=1.3, label=lab.split(' (')[0])
    ax.set_xticks(range(8)); ax.set_xticklabels(labs, rotation=45, ha='right')
    ax.set_xlabel('True along-wind displacement of head (m)'); ax.set_ylabel('Site heads with β < 0.90')
    ax.set_title('(a)', loc='left'); ax.legend(frameon=False, loc='upper left')
    ax = axes[1]
    winds = ['0.86', '1.79', '2.8', '4.26', '6.96']
    for law, lab in LAWS:
        m = M[f'{law}|U|u10_cell']
        ax.plot([float(w) for w in winds], [m[w]['share_beta_below_0.90'] for w in winds], '-o', color=COL[law], ms=4, lw=1.3)
    ax.set_xlabel('10 m wind speed (m s$^{-1}$)'); ax.set_ylabel('Site heads with β < 0.90')
    ax.set_title('(b)', loc='left')
    ax2 = ax.twinx(); ax2.spines['top'].set_visible(False)
    for law, lab in LAWS:
        m = M[f'{law}|U|u10_cell']
        ax2.plot([float(w) for w in winds], [m[w]['mean_along_wind_error_m'] for w in winds], '--', color=COL[law], lw=1.0, alpha=0.8)
    ax2.set_ylabel('Mean displacement of site heads (m)', fontsize=10.5, fontweight='bold')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2.png')); plt.close(fig)


def fig3(P1, P2):
    S = P1['strata']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    meth = [('D', 'procedure'), ('Df', 'procedure,\nflagged excluded'), ('always_attribute', 'always\nattribute'), ('clim_hat', 'base rate\n$1-\\hat{\\pi}$')]
    w = 0.25
    for k, (law, lab) in enumerate(LAWS):
        m = S[f'law_pi_pos|{law}|pi_hat|U']['methods']
        vals = [m[x]['brier_fp']['point'] for x, _ in meth]
        lo = [m[x]['brier_fp']['point'] - m[x]['brier_fp']['ci'][0] for x, _ in meth]
        hi = [m[x]['brier_fp']['ci'][1] - m[x]['brier_fp']['point'] for x, _ in meth]
        ax.bar(np.arange(4) + (k - 1) * w, vals, w, yerr=[lo, hi], color=COL[law], capsize=2, label=lab.split(' (')[0], error_kw={'lw': 0.8})
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in meth], fontsize=8.5)
    ax.set_ylabel('Brier score (π = 0.055, uniform)'); ax.set_title('(a)', loc='left'); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    B = P2['bridge_loss_vs_references']['groups']
    groups = [('haiku C r0', 'Haiku run 1'), ('haiku C r1', 'Haiku run 2'), ('haiku C r2', 'Haiku run 3'), ('luna C', 'gpt-6-luna')]
    for k, (law, col) in enumerate((('R', COL['R']), ('T', COL['T']))):
        for i, (g, gl) in enumerate(groups):
            d = B[g][law]['minus_climatological']
            ax.errorbar(i + (k - 0.5) * 0.25, d['point'], yerr=[[d['point'] - d['ci'][0]], [d['ci'][1] - d['point']]], fmt='o', color=col,
                        ms=4.5, capsize=2.5, lw=1.1, label=('fitted law' if law == 'R' else 'LES-derived law') if i == 0 else None)
    ax.axhline(0, color='0.3', lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([gl for _, gl in groups], fontsize=8.5)
    ax.set_ylabel('Agent − base-rate Brier score'); ax.set_title('(b)', loc='left'); ax.set_ylim(-0.055, 0.06)
    ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.55, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3.png')); plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    P1 = json.load(open(os.path.join(D, 'part1_factorial.json'))); P2 = json.load(open(os.path.join(D, 'part2_choices.json')))
    fig1(P1); fig2(P1); fig3(P1, P2)
    print('font', FONT, '->', OUT)
