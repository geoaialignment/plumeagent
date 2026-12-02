"""Domain figures for the landfill attribution paper (v21): what the physical model, the detector and the attribution tool produce.

fig_domain.png (main text): (a) MicroHH LES column of the 275 m area source (library u2.80_s1, snapshot 7, emission rate 2785 kg/h:
  the smallest table rate, 150-12,000 kg/h, at which the detector returned a qualifying instance, cluster > 13, for this draw) placed on the 60 m EMIT grid with the 1.9 km fetch crop; (b) the released MAPL-EMIT detector
  (Batchu et al., 2026) on that plume injected into a real EMIT radiance window (the tool-calibration background whose scene precision
  is closest to the median, as in the earlier domain figure), with instance outlines (cluster > 13) and heads; (c) the head vectors of
  the LES-derived law in wind coordinates (all 1,777 detected injections) against the fitted law's 1- and 2-sigma ellipses and the
  wind-tercile means; (d) along-wind densities of the three laws and Eq. (1) for a head on the wind axis of a point source (median R_s).
fig_application.png (main text): the attribution tool on the held-out real detections. (a-c) Pinto, the study landfill with the most
  held-out heads (3), one panel per overpass: Eq. (1) evaluated on a grid for that overpass's ERA5 wind (fitted model, outline prior),
  the OSM outline, the 500 m circle, the detector's plume outline and head with its probability. (d) every held-out head at the 13
  distinct landfills (19; a study landfill that is also a fitted landfill is counted once): probability against distance to the outline, by the outcome of the two distance rules.
figS_sudokwon.png (SI): Sudokwon (Republic of Korea): outline, active cell 3-1 and 2 km region; the 16 EMIT scenes by date and local
  solar time with the 10-14 h window and the aggregate-flag share of cell 3-1; no qualifying head in any scene.
Inputs: data/les, data/interim/physical_basis/pb1 (via osse.twin_vectors), efit_pb4c_head_1014.json, research/real_application/20261103,
  data/interim/real_application (targets, runs), research/physical_basis/20261102/pb6_sudokwon.json. Panel (b) runs the detector once
  through Earth Engine and caches the fields in data/interim/etarget4/fig_domain_cache.npz.
"""
import datetime as dt, glob, json, os, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Ellipse, Rectangle, Circle, Polygon as MPoly
from shapely.geometry import shape

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ('src', 'experiments/rule_arm_osse', 'experiments/physical_basis', 'experiments/agent_study', 'experiments/etarget'):
    sys.path.insert(0, os.path.join(ROOT, p))
OUT = os.path.join(ROOT, 'manuscript', 'etarget_2026', 'figures'); os.makedirs(OUT, exist_ok=True)
CD = os.path.join(ROOT, 'data', 'interim', 'etarget4'); os.makedirs(CD, exist_ok=True)
FITP = os.path.join(ROOT, 'research', 'rule_arm_osse', '20261103', 'efit_pb4c_head_1014.json')
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 9.5,
                     'axes.labelweight': 'bold', 'axes.labelsize': 11, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5, 'savefig.dpi': 300,
                     'axes.spines.top': False, 'axes.spines.right': False})
SNAP, PIX, HALF = 7, 60.0, 2.4
Q_SHOW = float(np.geomspace(150.0, 12000.0, 7)[4])   # 2785 kg/h; rates 646 and 1342 gave no qualifying instance
CASE = os.path.join(ROOT, 'data', 'les', 'library_40m', 'u2.80_s1')


def label(ax, s):
    ax.text(0.02, 0.97, s, transform=ax.transAxes, fontweight='bold', fontsize=12, va='top', ha='left',
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))


def detector_fields():
    p = os.path.join(CD, f'fig_domain_Q{int(round(Q_SHOW))}.npz')
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return z['inj'], z['enh'], list(z['inst']), tuple(z['src']), int(z['deg']), str(z['bgkey'])
    from mapl_twin.agent_tools import les as L, injection as I, observation as O
    from make_domain_figures import detector_run
    old = np.load(os.path.join(ROOT, 'manuscript', 'domain_agent_2026', 'figures', 'domain_cache.npz'), allow_pickle=True)
    deg = int(old['deg'])
    AS = os.path.join(ROOT, 'data', 'interim', 'agent_study')
    bgs = json.load(open(os.path.join(AS, 'tables', 'backgrounds.json')))[:6]
    med = np.median([b['sigma'] for b in bgs]); b = min(bgs, key=lambda x: abs(x['sigma'] - med)); r = b['row']
    w = O.fetch_window(r['l1b_asset'], r['crs'], r['transform'], float(r['lat']), float(r['lon']), key='fig_bg_ar')
    a, t, dx = L.columns(CASE, 'ar'); src = L.source_index(CASE)
    inj = I.kg_m2_to_ppm_m(I.place_column(a[SNAP] * Q_SHOW / 3600.0, dx, src, O.N, O.source_pixel(w), deg))
    rad = I.inject(w.rad, w.valid, inj, w.sza, w.vza)
    enh, inst = detector_run(w, rad, 300.0)
    inst = [{'mask': i['mask'], 'head': i['head'], 'cluster': i['cluster']} for i in inst]
    np.savez_compressed(p, inj=inj, enh=enh, inst=np.array(inst, dtype=object), src=np.array(O.source_pixel(w)), deg=deg, bgkey=b['key'])
    return inj, enh, inst, tuple(O.source_pixel(w)), deg, b['key']


def km_extent(src, n):
    r0, c0 = src
    return [(-c0 - 0.5) * PIX / 1e3, (n - c0 - 0.5) * PIX / 1e3, (r0 - n + 0.5) * PIX / 1e3, (r0 + 0.5) * PIX / 1e3]


def fig_domain():
    import et_generate as G
    P = G.POOLED; b, sa, sc, pi = P['b_m'], P['sigma_a_m'], P['sigma_c_m'], P['pi']
    TW = G.TW
    inj, enh, inst, src, deg, bgkey = detector_fields()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.9))
    ext = km_extent(src, inj.shape[0])
    side = 0.275
    for k, ax in enumerate(axs[0]):
        ax.set_facecolor('0.88')
        if k == 0:
            f = np.ma.masked_less(inj, 30.0)
            im = ax.imshow(f, extent=ext, norm=LogNorm(30, max(1e3, float(f.max()))), cmap='viridis', origin='upper')
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label('Column enhancement (ppm m)', fontweight='bold')
            ax.set_title(f'MicroHH LES, 275 m area source, {Q_SHOW:,.0f} kg h$^{{-1}}$')
        else:
            f = np.ma.masked_less(enh, 1.0)
            im = ax.imshow(f, extent=ext, cmap='magma', vmin=0, vmax=max(5.0, float(np.nanpercentile(enh, 99.9))), origin='upper')
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label('MAPL-EMIT enhancement (model units)', fontweight='bold')
            for i in inst:
                if i['cluster'] <= 13:
                    continue
                ax.contour(np.asarray(i['mask'], float), levels=[0.5], colors='white', linewidths=0.8, extent=ext, origin='upper')
                y, x = i['head']
                hx, hy = (x - src[1]) * PIX / 1e3, (src[0] - y) * PIX / 1e3
                ax.plot(hx, hy, 'x', color='#00B5E2', ms=8, mew=2)
                if -HALF < hx < HALF and -HALF < hy < HALF:
                    ax.annotate(f'head {hx * 1e3:.0f} m downwind', (hx, hy), (hx - 0.6, hy - 0.75), color='k', fontsize=8.5,
                                fontweight='bold', arrowprops=dict(arrowstyle='-', color='k', lw=0.6))
            ax.set_title('MAPL-EMIT on the injected EMIT scene')
        ax.add_patch(Rectangle((-side / 2, -side / 2), side, side, fill=False, ec='white', lw=1.2))
        ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF); ax.set_aspect('equal')
        ax.set_xlabel('Easting from source (km)'); ax.set_ylabel('Northing from source (km)')
        label(ax, '(a)' if k == 0 else '(b)')
    ax = axs[1, 0]
    winds = sorted(TW)
    cols = plt.cm.cividis(np.linspace(0.05, 0.9, len(winds)))
    for u, c in zip(winds, cols):
        v = TW[u]; ax.scatter(v[:, 0], v[:, 1], s=4, color=c, alpha=0.6, lw=0, label=f'{u:.2f}')
    for k_, ls in ((1, '-'), (2, '--')):
        ax.add_patch(Ellipse((b, 0), 2 * k_ * sa, 2 * k_ * sc, fill=False, ec='#D55E00', lw=1.6, ls=ls))
    F = json.load(open(FITP))
    for k_ in range(3):
        t = F[f'tertile_{k_}']
        ax.plot(t['b_m'], 0, marker='D', color='#009E73', ms=5, mec='k', mew=0.4, label='wind-tercile offsets' if k_ == 0 else None)
    ax.plot(b, 0, marker='o', color='#D55E00', ms=5, label='fitted law, 1σ and 2σ')
    ax.axhline(0, color='0.5', lw=0.5); ax.axvline(0, color='0.5', lw=0.5)
    ax.set_xlim(-700, 2300); ax.set_ylim(-1000, 1900); ax.set_aspect('equal')
    ax.set_xlabel('Along-wind offset of head (m)'); ax.set_ylabel('Cross-wind offset (m)')
    lg = ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), fontsize=6.8, markerscale=1.0, frameon=False, ncol=2, columnspacing=0.5, handletextpad=0.2,
                   title='LES-derived heads by 10 m wind (m s$^{-1}$)', title_fontsize=7)
    for h in lg.legend_handles[:len(winds)]:
        h.set_sizes([18])
    label(ax, '(c)')
    ax = axs[1, 1]
    x = np.linspace(-1500, 3000, 600)
    allv = np.concatenate([TW[u][:, 0] for u in winds])
    ax.hist(allv, bins=np.arange(-1500, 3001, 100), density=True, color='0.75', label='LES-derived law')
    g = lambda m, s: np.exp(-(x - m) ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi))
    ax.plot(x, g(b, sa), color='#D55E00', lw=1.8, label='fitted law')
    for k_ in range(3):
        t = F[f'tertile_{k_}']; ax.plot(x, g(t['b_m'], t['sigma_a_m']), color='#009E73', lw=1.0, ls='--', label='wind-tercile law' if k_ == 0 else None)
    ax.set_xlabel('Along-wind offset of head (m)'); ax.set_ylabel('Density (km$^{-1}$)')
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v * 1e3:.1f}'))
    ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
    thr = json.load(open(os.path.join(ROOT, 'research', 'etarget3', '20261107', 'threshold.json')))
    A = thr['R_s_km2'][1] * 1e6
    fz = np.exp(-(x - b) ** 2 / (2 * sa ** 2)) / (2 * np.pi * sa * sc)
    beta = (1 - pi) * fz / ((1 - pi) * fz + pi / A)
    ax2.plot(x, beta, color='#0072B2', lw=1.6, label='β, Eq. (1)')
    ax2.axhline(0.90, color='#0072B2', lw=0.8, ls=':')
    xt = thr['beta_090_distance_m'][1]
    ax2.axvline(xt, color='#0072B2', lw=0.8, ls=':')
    ax2.text(xt + 250, 0.97, f'β = 0.90 at {xt / 1e3:.2f} km', color='#0072B2', fontsize=8, va='center')
    ax2.set_ylim(0, 1.05); ax2.set_ylabel('β for a head on the wind axis', fontweight='bold', color='#0072B2')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='center right', bbox_to_anchor=(1.0, 0.32), fontsize=7.5, frameon=False)
    label(ax, '(d)')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_domain.png')); plt.close(fig)
    return {'bgkey': bgkey, 'deg': deg, 'heads_km': [float(np.hypot((i['head'][1] - src[1]) * PIX, (src[0] - i['head'][0]) * PIX) / 1e3)
                                                    for i in inst if i['cluster'] > 13], 'n_les_vectors': int(len(allv)), 'beta090_m': xt}


def fig_application():
    import efit as E
    from osse import beta
    RA = json.load(open(os.path.join(ROOT, 'research', 'real_application', '20261103', 'ra_result.json')))
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    P = json.load(open(FITP))['pooled']; mu, S = np.array([P['b_m'], 0.0]), np.diag([P['sigma_a_m'] ** 2, P['sigma_c_m'] ** 2])
    sid = 'z25_40.2636_-3.6316'
    g = shape(T[sid]['outline_utm']); C = np.array(g.centroid.coords[0])
    runs = sorted(glob.glob(os.path.join(ROOT, 'data', 'interim', 'real_application', 'runs', sid + '__*.json')))
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.38, wspace=0.12)
    eps = E.EPS[:2000]; H = 2500.0; n = 121
    xs = np.linspace(C[0] - H, C[0] + H, n); ys = np.linspace(C[1] - H, C[1] + H, n)
    XX, YY = np.meshgrid(xs, ys); grid = np.stack([XX.ravel(), YY.ravel()], 1)
    rec = []
    for k, f in enumerate(runs):
        r = json.load(open(f))
        q = [i for i in r['instances'] if i['cluster_size'] > 13 and i['dist_to_outline_m'] <= 2000]
        i = q[0]
        s = E.Site(sid, {'outline_utm': T[sid]['outline_utm'], 'plumes': [{'head_xy': z.tolist(), 'u10': i['u10'], 'v10': i['v10']} for z in grid]},
                   np.random.default_rng(20261103))
        B = beta(s, s.Z, s.d, s.X[:2000], mu, S, P['pi'], eps).reshape(n, n)
        hb = [h for h in RA['heads'] if h['site'] == sid and h['overpass'].endswith(os.path.basename(f)[len(sid) + 2:-5])][0]['pda_head']
        ax = fig.add_subplot(gs[0, k])
        cs = ax.contourf((XX - C[0]) / 1e3, (YY - C[1]) / 1e3, B, levels=[0, 0.33, 0.66, 0.9, 0.99, 1.0001],
                         colors=['#f7fbff', '#c6dbef', '#6baed6', '#2171b5', '#08306b'])
        for poly in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
            xy = (np.asarray(poly.exterior.coords) - C) / 1e3; ax.plot(xy[:, 0], xy[:, 1], color='#D55E00', lw=1.4)
        ax.add_patch(Circle((0, 0), 0.5, fill=False, ec='k', ls='--', lw=0.9))
        hull = (np.asarray(i['hull_mask_xy']) - C) / 1e3
        ax.add_patch(MPoly(hull, closed=True, fill=False, ec='#CC79A7', lw=1.2, ls='--'))
        hx, hy = (np.asarray(i['head_xy']) - C) / 1e3
        ax.plot(hx, hy, 'X', color='k', mec='white', mew=0.8, ms=10)
        ax.text(hx + 0.12, hy - 0.42, f'β = {hb:.2f}', fontsize=9, fontweight='bold', bbox=dict(fc='white', ec='none', alpha=0.85, pad=1))
        u, v = i['u10'], i['v10']; sp = np.hypot(u, v)
        ax.annotate('', (-1.5 + 0.7 * u / sp, -1.6 + 0.7 * v / sp), (-1.5, -1.6), arrowprops=dict(arrowstyle='-|>', color='k', lw=1.4))
        ax.text(-2.35, -2.35, f'wind {sp:.1f} m s$^{{-1}}$', fontsize=8)
        day = os.path.basename(f).split('_RAD_001_')[1][:8]
        ax.set_title(f'{day[:4]}-{day[4:6]}-{day[6:]}')
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_aspect('equal')
        ax.set_xlabel('Easting (km)')
        if k == 0:
            ax.set_ylabel('Northing (km)')
        else:
            ax.set_yticklabels([])
        label(ax, '(' + 'abc'[k] + ')')
        rec.append({'overpass': os.path.basename(f), 'beta_head': hb, 'u10': float(sp)})
    cax = fig.add_axes([0.92, 0.56, 0.015, 0.32]); cb = fig.colorbar(cs, cax=cax)
    cb.set_label('β', fontweight='bold'); cb.set_ticks([0, 0.33, 0.66, 0.9, 0.99])
    ax = fig.add_subplot(gs[1, :])
    sty = {(1.0, 1.0): ('o', '#0072B2', 'both distance rules attribute'), (0.0, 1.0): ('s', '#009E73', 'inside outline only'),
           (1.0, 0.0): ('^', '#E69F00', '500 m rule only'), (0.0, 0.0): ('X', '#D55E00', 'neither distance rule')}
    seen = set(); rng = np.random.default_rng(7)
    dup = {k for k, v in T.items() if v.get('also_tier_i')}      # a study landfill that is also a fitted landfill is counted once
    HD = [h for h in RA['heads'] if h['site'] not in dup]
    for h in sorted(HD, key=lambda h: (h['fixed'], h['outline'])):
        m, c, lab = sty[(h['fixed'], h['outline'])]
        xj = h['dist_to_outline_m'] if h['dist_to_outline_m'] > 0 else -rng.uniform(3, 17)
        ax.scatter(xj, h['pda_head'], marker=m, s=55, color=c, edgecolor='k', lw=0.4,
                   label=lab if lab not in seen else None, zorder=3)
        seen.add(lab)
    ax.axhline(0.90, color='0.4', ls=':', lw=0.8); ax.text(330, 0.915, 'very likely (0.90)', fontsize=8, color='0.3')
    ax.set_xlabel('Distance of head from outline (m)'); ax.set_ylabel('β (attribution probability)')
    ax.set_xlim(-25, 380); ax.set_ylim(0.3, 1.04)
    ax.axvspan(-25, 0, color='0.92', lw=0); ax.text(-12, 0.33, 'inside\noutline', ha='center', fontsize=7.5)
    ax.legend(loc='lower left', bbox_to_anchor=(0.1, 0.0), fontsize=8, frameon=False)
    ax.text(0.985, 0.04, '(d)', transform=ax.transAxes, fontweight='bold', fontsize=12, ha='right')
    fig.savefig(os.path.join(OUT, 'fig_application.png'), bbox_inches='tight'); plt.close(fig)
    return {'pinto': rec, 'n_heads_distinct_sites': len(HD), 'n_sites': len({h['site'] for h in HD}),
            'beta_min': min(h['pda_head'] for h in HD), 'n_beta_ge_090': sum(h['pda_head'] >= 0.90 for h in HD),
            'rules': {f'{int(f)}{int(o)}': sum((h['fixed'], h['outline']) == (f, o) for h in HD) for f in (0.0, 1.0) for o in (0.0, 1.0)}}


def fig_sudokwon():
    D = json.load(open(os.path.join(ROOT, 'research', 'physical_basis', '20261102', 'pb6_sudokwon.json')))
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))['sudokwon_whole_site']
    site, cell = shape(T['outline_utm']), shape(T['zone_31_utm'])
    C = np.array(cell.centroid.coords[0])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={'width_ratios': [1, 1.35]})
    ax = axs[0]
    reg = site.buffer(2000.0, 64)
    for geom, kw, lab in ((reg, dict(color='0.6', ls='--', lw=0.9), 'within 2 km of the site'), (site, dict(color='k', lw=1.0), 'site outline (OSM)'),
                          (cell, dict(color='#D55E00', lw=1.8), 'active cell 3-1')):
        for j, poly in enumerate(geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]):
            xy = (np.asarray(poly.exterior.coords) - C) / 1e3; ax.plot(xy[:, 0], xy[:, 1], label=lab if j == 0 else None, **kw)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.02), fontsize=7.5, frameon=False, ncol=1)
    ax.set_ylim(-5.6, 3.4)
    ax.set_aspect('equal'); ax.set_xlabel('Easting (km)'); ax.set_ylabel('Northing (km)'); label(ax, '(a)')
    ax = axs[1]
    ax.axhspan(10, 14, color='#56B4E9', alpha=0.18, lw=0)
    for s in D['scenes']:
        t = dt.datetime.fromisoformat(s['utc']); fl = s['S3_mask'].get('Aggregate Flag') if isinstance(s.get('S3_mask'), dict) else None
        fc = '#0072B2' if (fl is not None and fl == 0.0 and s['S2_in_window'] and s['centre_pixel_valid']) else 'white'
        ax.scatter(t, s['lst_h'], s=50, marker='o', facecolor=fc, edgecolor='k', lw=0.8, zorder=3)
    ax.set_ylim(8.5, 15.8); ax.set_ylabel('Local solar time (h)'); ax.set_xlabel('EMIT overpass date')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    label(ax, '(b)')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figS_sudokwon.png')); plt.close(fig)
    ok = [s for s in D['scenes'] if s['S2_in_window'] and s['centre_pixel_valid'] and isinstance(s.get('S3_mask'), dict)
          and s['S3_mask'].get('Aggregate Flag') == 0.0]
    return {'n_scenes': len(D['scenes']), 'n_window': sum(s['S2_in_window'] for s in D['scenes']), 'n_clear_in_window': len(ok),
            'n_with_heads_2km': sum(bool(s['S4_instances_within_2km_of_site']) for s in D['scenes']),
            'cell_area_km2': D['c31_area_km2'], 'site_area_km2': D['site_area_km2']}


if __name__ == '__main__':
    out = {'domain': fig_domain(), 'application': fig_application(), 'sudokwon': fig_sudokwon()}
    json.dump(out, open(os.path.join(CD, 'figure_numbers.json'), 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
