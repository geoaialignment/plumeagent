"""Domain figures: the plume fields the tools simulate and what the released MAPL-EMIT detector returns on real EMIT scenes.

Figure 2 (LES plumes). One snapshot (index 7 after spin-up) of the point-source column for the four plume models at U10 ≈ 2.8 m/s:
library (MicroHH, z_i 1200 m), case cells at z_i 448 and 2591 m (MicroHH, H 171 W m-2) and the independent-code WRF-LES truth
(Gorroño et al., run ugeo_4ms5, U10 2.90 m/s, z_i ≈ 650 m). Top row: native LES grid; bottom row: the same column after the tools'
placement on the 60 m EMIT grid with the 1.9 km fetch crop (injection.place_column). Q = 1000 kg/h for all panels.
Figure 3 (detector). (a, b) A library plume (u2.80, seed 1, same snapshot, Q = 1342 kg/h, the table Q point nearest 1000 kg/h... see
Q_SHOW) injected into the tool-calibration background whose scene precision is closest to the median of the table backgrounds,
plume directed east: injected enhancement and the detector output with instance outlines, instance origins, the source and the
300/500 m association radii. (c, d) Real catalog facilities, chosen by rule: for oil and gas and for landfills, the detected instance
(cluster > 13, origin within 2 km) with the largest integrated enhancement among the pre-cut-off windows; ERA5 10 m wind arrow.
Instance origins are drawn from MAPL's head point in pixel-centre convention.
Figure 3 is drawn over a hillshade of the SRTM 1 arc-second DEM (USGS/SRTMGL1_003 via Earth Engine; NASA JPL, public domain;
Farr et al., 2007) on the window's UTM grid at 30 m, lit from azimuth 315 deg and altitude 45 deg without vertical exaggeration
(matplotlib LightSource). Detector enhancement below DET_MIN model units and injected enhancement below 30 ppm m are transparent; detector enhancement
opacity rises linearly from 0.3 at DET_MIN to 0.95 at the colour-scale maximum, so weak enhancement does not hide the terrain.
Fields are cached in figures/domain_cache.npz and the DEM in figures/dem_cache.npz so the figure can be redrawn without refetching.
Run: MAPL_TILE_BATCH=16 envs/mapl/bin/python experiments/agent_study/make_domain_figures.py
"""
import glob, hashlib, json, os, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LightSource
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mapl_twin.agent_tools import les as L, gorrono as G, injection as I, observation as O

AS = os.path.join(ROOT, 'data', 'interim', 'agent_study')
OUT = os.path.join(ROOT, 'manuscript', 'domain_agent_2026', 'figures')
CACHE = os.path.join(OUT, 'domain_cache.npz')
DEM_CACHE = os.path.join(OUT, 'dem_cache.npz')
DET_MIN = 1.0               # detector enhancement (model units) below which the hillshade shows through
DEM_RES, DEM_HALF = 30.0, 2550.0
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'axes.labelweight': 'bold', 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'legend.fontsize': 9, 'figure.dpi': 150, 'savefig.dpi': 300})
SNAP, Q_LES = 7, 1000.0
Q_SHOW = 1341.641            # table Q point (kg/h) used for the injected example
PIX = 60.0


def ppm(col_kg_m2_per_kgs, q_kg_h):
    return I.kg_m2_to_ppm_m(col_kg_m2_per_kgs * q_kg_h / 3600.0)


def east_angle():
    """downwind_deg that sends a plume toward +col (east) in place_column, found numerically."""
    a, t, dx = L.columns(os.path.join(ROOT, 'data', 'les', 'library_40m', 'u2.80_s1'), 'pt')
    src = L.source_index(os.path.join(ROOT, 'data', 'les', 'library_40m', 'u2.80_s1'))
    best = None
    for deg in (0, 90, 180, 270):
        e = I.place_column(a[SNAP], dx, src, 160, (80.0, 80.0), deg)
        r, c = np.nonzero(e > e.max() * 0.05)
        score = (c.mean() - 80) - abs(r.mean() - 80)
        best = max(best or (-1e9, None), (score, deg))
    return best[1]


def les_panels():
    specs = [('Library ($z_i$ 1200 m)', ('les', 'library_40m/u2.80_s1')),
             ('Case cell ($z_i$ 448 m)', ('les', 'case_cells/c_u2.80_H171_z448_s1')),
             ('Case cell ($z_i$ 2591 m)', ('les', 'case_cells/c_u2.80_H171_z2591_s1')),
             ('WRF-LES truth ($z_i$ ≈ 650 m)', ('gor', 'ugeo_4ms5'))]
    deg = east_angle()
    out = []
    for lab, (kind, key) in specs:
        if kind == 'les':
            d = os.path.join(ROOT, 'data', 'les', key)
            a, t, dx = L.columns(d, 'pt'); col = a[SNAP]; src = L.source_index(d)
        else:
            col, src, dx = G.column({'run': key, 'tracer': 'plume1', 'snapshot': SNAP})
        emit = I.place_column(col, dx, src, 160, (80.0, 80.0), deg)
        out.append((lab, ppm(col, Q_LES), src, dx, ppm(emit, 1.0) if False else I.kg_m2_to_ppm_m(emit * Q_LES / 3600.0)))
    return out, deg


def detector_run(w, rad, radius_m):
    inf = O._inference()
    mask = w.valid.astype(np.uint8)[..., None]
    enh, _, _, _, dedup = inf.run_inference(l1b_radiance=rad, sun_zenith=w.sza, sensor_zenith=w.vza, crosstrack_ids=w.xtrack,
                                            epsg=w.crs, geotransform=(w.x0, w.sx, 0.0, w.y0, 0.0, w.sy), mask=mask,
                                            window_fn=np.hanning)
    inst = []
    for p in dedup or []:
        m = np.zeros(enh.shape[:2], bool)
        bx0, by0, bx1, by1 = p.plume_bbox_px
        bm = p.binary_mask.astype(bool)
        m[by0:by0 + bm.shape[0], bx0:bx0 + bm.shape[1]] = bm[:max(0, min(bm.shape[0], m.shape[0] - by0)),
                                                              :max(0, min(bm.shape[1], m.shape[1] - bx0))]
        inst.append({'mask': m, 'head': (float(p.head_point_px.y), float(p.head_point_px.x)), 'cluster': int(p.cluster_size)})
    return np.asarray(enh)[..., 0] if np.ndim(enh) == 3 else np.asarray(enh), inst


def panel_location(p, bgkey):
    """(crs, lat, lon) of the window centre (source or pseudo-source) of a detector panel."""
    if p.get('case'):
        c = json.load(open(os.path.join(AS, 'cases', p['case'] + '.json')))
        o = [x for x in c['overpasses'] if x['op_id'] == p['op']][0]
        return o['crs'], float(o['lat']), float(o['lon'])
    r = [b for b in json.load(open(os.path.join(AS, 'tables', 'backgrounds.json'))) if b['key'] == bgkey][0]['row']
    return r['crs'], float(r['lat']), float(r['lon'])


def dem_hillshade(crs, lat, lon):
    """SRTM elevation on a north-up UTM grid centred on the source (DEM_HALF each side, DEM_RES spacing) and its hillshade."""
    import pyproj
    ee = O._ee()
    xs, ys = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(lon, lat)
    n = int(2 * DEM_HALF / DEM_RES)
    grid = {'crsCode': crs, 'affineTransform': {'scaleX': DEM_RES, 'shearX': 0, 'translateX': xs - DEM_HALF, 'shearY': 0,
                                                'scaleY': -DEM_RES, 'translateY': ys + DEM_HALF}, 'dimensions': {'width': n, 'height': n}}
    z = ee.data.computePixels({'expression': ee.Image('USGS/SRTMGL1_003').select('elevation'), 'fileFormat': 'NUMPY_NDARRAY',
                               'grid': grid})['elevation'].astype(float)
    hs = LightSource(azdeg=315, altdeg=45).hillshade(z, vert_exag=1.0, dx=DEM_RES, dy=DEM_RES)
    return z, hs


def detector_panels(deg):
    bgs = json.load(open(os.path.join(AS, 'tables', 'backgrounds.json')))[:6]
    med = np.median([b['sigma'] for b in bgs])
    b = min(bgs, key=lambda x: abs(x['sigma'] - med))
    r = b['row']
    w = O.fetch_window(r['l1b_asset'], r['crs'], r['transform'], float(r['lat']), float(r['lon']), key='fig_bg')
    a, t, dx = L.columns(os.path.join(ROOT, 'data', 'les', 'library_40m', 'u2.80_s1'), 'pt')
    src = L.source_index(os.path.join(ROOT, 'data', 'les', 'library_40m', 'u2.80_s1'))
    inj = I.kg_m2_to_ppm_m(I.place_column(a[SNAP] * Q_SHOW / 3600.0, dx, src, O.N, O.source_pixel(w), deg))
    rad = I.inject(w.rad, w.valid, inj, w.sza, w.vza)
    enh, inst = detector_run(w, rad, 300.0)
    panels = [{'title': f'Injected LES plume, {Q_SHOW:.0f} kg h$^{{-1}}$', 'field': inj, 'kind': 'inj', 'src': O.source_pixel(w)},
              {'title': 'Detector enhancement', 'field': enh, 'kind': 'det', 'src': O.source_pixel(w), 'inst': inst, 'radii': (300, 500),
               'wind': None, 'plume_dir_east': True}]
    # real facilities by rule
    best = {}
    for f in sorted(glob.glob(os.path.join(AS, 'cases', 'C-*.json'))):
        c = json.load(open(f))
        if c['sector'] not in ('og', 'landfill'):
            continue
        for o in c['overpasses']:
            k = hashlib.sha256(json.dumps([o['op_id'], o['truth']], sort_keys=True).encode()).hexdigest()[:20]
            p = os.path.join(AS, 'cache', 'scenes_full', k + '.json')
            if not os.path.exists(p):
                continue
            for i in json.load(open(p))['instances']:
                if i['cluster_size'] > 13 and i['origin_dist_m'] <= 2000:
                    if c['sector'] not in best or i['ime_v4_oc'] > best[c['sector']][0]:
                        best[c['sector']] = (i['ime_v4_oc'], c, o)
    for sec, lab in (('og', 'Oil and gas site'), ('landfill', 'Landfill')):
        _, c, o = best[sec]
        w = O.fetch_window(o['l1b_asset'], o['crs'], o['transform'], o['lat'], o['lon'], key='fig_' + o['op_id'])
        enh, inst = detector_run(w, w.rad, c['radius_m'])
        u, v = json.load(open(os.path.join(AS, 'sealed', c['case_id'] + '.json')))['pre_wind'][o['op_id']]
        panels.append({'title': f"{lab} (real scene)", 'field': enh, 'kind': 'det', 'src': O.source_pixel(w), 'inst': inst,
                       'radii': (c['radius_m'],), 'wind': (u, v), 'case': c['case_id'], 'op': o['op_id'], 'u10': o['ledger']['U10']})
    return panels, b['key']


def main():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        les, deg, det, bgkey = list(z['les']), int(z['deg']), list(z['det']), str(z['bgkey'])
    else:
        les, deg = les_panels()
        det, bgkey = detector_panels(deg)
        np.savez_compressed(CACHE, les=np.array(les, dtype=object), deg=deg, det=np.array(det, dtype=object), bgkey=bgkey)
    for p in det:   # panel titles cached before 2026-10-18 used 'MAPL-EMIT output'; the caption's name is 'Detector enhancement'
        if p.get('title') == 'MAPL-EMIT output':
            p['title'] = 'Detector enhancement'
    meta = {'deg_east': deg, 'background': bgkey, 'real': [{k: p.get(k) for k in ('case', 'op', 'u10', 'radii')} for p in det[2:]]}

    # ---- LES plume figure -------------------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(2, 4, figsize=(12.5, 4.3), sharex=True, sharey=True, constrained_layout=True)
    norm = LogNorm(vmin=30, vmax=3000)
    for j, (lab, col, src, dx, emit) in enumerate(les):
        ny, nx = col.shape
        x = (np.arange(nx) - src[1]) * dx / 1000.0; y = (np.arange(ny) - src[0]) * dx / 1000.0
        im = ax[0, j].pcolormesh(x, y, np.where(col > 30, col, np.nan), norm=norm, cmap='viridis', shading='nearest')
        ax[0, j].axvline(1.9, color='#b2182b', ls='--', lw=0.9)
        ax[0, j].set_xlim(-0.4, 2.2); ax[0, j].set_ylim(-0.8, 0.8); ax[0, j].set_aspect('equal')
        ax[0, j].set_title(lab, fontsize=10, fontweight='bold')
        e = emit; c0 = 80.0
        xe = (np.arange(e.shape[1]) - c0) * PIX / 1000.0; ye = (np.arange(e.shape[0]) - c0) * PIX / 1000.0
        ax[1, j].pcolormesh(xe, ye, np.where(e > 30, e, np.nan), norm=norm, cmap='viridis', shading='nearest')
        ax[1, j].set_xlim(-0.4, 2.2); ax[1, j].set_ylim(-0.8, 0.8); ax[1, j].set_aspect('equal')
    for i, lab in enumerate(('LES grid', 'EMIT 60 m grid')):
        ax[i, 0].set_ylabel(f'{lab}\nCross-wind (km)', labelpad=4)
    for j in range(4):
        ax[1, j].set_xlabel('Downwind distance (km)', labelpad=4)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01)
    cb.set_label('Methane column enhancement (ppm m)', fontweight='bold')
    for k, a_ in enumerate(ax.flat):
        a_.text(0.03, 0.85, 'abcdefgh'[k], transform=a_.transAxes, fontweight='bold', fontsize=11, color='k')
    fig.savefig(os.path.join(OUT, 'fig2_les_plumes.png'), bbox_inches='tight'); fig.savefig(os.path.join(OUT, 'fig2_les_plumes.pdf'), bbox_inches='tight')
    plt.close(fig)

    # ---- detector figure --------------------------------------------------------------------------------------------------------
    if os.path.exists(DEM_CACHE):
        dz = np.load(DEM_CACHE, allow_pickle=True); dems = list(dz['dems'])
    else:
        dems = [dem_hillshade(*panel_location(p, bgkey)) for p in det]
        np.savez_compressed(DEM_CACHE, dems=np.array(dems, dtype=object))
    meta['dem'] = [{'elev_min_m': float(np.nanmin(np.asarray(z, float))), 'elev_max_m': float(np.nanmax(np.asarray(z, float)))} for z, _ in dems]
    fig, ax = plt.subplots(1, 4, figsize=(13.0, 3.9))
    half = 40   # pixels shown on each side of the source (2.4 km)
    dk = DEM_HALF / 1000.0
    for j, p in enumerate(det):
        ax[j].imshow(np.asarray(dems[j][1], dtype=float), cmap='gray', vmin=0, vmax=1, extent=[-dk, dk, -dk, dk], interpolation='bilinear')
        f = p['field']; sr, sc = p['src']; r0, c0 = int(round(sr)), int(round(sc))
        sub = f[r0 - half:r0 + half + 1, c0 - half:c0 + half + 1]
        ext = [(c0 - half - 0.5 - sc) * PIX / 1000, (c0 + half + 0.5 - sc) * PIX / 1000,
               -(r0 + half + 0.5 - sr) * PIX / 1000, -(r0 - half - 0.5 - sr) * PIX / 1000]   # east, north (km)
        if p['kind'] == 'inj':
            im = ax[j].imshow(np.where(sub > 30, sub, np.nan), norm=LogNorm(30, 3000), cmap='viridis', extent=ext, alpha=0.9)
            cb = fig.colorbar(im, ax=ax[j], fraction=0.046, pad=0.02); cb.set_label('ppm m', fontweight='bold')
        else:
            vmax = np.nanpercentile(sub, 99.5) if np.isfinite(sub).any() else 1
            vmax = max(vmax, DET_MIN + 1e-6)
            alpha = np.where(sub >= DET_MIN, 0.3 + 0.65 * np.clip((sub - DET_MIN) / (vmax - DET_MIN), 0, 1), 0.0)
            im = ax[j].imshow(np.where(sub >= DET_MIN, sub, np.nan), cmap='magma', vmin=0, vmax=vmax, extent=ext, alpha=alpha)
            cb = fig.colorbar(im, ax=ax[j], fraction=0.046, pad=0.02); cb.set_label('Detector enhancement (model units)', fontweight='bold')
            for ins in p['inst']:
                hy, hx = ins['head']
                ex, ny = (hx - sc) * PIX / 1000, -(hy - sr) * PIX / 1000
                if abs(ex) > 2.4 or abs(ny) > 2.4:
                    continue
                m = ins['mask'][r0 - half:r0 + half + 1, c0 - half:c0 + half + 1]
                det_ = ins['cluster'] > 13
                if m.any():
                    ax[j].contour(m.astype(float), levels=[0.5], colors='c' if det_ else '#bdbdbd', linewidths=0.9,
                                  linestyles='solid' if det_ else 'dashed', extent=ext, origin='upper')
                ax[j].plot(ex, ny, marker='x' if det_ else 'o', color='c' if det_ else '#bdbdbd', mfc='none', ms=7, mew=2)
                ax[j].text(ex + 0.12, ny + 0.12, f"{ins['cluster']}/16", color='c' if det_ else '#bdbdbd', fontsize=8)
            for R in p['radii']:
                ax[j].add_patch(Circle((0, 0), R / 1000, fill=False, ec='k', ls='--', lw=0.9))
            if p.get('wind'):
                u, v = p['wind']; s = np.hypot(u, v)
                ax[j].annotate('', xy=(1.5 + 0.55 * u / s, -1.6 + 0.55 * v / s), xytext=(1.5, -1.6),
                               arrowprops=dict(arrowstyle='->', color='k', lw=1.5))
                ax[j].text(-2.25, -2.2, f"ERA5 wind {p['u10']:.1f} m s$^{{-1}}$", color='k', fontsize=8)
        ax[j].plot(0, 0, marker='*', color='w', mec='k', ms=10)
        ax[j].set_xlim(-2.4, 2.4); ax[j].set_ylim(-2.4, 2.4)
        ax[j].set_xlabel('Easting from source (km)', labelpad=4)
        ax[j].set_title(p['title'], fontsize=10, fontweight='bold')
        ax[j].text(0.03, 0.93, 'abcd'[j], transform=ax[j].transAxes, fontweight='bold', fontsize=11, color='k')
    ax[0].set_ylabel('Northing from source (km)', labelpad=4)
    fig.subplots_adjust(wspace=0.45)
    fig.savefig(os.path.join(OUT, 'fig3_detector_maps.png'), bbox_inches='tight'); fig.savefig(os.path.join(OUT, 'fig3_detector_maps.pdf'), bbox_inches='tight')
    plt.close(fig)
    json.dump(meta, open(os.path.join(OUT, 'domain_figure_meta.json'), 'w'), indent=1, default=str)
    print(json.dumps(meta, default=str))


if __name__ == '__main__':
    main()
