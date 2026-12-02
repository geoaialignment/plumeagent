"""E-target step 2 (v2, after reviews D1 and Codex-D1): EMIT L2A mask v001 windows for every granule of every valid in-window overpass,
read remotely by byte range (remote_h5.py; PI rule 2026-11-04: no whole-granule downloads). Only the windows are stored.
Window (computational padding, C): the support's bounding box grown by 2.5 km. Heads lie in R_s (support + 2 km), so they are at least
500 m inside the box; raw pixel spacing is at most about 71 m (review D1), so the raw pixel nearest any head lies inside the stored raw
subset. Stored per granule: the GLT window (location/glt_x, glt_y) with its ortho offsets and geotransform, and raw-grid lat, lon and
the 'Aggregate Flag' band for the raw rows/columns the GLT window maps to.
Head lookup (et_generate):
- coverage (D: L2A User Guide Sect. 3.4.1, GLT one-based, 0 = no data): a head is observed by a granule when the GLT cell containing it
  is non-zero; a head observed by no granule of the overpass is 'not_observed';
- flag (④ head_flags.head_flag rule, D): the raw pixel nearest the head within the observing granule (local tangent plane, 111320
  cos(lat) and 110540 m per degree); flag 1 if the aggregate band > 0, 'unknown' if the value is below -9000. If several granules observe
  the head, the lowest scene number (the overpass representative rule, C).
Mask granule: CMR EMITL2ARFL v001 granule with the L1B granule's timestamp/orbit/scene tag (readable_granule_name; ⑤ used a bounding-box
query, equivalent on the 15 checked ④ heads).
Status per granule: ok | no_mask_in_cmr | outside_glt | no_raw_pixels | error (retried on the next run).
Usage: envs/mapl/bin/python experiments/etarget/et_masks.py [nthreads] -> data/interim/etarget/masks/<facility>__<tag>.npz, masks_index.json
"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from shapely.geometry import shape
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remote_h5 as R                      # noqa: E402
OD = os.path.join(ROOT, 'data', 'interim', 'etarget')
MD = os.path.join(OD, 'masks')
GROW_M = 2500.0
TERMINAL = ('ok', 'no_mask_in_cmr', 'outside_glt', 'no_raw_pixels')


def mask_url(tag):
    q = (f"https://cmr.earthdata.nasa.gov/search/granules.json?short_name=EMITL2ARFL&version=001"
         f"&readable_granule_name=EMIT_L2A_RFL_001_{tag}&page_size=10")
    for k in range(5):
        try:
            E = json.load(urllib.request.urlopen(q, timeout=60))['feed']['entry']; break
        except Exception:
            if k == 4:
                raise
            time.sleep(5 * (k + 1))
    for e in E:
        for l in e.get('links', []):
            h = l['href']
            if h.startswith('https') and h.endswith(f'EMIT_L2A_MASK_001_{tag}.nc'):
                return h
    return None


def window(url, bbox):
    import h5py
    f = R.RemoteFile(url)
    with h5py.File(f, 'r') as h:
        gt = np.asarray(h.attrs['geotransform'], float)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in h['sensor_band_parameters/mask_bands'][:]]
        k = names.index('Aggregate Flag')
        ny, nx = h['location/glt_x'].shape
        x0, y0, x1, y1 = bbox
        c0 = max(0, int(np.floor((x0 - gt[0]) / gt[1]))); c1 = min(nx, int(np.ceil((x1 - gt[0]) / gt[1])) + 1)
        r0 = max(0, int(np.floor((y1 - gt[3]) / gt[5]))); r1 = min(ny, int(np.ceil((y0 - gt[3]) / gt[5])) + 1)
        if c0 >= c1 or r0 >= r1:
            return {'status': 'outside_glt'}, f
        gx = h['location/glt_x'][r0:r1, c0:c1]; gy = h['location/glt_y'][r0:r1, c0:c1]
        ok = (gx > 0) & (gy > 0)
        if not ok.any():
            return {'status': 'no_raw_pixels'}, f
        rr0, rr1 = int(gy[ok].min()) - 1, int(gy[ok].max()); cc0, cc1 = int(gx[ok].min()) - 1, int(gx[ok].max())
        lat = h['location/lat'][rr0:rr1, cc0:cc1]; lon = h['location/lon'][rr0:rr1, cc0:cc1]
        agg = h['mask'][rr0:rr1, cc0:cc1, k]
    return {'status': 'ok', 'gt': gt, 'ortho_r0': r0, 'ortho_c0': c0, 'glt_x': gx, 'glt_y': gy, 'raw_r0': rr0, 'raw_c0': cc0,
            'lat': lat, 'lon': lon, 'agg': agg}, f


def observes(W, lon, lat):
    """True if the GLT cell containing (lon, lat) is non-zero in this granule window (L2A User Guide Sect. 3.4.1)."""
    gt = W['gt']
    c = int(np.floor((lon - gt[0]) / gt[1])) - int(W['ortho_c0']); r = int(np.floor((lat - gt[3]) / gt[5])) - int(W['ortho_r0'])
    gx = W['glt_x']
    return 0 <= r < gx.shape[0] and 0 <= c < gx.shape[1] and gx[r, c] > 0 and W['glt_y'][r, c] > 0


def head_flag(W, lon, lat):
    """④ head_flags.head_flag: nearest raw pixel; 1 if aggregate > 0, None (unknown) if below -9000."""
    dx = (W['lon'] - lon) * 111320.0 * np.cos(np.radians(lat)); dy = (W['lat'] - lat) * 110540.0
    dd = np.hypot(dx, dy); r, c = np.unravel_index(np.argmin(dd), dd.shape); v = float(W['agg'][r, c])
    return {'flag': None if v < -9000 else int(v > 0), 'dist_m': round(float(dd[r, c]), 1)}


def jobs_list(D):
    out = []
    for sid, r in D.items():
        orbits = {o['orbit'] for o in r['overpasses'] if o['S2_in_window'] and o['centre_pixel_valid']}
        for g in r['granules']:
            if g['orbit'] in orbits:
                out.append((sid, g['scene'].split('/')[-1].replace('EMIT_L1B_RAD_001_', '')))
    return out


def main():
    nth = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    os.makedirs(MD, exist_ok=True)
    D = json.load(open(os.path.join(OD, 'overpasses.json')))
    ip = os.path.join(OD, 'masks_index.json'); idx = json.load(open(ip)) if os.path.exists(ip) else {}
    idx = {k: v for k, v in idx.items() if v.get('version') == 2}            # v1 windows lack the GLT: re-read
    jobs = [j for j in jobs_list(D) if idx.get(f'{j[0]}__{j[1]}', {}).get('status') not in TERMINAL]
    from et_overpasses import facilities
    F = facilities()

    def job(j):
        sid, tag = j
        lon, lat = F[sid]['centre_ll']
        b = shape(F[sid]['support_ll']).bounds
        g = GROW_M / 111320.0; gl = GROW_M / (111320.0 * np.cos(np.radians(lat)))
        bbox = (b[0] - gl, b[1] - g, b[2] + gl, b[3] + g)
        try:
            url = mask_url(tag)
            if not url:
                return j, {'status': 'no_mask_in_cmr', 'version': 2}, 0
            W, f = window(url, bbox)
        except Exception as e:
            return j, {'status': 'error', 'version': 2, 'error': f'{type(e).__name__}: {str(e)[:200]}'}, 0
        rec = {'status': W['status'], 'version': 2, 'granule': os.path.basename(url), 'bbox_ll': bbox, 'bytes_read': f.bytes_read,
               'bytes_attempted': f.bytes_attempted, 'n_requests': f.n_requests, 'n_failures': f.n_failures}
        if W['status'] == 'ok':
            np.savez_compressed(os.path.join(MD, f'{sid}__{tag}.npz'), **{k: v for k, v in W.items() if k != 'status'})
            a = W['agg']; rec['agg_unknown_share'] = float((a < -9000).mean()); rec['agg_flag_share'] = float((a > 0).mean())
        return j, rec, f.bytes_read

    tot = sum(v.get('bytes_read', 0) for v in idx.values())
    with ThreadPoolExecutor(nth) as ex:
        for (sid, tag), rec, b in ex.map(job, jobs):
            idx[f'{sid}__{tag}'] = rec; tot += b
            json.dump(idx, open(ip + '.tmp', 'w'), indent=0); os.replace(ip + '.tmp', ip)
            print(time.strftime('%H:%M:%S'), sid, tag, rec['status'], 'MB', round(b / 1e6, 2), 'total GB', round(tot / 1e9, 3), flush=True)
    st = os.popen(f'du -sk "{MD}"').read().split()[0]
    print('windows', len(idx), 'of', len(jobs_list(D)), 'transferred GB', round(tot / 1e9, 3), 'stored MB', round(int(st) / 1024, 1))


if __name__ == '__main__':
    main()
