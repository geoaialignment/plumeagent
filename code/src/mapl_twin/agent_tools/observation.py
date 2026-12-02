"""T2/T3 observation tools: EMIT L1B window fetch (Earth Engine, in memory) and the released MAPL-EMIT pipeline (AS-1).

Same observation system as the twin protocol (PF row 56): released MAPL pipeline (commit 709e594), Kaggle SavedModel v4, 640 x 640 px
window on the EE UTM 60 m grid, stride 64, Hanning window, fill values masked; detection d = any instance with cluster_size > 13 and
origin within the sector radius (PF rows 45, 56). Instance summaries follow PF row 42. Code shared with experiments/rerun/rerun_windows.py.
Radiance is never written to disk (storage rule); only records are cached by the caller.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyproj
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
N = 640
GROUPS = [[f'radiance_{i}' for i in range(s, min(s + 24, 285))] for s in range(0, 285, 24)] + \
         [['to_sun_zenith', 'to_sensor_zenith', 'crosstrack_id']]
_EE_READY = False
_INF = None


def _ee():
    global _EE_READY
    import ee
    if not _EE_READY:
        ee.Initialize(project=json.load(open(os.path.expanduser('~/.config/earthengine/credentials')))['project'])
        _EE_READY = True
    return ee


def _inference():
    global _INF
    if _INF is None:
        from mapl import config, granule_inference
        cfg = config.ExportConfig(sensor_name='emit_l1b', model_path=os.path.join(ROOT, 'models', 'mapl_emit_tf2_v4'), stride=64,
                                  scale=60.0, model_input_size=256, bands=[], ee_project='', ee_asset_chunk_size_m=0,
                                  ee_multithreading=1, model_outputs_keys=[], batch_size=1, gcs_folder='', output_ee_asset_id='',
                                  npz_filename='satellite_gas_statistics_v14_emit.npz')
        # Tile batch size: the released class hard-codes batch_size=1; tiles are inferred independently, so batching changes speed
        # only (equivalence checked in research/smoke_tests/agent_study/smoke_backend.py).
        B = int(os.environ.get('MAPL_TILE_BATCH', '1'))
        if B > 1 and not getattr(granule_inference, '_agent_batch_patch', False):
            _orig = granule_inference.run_tiled_inference
            granule_inference.run_tiled_inference = lambda *a, **k: _orig(*a, **{**k, 'batch_size': B})
            granule_inference._agent_batch_patch = True
        _INF = granule_inference.MaplEmitInference(cfg=cfg, ee_asset_id='agent', timestamp_ms=0)
        _INF.setup()
    return _INF


def _elt(wkt, name):
    return float(re.search(rf'"{name}",\s*([-0-9.eE]+)', wkt).group(1))


@dataclass
class Window:
    key: str
    crs: str
    x0: float
    y0: float
    sx: float
    sy: float
    centre_xy: tuple
    rad: np.ndarray       # (N, N, 285) float32, fill set to 0
    sza: np.ndarray
    vza: np.ndarray
    xtrack: np.ndarray
    valid: np.ndarray     # (N, N) bool


def fetch_window(l1b_asset: str, crs: str, transform_wkt: str, lat: float, lon: float, key: str = '', threads: int = 4) -> Window:
    ee = _ee()
    sx, tx, sy, ty = _elt(transform_wkt, 'elt_0_0'), _elt(transform_wkt, 'elt_0_2'), _elt(transform_wkt, 'elt_1_1'), \
        _elt(transform_wkt, 'elt_1_2')
    xs, ys = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(lon, lat)
    ci, cj = int((xs - tx) // sx), int((ys - ty) // sy)
    x0, y0 = tx + (ci - N // 2) * sx, ty + (cj - N // 2) * sy
    grid = {'crsCode': crs, 'affineTransform': {'scaleX': sx, 'shearX': 0, 'translateX': x0, 'shearY': 0, 'scaleY': sy,
                                                'translateY': y0}, 'dimensions': {'width': N, 'height': N}}
    img = ee.Image(l1b_asset)

    def fetch(bands):
        for k in range(5):
            try:
                arr = ee.data.computePixels({'expression': img.select(bands), 'fileFormat': 'NUMPY_NDARRAY', 'grid': grid})
                return np.stack([arr[b] for b in bands], -1).astype(np.float32)
            except Exception:
                if k == 4:
                    raise
                time.sleep(5 * (k + 1))

    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(fetch, GROUPS))
    rad, aux = np.concatenate(parts[:-1], -1), parts[-1]
    valid = np.isfinite(rad).all(-1) & (rad > -9000).all(-1)
    rad[~valid] = 0.0
    return Window(key=key, crs=crs, x0=x0, y0=y0, sx=sx, sy=sy, centre_xy=(xs, ys), rad=rad, sza=aux[..., 0], vza=aux[..., 1],
                  xtrack=aux[..., 2].astype(np.int64), valid=valid)


def source_pixel(w: Window) -> tuple[float, float]:
    """(row, col) of the window centre point (source or pseudo-source) in window pixels, sub-pixel."""
    return ((w.centre_xy[1] - w.y0) / w.sy - 0.5, (w.centre_xy[0] - w.x0) / w.sx - 0.5)


def detect(w: Window, radius_m: float, rad: np.ndarray | None = None) -> dict:
    """Run the released pipeline on the window (optionally on modified radiance) and return d and per-instance summaries."""
    rad = w.rad if rad is None else rad
    mask = w.valid.astype(np.uint8)[..., None]
    enh, _, _, _, dedup = _inference().run_inference(
        l1b_radiance=rad, sun_zenith=w.sza, sensor_zenith=w.vza, crosstrack_ids=w.xtrack, epsg=w.crs,
        geotransform=(w.x0, w.sx, 0.0, w.y0, 0.0, w.sy), mask=mask, window_fn=np.hanning)
    xs, ys = w.centre_xy
    inst = []
    for p in dedup or []:
        hp = p.head_point_px
        # NOTE (2026-10-15, pass-2 v4 finding): MAPL converts head_point_px with transform * (col + 0.5, row + 0.5)
        # (plume_candidate_extraction.py l.100). This line omits the +0.5, so every stored origin sits at a fixed (-30 m E, +30 m N)
        # offset. All reported results (tables, truth scenes, real windows) were computed with this line as it stands; it is kept
        # unchanged so that they reproduce, and the effect is reported (LOG 2026-10-15).
        hx, hy = w.x0 + hp.x * w.sx, w.y0 + hp.y * w.sy
        m = p.binary_mask.astype(bool); conc = p.raster[..., 0]
        bx0, by0, bx1, by1 = p.plume_bbox_px
        lab, _ = ndimage.label(m)
        hr, hc = int(round(hp.y - by0)), int(round(hp.x - bx0))
        if 0 <= hr < lab.shape[0] and 0 <= hc < lab.shape[1] and lab[hr, hc] > 0:
            oc = lab == lab[hr, hc]
        else:
            rr, cc = np.nonzero(lab)
            k = int(np.argmin((rr - hr) ** 2 + (cc - hc) ** 2)) if rr.size else None
            oc = lab == lab[rr[k], cc[k]] if k is not None else np.zeros_like(m)
        n_oc = int(oc.sum())
        inst.append({'cluster_size': int(p.cluster_size), 'origin_dist_m': float(np.hypot(hx - xs, hy - ys)),
                     'origin_dx_m': float(hx - xs), 'origin_dy_m': float(hy - ys),   # UTM east/north offset (v4 real-catalog test)
                     'n_px': int(m.sum()), 'ime_v4': float(conc[m].sum()), 'peak_v4': float(conc[m].max()) if m.any() else None,
                     'n_px_oc': n_oc, 'ime_v4_oc': float(conc[oc].sum()), 'peak_v4_oc': float(conc[oc].max()) if n_oc else None,
                     'bbox_px': [int(bx0), int(by0), int(bx1), int(by1)],
                     'touches_edge': bool(bx0 <= 0 or by0 <= 0 or bx1 >= N or by1 >= N)})
    hits = [i for i in inst if i['cluster_size'] > 13 and i['origin_dist_m'] <= radius_m]
    rec = {'d': int(bool(hits)), 'instances': inst}
    if hits:  # summaries s (PF row 42), origin-component version; the full-mask version is kept in 'instances' for gate G-mask
        h = max(hits, key=lambda i: i['ime_v4_oc'])
        rec['s'] = {'log_ime': float(np.log(max(h['ime_v4_oc'], 1e-12))), 'log_L': float(np.log(np.sqrt(max(h['n_px_oc'], 1)) * 60.0)),
                    'log_peak': float(np.log(max(h['peak_v4_oc'] or 1e-12, 1e-12)))}
    return rec
