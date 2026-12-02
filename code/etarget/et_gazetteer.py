"""Frozen evidence for situation N (name only), DESIGN_DRAFT.md v7 §3. Queried once; every raw response kept and hashed.

Queries (C): for each Table S3 facility two strings, "<name> landfill, <country>" and "<name>, <country>", as written in Table S3
(zhang2025 SI, CC BY 4.0). Nominatim /search, format jsonv2, limit 10, one request per 1.5 s, generic client name (Nominatim usage
policy: identify the application, at most 1 request/s). Hits from both strings are merged by OSM id, in response order.
Landfill polygons per hit (D): the ⑤ extraction rule itself (ra_run.outlines): OSM API v0.6 map call over the 2 km box around the
hit (pb4_osm_outlines.get_map, split on the node limit), closed ways tagged landuse=landfill and multipolygon relations (fetched in
full, joined by join_ways), union by pb4_real_plumes.site_geometry. (The Overpass API was tried first and refused by every public
instance on 2026-11-04; those files are kept unused in data/interim/etarget/gazetteer_overpass_unused/.) OSM data ODbL 1.0,
(c) OpenStreetMap contributors.
Accepted hit (C): at least one landfill polygon in its box. Targets (v2 after reviews D7 / Codex-D7, C): connected components of the
accepted hits, two hits linked when their landfill polygon sets share an OSM element id or their unions overlap with positive area
(order-independent; the target geometry is the union over the component). Registered response D_N: exactly one target -> the S
response on that target; no accepted hit -> handoff 'no_landfill_found'; two or more targets -> handoff 'several_candidates'.
Identity flag (C, descriptive, before any arm): the D_N target overlaps the reference support (⑤ outline, or the 500 m disc at the
Table S3 point) with positive area; IoU with the reference reported beside.
Usage: envs/mapl/bin/python experiments/etarget/et_gazetteer.py fetch | build
"""
import csv, hashlib, json, math, os, sys, time, urllib.parse, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, 'data', 'interim', 'etarget', 'gazetteer')
OUT = os.path.join(ROOT, 'research', 'etarget', '20261104', 'n_evidence.json')
UA = {'User-Agent': 'MAPL-EMIT-research/1.0 (academic, low volume)'}
NOM = 'https://nominatim.openstreetmap.org/search'


def sites():
    return list(csv.DictReader(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'zhang2025_tableS3_sites.csv'))))


def sid_of(r):
    return f"z25_{float(r['lat']):.4f}_{float(r['lon']):.4f}"


def fetch_url(url, path, data=None, pause=1.5):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return open(path, 'rb').read()
    urls = url if isinstance(url, list) else [url]
    for k in range(6):
        u = urls[k % len(urls)]
        try:
            req = urllib.request.Request(u, data=data, headers=UA)
            b = urllib.request.urlopen(req, timeout=180).read()
            open(path, 'wb').write(b); time.sleep(pause)
            return b
        except Exception as e:
            print('retry', u[:90], e, flush=True); time.sleep(10 * (k + 1))
    raise RuntimeError(url)


def box(lat, lon):
    dlat = 2000.0 / 111320.0; dlon = 2000.0 / (111320.0 * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def fetch():
    os.makedirs(RAW, exist_ok=True)
    log = {'query_date_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'user_agent': UA['User-Agent'], 'facilities': {}}
    for r in sites():
        sid = sid_of(r); rec = {'queries': [], 'hits': []}
        seen = set()
        for j, q in enumerate([f"{r['name']} landfill, {r['country']}", f"{r['name']}, {r['country']}"]):
            url = NOM + '?' + urllib.parse.urlencode({'q': q, 'format': 'jsonv2', 'limit': 10})
            p = os.path.join(RAW, f'{sid}__nom{j}.json')
            hits = json.loads(fetch_url(url, p))
            rec['queries'].append({'q': q, 'file': os.path.basename(p), 'n': len(hits)})
            for h in hits:
                key = f"{h.get('osm_type')}/{h.get('osm_id')}"
                if key in seen:
                    continue
                seen.add(key)
                rec['hits'].append({'osm': key, 'lat': float(h['lat']), 'lon': float(h['lon']), 'display_name': h.get('display_name'),
                                    'category': h.get('category'), 'type': h.get('type'), 'query': j})
        for i, h in enumerate(rec['hits']):
            h['osm_prefix'] = f'{sid}__hit{i}'
            osm_polys(h['lat'], h['lon'], h['osm_prefix'])
        log['facilities'][sid] = rec
        print(time.strftime('%H:%M:%S'), sid, r['name'], len(rec['hits']), 'hits', flush=True)
    json.dump(log, open(os.path.join(RAW, 'fetch_log.json'), 'w'), indent=1)


def osm_polys(lat, lon, prefix):
    """⑤ rule (ra_run.outlines) around one point: WGS84 union of landfill polygons, or None."""
    import xml.etree.ElementTree as ET
    sys.path.insert(0, os.path.join(ROOT, 'experiments', 'physical_basis'))
    from pb4_osm_outlines import get_map, get, rings_from, join_ways, API
    from pb4_real_plumes import site_geometry
    s, w, n, e = box(lat, lon)
    nodes, ways, rels = rings_from(get_map(w, s, e, n, os.path.join(RAW, prefix + '.osm')))
    polys = []
    for wid, (nds, tags) in ways.items():
        if tags.get('landuse') == 'landfill' and nds and nds[0] == nds[-1] and all(x in nodes for x in nds):
            polys.append({'osm': f'way/{wid}', 'outer': [[nodes[x] for x in nds]], 'inner': []})
    for rid, (mem, tags) in rels.items():
        if tags.get('landuse') != 'landfill' or tags.get('type') != 'multipolygon':
            continue
        full = ET.fromstring(get(f"{API}/relation/{rid}/full", os.path.join(RAW, f'rel_{rid}.osm')))
        n2, w2, _ = rings_from(full)
        outer = join_ways([w2[ref][0] for t, ref, role in mem if t == 'way' and role in ('outer', '') and ref in w2])
        inner = join_ways([w2[ref][0] for t, ref, role in mem if t == 'way' and role == 'inner' and ref in w2])
        polys.append({'osm': f'relation/{rid}', 'outer': [[n2[x] for x in ring] for ring in outer],
                      'inner': [[n2[x] for x in ring] for ring in inner]})
    g = site_geometry({'polygons': polys})
    return (None, set()) if g is None or g.is_empty else (g, {p['osm'] for p in polys})


def iou(a, b):
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.0


def build():
    import pyproj
    from shapely.geometry import shape, Point
    from shapely.ops import transform as tf, unary_union
    log = json.load(open(os.path.join(RAW, 'fetch_log.json')))
    T = json.load(open(os.path.join(ROOT, 'data', 'interim', 'real_application', 'targets.json')))
    files = sorted(f for f in os.listdir(RAW) if f.endswith(('.json', '.osm')) and f != 'fetch_log.json')
    res = {'version': 2, 'query_date_utc': log['query_date_utc'], 'user_agent': log['user_agent'],
           'code_sha256': hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
           'sha256': {f: hashlib.sha256(open(os.path.join(RAW, f), 'rb').read()).hexdigest() for f in files}, 'facilities': {}}
    for sid, rec in log['facilities'].items():
        t = T[sid]; fwd = pyproj.Transformer.from_crs('EPSG:4326', t['crs'], always_xy=True).transform
        ref = shape(t['outline_utm']) if t.get('outline_utm') else Point(*fwd(t['paper_lon'], t['paper_lat'])).buffer(500.0, quad_segs=64)
        acc = []
        for h in rec['hits']:
            g, ids = osm_polys(h['lat'], h['lon'], h['osm_prefix'])
            if g is not None:
                acc.append((h['osm'], tf(fwd, g), ids))
        parent = list(range(len(acc)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i in range(len(acc)):
            for j in range(i + 1, len(acc)):
                if acc[i][2] & acc[j][2] or acc[i][1].intersection(acc[j][1]).area > 0:
                    parent[find(i)] = find(j)
        comp = {}
        for i in range(len(acc)):
            comp.setdefault(find(i), []).append(i)
        targets = []
        for members in sorted(comp.values()):
            g = unary_union([acc[i][1] for i in members])
            targets.append({'hits': [acc[i][0] for i in members], 'osm_elements': sorted(set().union(*[acc[i][2] for i in members])),
                            'area_km2': g.area / 1e6, 'iou_with_reference': iou(g, ref),
                            'overlaps_reference': bool(g.intersection(ref).area > 0)})
        out = {'n_hits': len(rec['hits']), 'n_accepted_hits': len(acc), 'n_targets': len(targets),
               'reference_support': 'outline' if t.get('outline_utm') else 'disc500', 'targets': targets}
        if len(targets) == 1:
            out['D_N_response'] = 'statement_on_target'; out['identity_correct'] = targets[0]['overlaps_reference']
        elif not targets:
            out['D_N_response'] = 'handoff_no_landfill_found'
        else:
            out['D_N_response'] = 'handoff_several_candidates'
            out['n_targets_overlapping_reference'] = sum(x['overlaps_reference'] for x in targets)
        res['facilities'][sid] = out
    n = list(res['facilities'].values())
    res['counts'] = {'facilities': len(n),
                     'statement_on_target': sum(v['D_N_response'] == 'statement_on_target' for v in n),
                     'statement_identity_correct': sum(bool(v.get('identity_correct')) for v in n),
                     'statement_identity_wrong': sum(v.get('identity_correct') is False for v in n),
                     'handoff_no_landfill_found': sum(v['D_N_response'] == 'handoff_no_landfill_found' for v in n),
                     'handoff_several_candidates': sum(v['D_N_response'] == 'handoff_several_candidates' for v in n)}
    json.dump(res, open(OUT, 'w'), indent=1)
    print(json.dumps(res['counts']))


if __name__ == '__main__':
    {'fetch': fetch, 'build': build}[sys.argv[1]]()
