"""PB4 step 1: OpenStreetMap landfill outlines (ODbL 1.0, (c) OpenStreetMap contributors) around the v5 catalog landfill sources
(research/physical_basis/20261102/REGISTRATION.md, PB4).

Sites: data/interim/step0/labelled_sources.csv rows with set_R = 500 and landfill = 1 (the v5 landfill sector set). For each site the
OSM API v0.6 map call over the box that contains the 2 km circle around the catalog point is stored as raw XML; closed ways and
multipolygon relations tagged landuse=landfill are assembled (relations fetched in full, since the map call returns only the members
that touch the box). Polygons that come within 2 km of the catalog point are kept (2 km = the largest association radius of the v5
system, KO8). Output: data/interim/physical_basis/osm/<site>.osm, outlines.json (WGS84 rings, per site).
"""
import csv, json, math, os, sys, time, urllib.error, urllib.request
import xml.etree.ElementTree as ET
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'data', 'interim', 'physical_basis', 'osm')
API = 'https://api.openstreetmap.org/api/0.6'
UA = {'User-Agent': 'MAPL-EMIT-research/1.0 (academic, low volume)'}
R_M = 2000.0


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return open(path, 'rb').read()
    for k in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
            open(path, 'wb').write(data)
            time.sleep(1.0)
            return data
        except Exception as e:
            print('retry', url, e, flush=True); time.sleep(10 * (k + 1))
    raise RuntimeError(url)


def get_map(lon0, lat0, lon1, lat1, path, depth=0):
    """OSM map call; a box refused for exceeding the API node limit (HTTP 400) is split into 2 x 2 sub-boxes and the parts merged."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return ET.fromstring(open(path, 'rb').read())
    url = f"{API}/map?bbox={lon0:.6f},{lat0:.6f},{lon1:.6f},{lat1:.6f}"
    try:
        data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()
        open(path, 'wb').write(data); time.sleep(1.0)
        return ET.fromstring(data)
    except urllib.error.HTTPError as e:
        if e.code != 400 or depth >= 4:
            raise
    root = ET.Element('osm'); seen = set()
    lm, la = (lon0 + lon1) / 2, (lat0 + lat1) / 2
    for k, (a, b, c, d) in enumerate([(lon0, lat0, lm, la), (lm, lat0, lon1, la), (lon0, la, lm, lat1), (lm, la, lon1, lat1)]):
        sub = get_map(a, b, c, d, path[:-4] + f'_q{k}.osm', depth + 1)
        for el in sub:
            key = (el.tag, el.get('id'))
            if el.tag in ('node', 'way', 'relation') and key not in seen:
                seen.add(key); root.append(el)
    open(path, 'wb').write(ET.tostring(root))
    return root


def rings_from(root):
    nodes = {n.get('id'): (float(n.get('lon')), float(n.get('lat'))) for n in root.iter('node')}
    ways = {w.get('id'): ([nd.get('ref') for nd in w.iter('nd')], {t.get('k'): t.get('v') for t in w.iter('tag')}) for w in root.iter('way')}
    rels = {r.get('id'): ([(m.get('type'), m.get('ref'), m.get('role')) for m in r.iter('member')],
                          {t.get('k'): t.get('v') for t in r.iter('tag')}) for r in root.iter('relation')}
    return nodes, ways, rels


def join_ways(seqs):
    """Join open way node sequences into closed rings (standard multipolygon assembly)."""
    seqs = [list(s) for s in seqs if s]
    rings = []
    while seqs:
        cur = seqs.pop(0)
        changed = True
        while cur[0] != cur[-1] and changed:
            changed = False
            for i, s in enumerate(seqs):
                if s[0] == cur[-1]:
                    cur += s[1:]
                elif s[-1] == cur[-1]:
                    cur += s[::-1][1:]
                elif s[-1] == cur[0]:
                    cur = s[:-1] + cur
                elif s[0] == cur[0]:
                    cur = s[::-1][:-1] + cur
                else:
                    continue
                seqs.pop(i); changed = True
                break
        if cur[0] == cur[-1] and len(cur) >= 4:
            rings.append(cur)
    return rings


def main():
    os.makedirs(OUT, exist_ok=True)
    sites = [r for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'interim', 'step0', 'labelled_sources.csv')))
             if r['set_R'] == '500' and r['landfill'] == '1']
    res = {}
    for r in sites:
        lat, lon = float(r['lat']), float(r['lon'])
        sid = f"lf_{lat:.5f}_{lon:.5f}"
        dlat = R_M / 111320.0; dlon = R_M / (111320.0 * math.cos(math.radians(lat)))
        nodes, ways, rels = rings_from(get_map(lon - dlon, lat - dlat, lon + dlon, lat + dlat, os.path.join(OUT, sid + '.osm')))
        polys = []
        for wid, (nds, tags) in ways.items():
            if tags.get('landuse') == 'landfill' and nds and nds[0] == nds[-1] and all(n in nodes for n in nds):
                polys.append({'osm': f'way/{wid}', 'outer': [[nodes[n] for n in nds]], 'inner': [], 'tags': tags})
        for rid, (mem, tags) in rels.items():
            if tags.get('landuse') != 'landfill' or tags.get('type') != 'multipolygon':
                continue
            full = ET.fromstring(get(f"{API}/relation/{rid}/full", os.path.join(OUT, f'rel_{rid}.osm')))
            n2, w2, _ = rings_from(full)
            outer = join_ways([w2[ref][0] for t, ref, role in mem if t == 'way' and role in ('outer', '') and ref in w2])
            inner = join_ways([w2[ref][0] for t, ref, role in mem if t == 'way' and role == 'inner' and ref in w2])
            polys.append({'osm': f'relation/{rid}', 'outer': [[n2[n] for n in ring] for ring in outer],
                          'inner': [[n2[n] for n in ring] for ring in inner], 'tags': tags})
        res[sid] = {'catalog_lat': lat, 'catalog_lon': lon, 'n_det_precut': int(r['n_det_precut']), 'og': r['og'], 'polygons': polys}
        print(sid, len(polys), flush=True)
    json.dump(res, open(os.path.join(OUT, 'outlines_raw.json'), 'w'))


if __name__ == '__main__':
    main()
