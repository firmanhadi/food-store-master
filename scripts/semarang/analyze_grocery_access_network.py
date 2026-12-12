#!/usr/bin/env python3
"""
Walking distance along roads from where people live to the nearest grocery outlet,
Kota Semarang.

Usage (from the repo root, after import_google_scrape.py and
analyze_minimarket_pasar_buffers.py):
    python3 scripts/semarang/analyze_grocery_access_network.py [osm | rbi]

Road source
-----------
  osm   data/semarang/osm_roads_semarang.json (default). Motorway to residential,
        living_street and service; no footways or paths.
  rbi   Rupa Bumi Indonesia 1:25,000, layer RBI25K_JALAN_LN_25K, unpacked from
        KotaSemarang.zip into data/semarang/rbi/. Classes in REMARK: Jalan Arteri,
        Kolektor, Lokal, Lain, Setapak (footpath) and toll. It has footpaths that the OSM
        file lacks, but at this scale it carries less than half of OSM's road length in
        the city and no names or attributes. Lines are joined where their vertices
        coincide (rounded to about 0.1 m).
Results for rbi are written with an `-rbi` suffix so the two can be compared.

Method
------
Origins: every WorldPop 2020 pixel inside the city with residents (about 92 m pixels).
Destinations:
    minimarket   merged outlet layer, without master-only chain points that no Google
                 source confirms (src = 'best:master')
    market       cleaned OSM markets, set P1 of the buffer analysis
    warung       toko kelontong of the merged outlet layer
    modern       minimarket or supermarket
    any          any of the above
Network: the chosen road source, toll roads removed, every other road walkable in both
directions. Segments longer than DENSIFY_M are split so that
snapping to the nearest node is never far from the nearest point on the road. Only the
largest connected component is used.
Distance = origin to its nearest road node (straight) + shortest path along roads +
road node to the destination (straight).

Limits
------
* The road file holds motorway to residential, living_street and service. It has no
  footways, paths, steps or pedestrian streets, and OSM misses many kampung alleys, so
  network distances are too long where such links exist. Read them as upper bounds;
  straight-line distances are lower bounds.
* Warung come from an incomplete, unvalidated Google scrape: a warung that is missing
  makes access look worse than it is.
* Distance only. No slope, no crossing difficulty, no opening hours.

Outputs: data/semarang/access_network_pixels.parquet        one row per populated pixel
         docs/semarang/verify_access-network-city.csv       residents by distance band
         docs/semarang/verify_access-network-kecamatan.csv  by kecamatan
"""
import csv
import json
import sys

import duckdb
import numpy as np
import rasterio
import rasterio.features
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import shape

D = "data/semarang"
DOCS = "docs/semarang"
KX, KY = 111320 * 0.99255, 111320
DENSIFY_M = 40
ROADS = sys.argv[1] if len(sys.argv) > 1 else "osm"
SUFFIX = "" if ROADS == "osm" else f"-{ROADS}"
RBI = f"{D}/rbi/KotaSemarang/RBI25K_JALAN_LN_25K.shp"
BANDS = [250, 500, 1000]
TOLL = {"motorway", "motorway_link"}
TARGETS = ["minimarket", "market", "warung", "modern", "any"]


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def to_m(lon, lat):
    return np.column_stack([np.asarray(lon, float) * KX, np.asarray(lat, float) * KY])


# ---- origins: populated pixels -------------------------------------------------------
with open(f"{D}/semarang_kecamatan.geojson") as f:
    feats = json.load(f)["features"]
kec_names = [ft["properties"]["name"] for ft in feats]
with rasterio.open(f"{D}/worldpop_semarang_2020.tif") as r:
    band = r.read(1, masked=True)
    label = rasterio.features.rasterize(
        [(shape(ft["geometry"]), i + 1) for i, ft in enumerate(feats)],
        out_shape=band.shape, transform=r.transform, fill=0, dtype="int32")
    rows, cols = np.nonzero(label)
    plon, plat = rasterio.transform.xy(r.transform, rows, cols)
pv = band[rows, cols]
pv = np.where(np.ma.getmaskarray(pv) | (pv.data < 0), 0.0, pv.data).astype(float)
keep = pv > 0
plon, plat, pv = np.asarray(plon)[keep], np.asarray(plat)[keep], pv[keep]
pkec = np.array(kec_names)[label[rows, cols][keep] - 1]
P = to_m(plon, plat)

# ---- destinations --------------------------------------------------------------------
con = duckdb.connect()
out = con.execute(f"select cat, src, lat, lon from "
                  f"read_parquet('{D}/semarang_outlets_best_scrape.parquet')").fetchall()
with open(f"{DOCS}/verify_pasar-layer-cleaned.csv") as f:
    p1 = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)
          if r["pasar_set"] == "P1 OSM only"]
dest = {
    "minimarket": [(o[2], o[3]) for o in out if o[0] == "minimarket" and o[1] != "best:master"],
    "market": p1,
    "warung": [(o[2], o[3]) for o in out if o[0] == "toko_kelontong"],
}
dest["modern"] = dest["minimarket"] + [(o[2], o[3]) for o in out if o[0] == "supermarket"]
dest["any"] = dest["modern"] + dest["market"] + dest["warung"]
dest = {k: to_m([p[1] for p in v], [p[0] for p in v]) for k, v in dest.items()}

# ---- road graph ----------------------------------------------------------------------
def load_osm():
    """-> node coordinates (lon, lat) and one array of node indices per way."""
    with open(f"{D}/osm_roads_semarang.json") as f:
        roads = json.load(f)
    nid = {k: i for i, k in enumerate(roads["nodes"])}
    ways = [np.array([nid[str(i)] for i in w["nodes"] if str(i) in nid])
            for w in roads["ways"] if w["highway"] not in TOLL]
    return np.array(list(roads["nodes"].values())), ways


def load_rbi():
    import geopandas as gpd
    g = gpd.read_file(RBI)
    g = g[~g["REMARK"].fillna("").str.startswith("Jalan Tol")].explode(index_parts=False)
    nid, coords, ways = {}, [], []
    for geom in g.geometry:
        ids = []
        for lon, lat in np.asarray(geom.coords)[:, :2]:
            key = (round(lon, 6), round(lat, 6))
            if key not in nid:
                nid[key] = len(coords)
                coords.append((lon, lat))
            ids.append(nid[key])
        ways.append(np.array(ids))
    return np.array(coords), ways


node_ll, ways = load_rbi() if ROADS == "rbi" else load_osm()
XY = [to_m(node_ll[:, 0], node_ll[:, 1])]
n_nodes = len(node_ll)
eu, ev, ew = [], [], []
for ii in ways:
    if len(ii) < 2:
        continue
    a, b = ii[:-1], ii[1:]
    A, B = XY[0][a], XY[0][b]
    L = np.hypot(*(B - A).T)
    short = L <= DENSIFY_M
    eu.append(a[short]); ev.append(b[short]); ew.append(L[short])
    for j in np.nonzero(~short)[0]:            # split long segments
        k = int(np.ceil(L[j] / DENSIFY_M))
        mid = A[j] + (B[j] - A[j]) * (np.arange(1, k) / k)[:, None]
        ids = np.concatenate([[a[j]], n_nodes + np.arange(k - 1), [b[j]]])
        n_nodes += k - 1
        XY.append(mid)
        eu.append(ids[:-1]); ev.append(ids[1:]); ew.append(np.full(k, L[j] / k))
XY = np.vstack(XY)
eu, ev, ew = map(np.concatenate, (eu, ev, ew))
G = csr_matrix((ew, (eu, ev)), shape=(n_nodes, n_nodes))
G = G.maximum(G.T)
n_comp, comp = connected_components(G, directed=False)
main = np.bincount(comp).argmax()
on_main = np.nonzero(comp == main)[0]
tree = cKDTree(XY[on_main])

h(f"Network — {ROADS}")
print(f"  nodes {n_nodes:,} (after splitting segments over {DENSIFY_M} m); "
      f"edges {len(ew):,}; length {ew.sum() / 1000:,.0f} km")
print(f"  components {n_comp:,}; largest holds {len(on_main) / n_nodes * 100:.1f}% of nodes")
snap_d, snap_i = tree.query(P)
snap_n = on_main[snap_i]
q = np.percentile(snap_d, [50, 90, 99])
print(f"  origins: {len(P):,} populated pixels, {pv.sum():,.0f} residents; distance to the "
      f"nearest road node: median {q[0]:.0f} m, p90 {q[1]:.0f} m, p99 {q[2]:.0f} m")

# ---- distances -----------------------------------------------------------------------
net, euc = {}, {}
for t in TARGETS:
    dd, di = tree.query(dest[t])
    src = on_main[di]
    # a virtual source joined to every destination node by its snap distance gives, in one
    # run, the distance from every node to the nearest destination including that last leg
    best = {}
    for node, d0 in zip(src, dd):
        if d0 < best.get(node, np.inf):
            best[node] = d0
    s_nodes = np.fromiter(best.keys(), int)
    s_w = np.fromiter(best.values(), float)
    V = n_nodes
    G2 = csr_matrix((np.concatenate([G.data, s_w + 1e-6]),
                     (np.concatenate([G.nonzero()[0], np.full(len(s_nodes), V)]),
                      np.concatenate([G.nonzero()[1], s_nodes]))), shape=(V + 1, V + 1))
    dist = dijkstra(G2, directed=True, indices=V)
    net[t] = snap_d + dist[snap_n]
    euc[t] = cKDTree(dest[t]).query(P)[0]


def wq(values, weights, qs):
    o = np.argsort(values)
    c = np.cumsum(weights[o]) / weights.sum()
    return [float(values[o][np.searchsorted(c, q)]) for q in qs]


h("Residents by distance to the nearest outlet — straight line against along roads")
city_rows = []
print(f"  {'to nearest':11s} {'n':>6s} {'measure':>9s} " + " ".join(f"{f'<={b}m':>8s}" for b in BANDS)
      + f" {'median m':>9s} {'p90 m':>7s}")
for t in TARGETS:
    for name, d in [("straight", euc[t]), ("road", net[t])]:
        sh = [float(pv[d <= b].sum() / pv.sum()) for b in BANDS]
        med, p90 = wq(d, pv, [0.5, 0.9])
        print(f"  {t:11s} {len(dest[t]):>6,} {name:>9s} "
              + " ".join(f"{x * 100:>7.1f}%" for x in sh) + f" {med:>9.0f} {p90:>7.0f}")
        city_rows.append([t, len(dest[t]), name] + [round(x, 4) for x in sh]
                         + [round(med), round(p90)])
    ratio = wq(net[t] / np.maximum(euc[t], 1), pv, [0.5])[0]
    print(f"  {'':11s} {'':6s} {'detour':>9s} median road/straight ratio {ratio:.2f}")

h("By kecamatan — along roads")
kec_rows = []
print(f"  {'kecamatan':18s} {'residents':>10s} {'mini<=500':>10s} {'mini med':>9s} "
      f"{'market<=1km':>12s} {'warung<=250':>12s} {'any<=250':>9s} {'any<=500':>9s} {'any med':>8s}")
for k in sorted(set(pkec)) + ["Kota Semarang"]:
    s = np.ones(len(pv), bool) if k == "Kota Semarang" else pkec == k
    w = pv[s]
    f = lambda t, b: float(w[net[t][s] <= b].sum() / w.sum())
    m_med = wq(net["minimarket"][s], w, [0.5])[0]
    a_med = wq(net["any"][s], w, [0.5])[0]
    vals = [f("minimarket", 500), m_med, f("market", 1000), f("warung", 250), f("any", 250),
            f("any", 500), a_med]
    print(f"  {k:18s} {w.sum():>10,.0f} {vals[0] * 100:>9.1f}% {vals[1]:>9.0f} "
          f"{vals[2] * 100:>11.1f}% {vals[3] * 100:>11.1f}% {vals[4] * 100:>8.1f}% "
          f"{vals[5] * 100:>8.1f}% {vals[6]:>8.0f}")
    kec_rows.append([k, round(w.sum()), round(vals[0], 4), round(vals[1]), round(vals[2], 4),
                     round(vals[3], 4), round(vals[4], 4), round(vals[5], 4), round(vals[6])])

far = net["any"] > 500
print(f"\n  residents more than 500 m by road from any grocery outlet: {pv[far].sum():,.0f} "
      f"({pv[far].sum() / pv.sum() * 100:.1f}%)")
only_w = (net["warung"] <= 500) & (net["modern"] > 500) & (net["market"] > 500)
print(f"  residents whose only outlet within 500 m by road is a warung: {pv[only_w].sum():,.0f} "
      f"({pv[only_w].sum() / pv.sum() * 100:.1f}%)")

# ---- outputs -------------------------------------------------------------------------
con.execute("create table px (lon double, lat double, pop double, kecamatan varchar, "
            + ", ".join(f"road_{t}_m double, straight_{t}_m double" for t in TARGETS) + ")")
con.executemany("insert into px values (" + ",".join("?" * (4 + 2 * len(TARGETS))) + ")",
                [[float(plon[i]), float(plat[i]), float(pv[i]), str(pkec[i])]
                 + [x for t in TARGETS for x in (round(float(net[t][i]), 1),
                                                 round(float(euc[t][i]), 1))]
                 for i in range(len(pv))])
con.execute(f"copy px to '{D}/access_network_pixels{SUFFIX}.parquet' (FORMAT parquet)")
with open(f"{DOCS}/verify_access-network-city{SUFFIX}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["to_nearest", "n_destinations", "measure"]
               + [f"share_residents_within_{b}m" for b in BANDS] + ["median_m", "p90_m"])
    w.writerows(city_rows)
with open(f"{DOCS}/verify_access-network-kecamatan{SUFFIX}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kecamatan", "residents", "share_minimarket_within_500m", "median_minimarket_m",
                "share_market_within_1000m", "share_warung_within_250m", "share_any_within_250m",
                "share_any_within_500m", "median_any_m"])
    w.writerows(kec_rows)
print(f"\n  wrote {D}/access_network_pixels{SUFFIX}.parquet"
      f"\n  wrote {DOCS}/verify_access-network-city{SUFFIX}.csv"
      f"\n  wrote {DOCS}/verify_access-network-kecamatan{SUFFIX}.csv")
