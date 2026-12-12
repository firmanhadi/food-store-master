#!/usr/bin/env python3
"""
Street centrality and where outlets sit, Kota Semarang.

Usage (from the repo root, after import_google_scrape.py and
analyze_minimarket_pasar_buffers.py):
    python3 scripts/semarang/analyze_street_centrality.py [radius_m ...]   default 1000 3000

Question: do minimarkets sit on the streets that carry the most through-movement, and
warung on quiet ones, beyond what the OSM road class already says?

Method
------
1. OSM ways (toll roads removed) are cut at junctions into street segments.
2. city2graph.segments_to_graph turns the segments into a graph (junctions and dead ends
   are nodes, segments are edges, weighted by length in metres, UTM 49S).
3. Edge betweenness with igraph, limited to trips no longer than a radius along the
   network: the number of shortest paths between pairs of nodes at most that far apart
   that run along a segment. A short radius (1,000 m) describes walking-scale movement
   inside a neighbourhood; a longer one (3,000 m) movement across districts.
   It is a property of the network's shape only: no traffic counts, no population.
4. Each outlet takes the value of the nearest segment within SNAP_M. Values are turned into
   a percentile among in-city street length (50 = the median metre of street), so groups
   can be compared, overall and within arterial and non-arterial streets separately.
   Residents (WorldPop pixels, weighted) are given as a baseline of where people live.

Outputs: data/semarang/street_centrality_edges.parquet       segments with betweenness
         docs/semarang/verify_street-centrality-stores.csv   by outlet group and radius
"""
import csv
import json
import re
import sys
import time

import city2graph as c2g
import duckdb
import geopandas as gpd
import igraph as ig
import numpy as np
import rasterio
import rasterio.features
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString, shape
from shapely.ops import unary_union

D = "data/semarang"
DOCS = "docs/semarang"
RADII = [int(a) for a in sys.argv[1:]] or [1000, 3000]
SNAP_M = 100
ARTERIAL = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
TOLL = {"motorway", "motorway_link"}
VAPE = ("Vaporizer store", "Tobacco shop", "Cigar shop")
tf = Transformer.from_crs(4326, 32749, always_xy=True)


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def utm(lon, lat):
    x, y = tf.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.column_stack([x, y])


# ---- 1. street segments cut at junctions ---------------------------------------------
with open(f"{D}/osm_roads_semarang.json") as f:
    roads = json.load(f)
ways = [w for w in roads["ways"] if w["highway"] not in TOLL]
use = {}
for w in ways:
    ids = [str(i) for i in w["nodes"] if str(i) in roads["nodes"]]
    w["_ids"] = ids
    for k, i in enumerate(ids):
        use[i] = use.get(i, 0) + (2 if k in (0, len(ids) - 1) else 1)
ids_all = list(roads["nodes"])
xy_all = dict(zip(ids_all, utm(*np.array([roads["nodes"][i] for i in ids_all]).T)))
geoms, cls = [], []
for w in ways:
    ids = w["_ids"]
    start = 0
    for k in range(1, len(ids)):
        if use[ids[k]] >= 2 or k == len(ids) - 1:
            if k > start:
                pts = [xy_all[i] for i in ids[start:k + 1]]
                if len(pts) >= 2:
                    geoms.append(LineString(pts))
                    cls.append(w["highway"])
            start = k
seg = gpd.GeoDataFrame({"highway": cls}, geometry=geoms, crs=32749)
seg["length_m"] = seg.length
seg = seg[seg["length_m"] > 0].reset_index(drop=True)

# ---- 2. graph with city2graph ---------------------------------------------------------
nodes, edges = c2g.segments_to_graph(seg, multigraph=True, directed=False)
node_pos = {nid_: i for i, nid_ in enumerate(nodes.index)}
fr = edges.index.get_level_values(0).map(node_pos).to_numpy()
to = edges.index.get_level_values(1).map(node_pos).to_numpy()
edges = edges.reset_index(drop=True)
g = ig.Graph(n=len(nodes), edges=list(zip(fr.tolist(), to.tolist())), directed=False)
w_len = edges["length_m"].to_numpy()

with open(f"{D}/semarang_kecamatan.geojson") as f:
    feats = json.load(f)["features"]
city = unary_union([shape(ft["geometry"]) for ft in feats])
city_utm = gpd.GeoSeries([city], crs=4326).to_crs(32749).iloc[0]
mid = edges.geometry.interpolate(0.5, normalized=True)
in_city = shapely.contains_xy(city_utm, mid.x.to_numpy(), mid.y.to_numpy())
art = edges["highway"].isin(ARTERIAL).to_numpy()

h("Network")
comp = g.connected_components()
print(f"  street segments {len(edges):,}; nodes {len(nodes):,}; length {w_len.sum() / 1000:,.0f} km; "
      f"largest component {max(comp.sizes()) / len(nodes) * 100:.1f}% of nodes")
print(f"  inside the city: {int(in_city.sum()):,} segments, {w_len[in_city].sum() / 1000:,.0f} km, "
      f"of which arterial {w_len[in_city & art].sum() / 1000:,.0f} km")

# ---- 3. betweenness -------------------------------------------------------------------
btw = {}
for r in RADII:
    t0 = time.time()
    btw[r] = np.array(g.edge_betweenness(directed=False, weights=w_len.tolist(), cutoff=r))
    print(f"  betweenness, radius {r:,} m: {time.time() - t0:,.0f} s")
    edges[f"betweenness_{r}"] = btw[r]


def percentile_fn(values, weights):
    """Length-weighted percentile (0-100) of a value among the given street segments."""
    o = np.argsort(values)
    v, c = values[o], np.cumsum(weights[o]) / weights.sum() * 100
    return lambda x: np.interp(x, v, c)


# ---- 4. outlets -----------------------------------------------------------------------
dense = shapely.segmentize(edges.geometry.to_numpy(), 20)
coords, owner = shapely.get_coordinates(dense, return_index=True)
tree = cKDTree(coords)


def snap(pts):
    d, i = tree.query(pts)
    e = owner[i]
    ok = (d <= SNAP_M) & in_city[e]
    return e, ok


con = duckdb.connect()
out = con.execute(f"select cat, name, src, lat, lon from "
                  f"read_parquet('{D}/semarang_outlets_best_scrape.parquet')").fetchall()
sc = con.execute(f"select g_category, lat, lon from read_parquet('{D}/google_scrape_stores.parquet') "
                 "where not closed").fetchall()
with open(f"{DOCS}/verify_pasar-layer-cleaned.csv") as f:
    p1 = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)
          if r["pasar_set"] == "P1 OSM only"]
CH = re.compile(r"alfa\s?mart|indomaret|indomart|alfamidi", re.I)
mini = [o for o in out if o[0] == "minimarket" and o[2] != "best:master"]
groups = {
    "minimarket, chain": [(o[3], o[4]) for o in mini if CH.search(o[1] or "")],
    "minimarket, other": [(o[3], o[4]) for o in mini if not CH.search(o[1] or "")],
    "supermarket": [(o[3], o[4]) for o in out if o[0] == "supermarket"],
    "market (P1)": p1,
    "warung": [(o[3], o[4]) for o in out if o[0] == "toko_kelontong"],
    "vape and tobacco": [(s[1], s[2]) for s in sc if s[0] in VAPE],
    "all scraped stores": [(s[1], s[2]) for s in sc],
}
with rasterio.open(f"{D}/worldpop_semarang_2020.tif") as rr:
    band = rr.read(1, masked=True)
    lab = rasterio.features.rasterize([(city, 1)], out_shape=band.shape,
                                      transform=rr.transform, fill=0, dtype="uint8")
    rws, cls_ = np.nonzero(lab)
    plon, plat = rasterio.transform.xy(rr.transform, rws, cls_)
pv = band[rws, cls_]
pv = np.where(np.ma.getmaskarray(pv) | (pv.data < 0), 0.0, pv.data).astype(float)
res_e, res_ok = snap(utm(plon, plat))


def wmedian(v, w):
    o = np.argsort(v)
    return float(v[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)])


rows = []
for r in RADII:
    h(f"Outlets by street centrality — radius {r:,} m (percentile among in-city street length)")
    pct_all = percentile_fn(btw[r][in_city], w_len[in_city])
    pct_art = percentile_fn(btw[r][in_city & art], w_len[in_city & art])
    pct_non = percentile_fn(btw[r][in_city & ~art], w_len[in_city & ~art])
    print(f"  {'group':20s} {'snapped':>8s} {'on arterial':>12s} {'median pct':>11s} "
          f"{'top 10%':>8s} {'top 25%':>8s} {'non-arterial: n':>16s} {'median pct':>11s} "
          f"{'top 10%':>8s}")
    v = pct_all(btw[r][res_e[res_ok]])
    wv = pv[res_ok]
    vn = pct_non(btw[r][res_e[res_ok & ~art[res_e]]])
    wn = pv[res_ok & ~art[res_e]]
    print(f"  {'residents (baseline)':20s} {wv.sum():>8,.0f} "
          f"{pv[res_ok & art[res_e]].sum() / wv.sum() * 100:>11.1f}% {wmedian(v, wv):>11.1f} "
          f"{wv[v >= 90].sum() / wv.sum() * 100:>7.1f}% {wv[v >= 75].sum() / wv.sum() * 100:>7.1f}% "
          f"{wn.sum():>16,.0f} {wmedian(vn, wn):>11.1f} {wn[vn >= 90].sum() / wn.sum() * 100:>7.1f}%")
    rows.append((r, "residents (baseline)", round(wv.sum()),
                 round(float(pv[res_ok & art[res_e]].sum() / wv.sum()), 4),
                 round(wmedian(v, wv), 1), round(float(wv[v >= 90].sum() / wv.sum()), 4),
                 round(float(wv[v >= 75].sum() / wv.sum()), 4), round(wn.sum()),
                 round(wmedian(vn, wn), 1), round(float(wn[vn >= 90].sum() / wn.sum()), 4)))
    for label, pts in groups.items():
        e, ok = snap(utm([p[1] for p in pts], [p[0] for p in pts]))
        e = e[ok]
        v = pct_all(btw[r][e])
        non = ~art[e]
        vn = pct_non(btw[r][e[non]])
        print(f"  {label:20s} {len(e):>8,} {art[e].mean() * 100:>11.1f}% {np.median(v):>11.1f} "
              f"{(v >= 90).mean() * 100:>7.1f}% {(v >= 75).mean() * 100:>7.1f}% "
              f"{int(non.sum()):>16,} {np.median(vn):>11.1f} {(vn >= 90).mean() * 100:>7.1f}%")
        rows.append((r, label, len(e), round(float(art[e].mean()), 4), round(float(np.median(v)), 1),
                     round(float((v >= 90).mean()), 4), round(float((v >= 75).mean()), 4),
                     int(non.sum()), round(float(np.median(vn)), 1),
                     round(float((vn >= 90).mean()), 4)))
    print(f"  arterial streets themselves: median percentile "
          f"{wmedian(pct_all(btw[r][in_city & art]), w_len[in_city & art]):.1f}")

with open(f"{DOCS}/verify_street-centrality-stores.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["radius_m", "group", "n_snapped", "share_on_arterial", "median_percentile",
                "share_top_10pct", "share_top_25pct", "n_on_non_arterial",
                "median_percentile_within_non_arterial", "share_top_10pct_within_non_arterial"])
    w.writerows(rows)
edges["in_city"] = in_city
edges.to_parquet(f"{D}/street_centrality_edges.parquet")
print(f"\n  wrote {DOCS}/verify_street-centrality-stores.csv\n  wrote {D}/street_centrality_edges.parquet")
