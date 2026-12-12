#!/usr/bin/env python3
"""
One analysis grid over Kota Semarang holding population, outlets, stores, roads and the
Relative Wealth Index. Default: Uber H3 hexagons at resolution 8.

Shared base for the warung-to-minimarket, grocery-access and retail-mix analyses, so they
all read the same cells and the same counts.

Usage (from the repo root, after import_google_scrape.py and
analyze_minimarket_pasar_buffers.py):
    python3 scripts/semarang/build_grid.py [h3:8 | h3:9 | square:500]

Grid
----
  h3:R        Uber H3 hexagons at resolution R. Resolution 8 cells are about 0.74 km2
              (edge about 460 m); resolution 9 about 0.105 km2 (edge about 175 m).
              cell_id is the H3 index, so the grid joins to any other H3 dataset.
  square:M    squares of M metres in the equirectangular metres used by the other Semarang
              scripts (x = lon * 111320 * 0.99255, y = lat * 111320).
A cell is kept when at least one WorldPop pixel centre inside it lies in the city. Border
cells are partial: `area_km2` is the in-city area, so use it for densities.

Relative Wealth Index (Meta / Data for Good; Chi et al. 2022)
-------------------------------------------------------------
Download once into its own folder:
    mkdir -p data/semarang/rwi && curl -L -o data/semarang/rwi/idn_relative_wealth_index.csv \
      https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/resource/b7238173-c1cf-4db1-bbe9-b6bd01420c7d/download/idn_relative_wealth_index.csv
One value per Bing tile at zoom 14 (about 2.4 km), relative to the whole of Indonesia, with
a model error. A cell takes the value of the tile its centre falls in (`rwi_tile`); cells
in a tile with no value stay empty. The index is much coarser than the cells: many cells
share one value, so treat the tile, not the cell, as the unit when testing wealth.

Columns
-------
  cell_id, lon, lat          cell centre
  kecamatan                  the kecamatan holding most of the cell's in-city pixels
  area_km2                   in-city area
  pop                        WorldPop 2020 constrained, summed over in-city pixels
  n_minimarket               merged outlet layer (import_google_scrape.py)
  n_minimarket_confirmed     the same without master-only chain points that no Google
                             source confirms (src = 'best:master')
  n_minimarket_chain         Alfamart, Indomaret, Alfamidi, confirmed only
  n_supermarket, n_warung    merged outlet layer (warung = toko_kelontong)
  n_warung_named             Google-scrape warung whose name says toko/warung/sembako/...
  n_pasar                    cleaned OSM markets (set P1 of the buffer analysis)
  dist_pasar_m               cell centre to nearest P1 market
  dist_minimarket_m          cell centre to nearest confirmed minimarket
  n_places                   all Google-scrape places (the "stores" scans)
  n_<group>                  rough groups of Google categories, see GROUPS; a place with
                             an assigned food category counts as grocery
  n_vape_tobacco             Vaporizer store, Tobacco shop, Cigar shop
  category_entropy           Shannon entropy of Google categories in the cell (nats)
  road_m, arterial_m         OSM road length, toll roads excluded; a segment is counted
                             in the cell of its midpoint
  rwi, rwi_error, rwi_tile   Relative Wealth Index of the zoom-14 tile under the cell centre

Google-derived counts are statistics, not points, so the grid can be published.

Inputs:  data/semarang/semarang_outlets_best_scrape.parquet, google_scrape_stores.parquet,
         worldpop_semarang_2020.tif, semarang_kecamatan.geojson, osm_roads_semarang.json
         docs/semarang/verify_pasar-layer-cleaned.csv
         data/semarang/rwi/idn_relative_wealth_index.csv   (optional)
Outputs: data/semarang/semarang_grid_<tag>.parquet        tag = h3r8, h3r9, sq500, ...
         docs/semarang/verify_grid-<tag>.csv              the same table
         docs/semarang/verify_grid-<tag>-kecamatan.csv    totals by kecamatan
"""
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import duckdb
import numpy as np
import rasterio
import rasterio.features
from shapely.geometry import shape

D = "data/semarang"
DOCS = "docs/semarang"
GRID = sys.argv[1] if len(sys.argv) > 1 else "h3:8"
KIND, SIZE = GRID.split(":")
SIZE = int(SIZE)
TAG = f"h3r{SIZE}" if KIND == "h3" else f"sq{SIZE}"
RWI = f"{D}/rwi/idn_relative_wealth_index.csv"
if KIND == "h3":
    import h3
KX, KY = 111320 * 0.99255, 111320
ARTERIAL = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
TOLL = {"motorway", "motorway_link"}

GROUPS = [   # first match wins; rough, for mix description only
    ("food_service", r"coffee|cafe|bakery|deli|ice cream|dessert|cake|restaurant|juice|tea "),
    ("fashion", r"clothing|shoe|boutique|fashion|bag |t-shirt|sportswear|jewel|watch|batik"
                r"|dress|apparel|tailor|hijab"),
    ("electronics", r"electronic|cell phone|computer|appliance|camera|phone"),
    ("building_home", r"building material|hardware|paint|furniture|home goods|electrical"
                      r"|tile|glass|lighting|kitchen"),
    ("health_beauty", r"cosmetic|perfume|pharmacy|drug|beauty|vitamin|herb|optic"),
    ("vehicle", r"motorcycle|auto |car |tire|bicycle|battery"),
]
GROUPS = [(g, re.compile(p, re.I)) for g, p in GROUPS]
GROUP_NAMES = ["grocery"] + [g for g, _ in GROUPS] + ["other"]
VAPE = {"Vaporizer store", "Tobacco shop", "Cigar shop"}
CHAIN_RE = re.compile(r"alfa\s?mart|indomaret|indomart|alfamidi", re.I)


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def cell_of(lon, lat):
    """Cell key for each point: an H3 index, or an (ix, iy) pair for squares."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if KIND == "h3":
        return [h3.latlng_to_cell(float(a), float(o), SIZE) for o, a in zip(lon, lat)]
    return list(zip(np.floor(lon * KX / SIZE).astype(int).tolist(),
                    np.floor(lat * KY / SIZE).astype(int).tolist()))


def centre_of(key):
    """(lon, lat) of a cell centre."""
    if KIND == "h3":
        la, lo = h3.cell_to_latlng(key)
        return lo, la
    return (key[0] + 0.5) * SIZE / KX, (key[1] + 0.5) * SIZE / KY


def group_of(g_category, cat):
    if cat:
        return "grocery"
    for g, rx in GROUPS:
        if rx.search(g_category + " "):
            return g
    return "other"


# ---- population and in-city area from the WorldPop raster ----------------------------
with open(f"{D}/semarang_kecamatan.geojson") as f:
    feats = json.load(f)["features"]
kec_names = [ft["properties"]["name"] for ft in feats]

with rasterio.open(f"{D}/worldpop_semarang_2020.tif") as r:
    band = r.read(1, masked=True)
    label = rasterio.features.rasterize(
        [(shape(ft["geometry"]), i + 1) for i, ft in enumerate(feats)],
        out_shape=band.shape, transform=r.transform, fill=0, dtype="int32")
    rows, cols = np.nonzero(label)
    lon, lat = rasterio.transform.xy(r.transform, rows, cols)
    px_km2 = abs(r.transform.a * KX * r.transform.e * KY) / 1e6
vals = band[rows, cols]
vals = np.where(np.ma.getmaskarray(vals) | (vals.data < 0), 0.0, vals.data).astype(float)
cells = {}
for key, v, lb in zip(cell_of(lon, lat), vals, label[rows, cols]):
    c = cells.setdefault(key, {"pop": 0.0, "px": 0, "kec": Counter()})
    c["pop"] += float(v)
    c["px"] += 1
    c["kec"][kec_names[lb - 1]] += 1
keys = sorted(cells)
index = {k: i for i, k in enumerate(keys)}
n = len(keys)
centres = [centre_of(k) for k in keys]
ccx = np.array([c[0] * KX for c in centres])
ccy = np.array([c[1] * KY for c in centres])


def count(lons, lats, weights=None):
    out = np.zeros(n)
    miss = 0
    for j, key in enumerate(cell_of(lons, lats)):
        i = index.get(key)
        if i is None:
            miss += 1
        else:
            out[i] += 1 if weights is None else weights[j]
    return out, miss


def nearest_m(lons, lats):
    px, py = np.asarray(lons, float) * KX, np.asarray(lats, float) * KY
    return np.hypot(ccx[:, None] - px[None, :], ccy[:, None] - py[None, :]).min(axis=1)


# ---- outlets -------------------------------------------------------------------------
con = duckdb.connect()
out = con.execute(f"select cat, name, src, lat, lon from "
                  f"read_parquet('{D}/semarang_outlets_best_scrape.parquet')").fetchall()
mini = [o for o in out if o[0] == "minimarket"]
mini_ok = [o for o in mini if o[2] != "best:master"]
mini_chain = [o for o in mini_ok if CHAIN_RE.search(o[1] or "")]
sup = [o for o in out if o[0] == "supermarket"]
war = [o for o in out if o[0] == "toko_kelontong"]

col, missed = {}, {}
for name, pts in [("n_minimarket", mini), ("n_minimarket_confirmed", mini_ok),
                  ("n_minimarket_chain", mini_chain), ("n_supermarket", sup),
                  ("n_warung", war)]:
    col[name], missed[name] = count([p[4] for p in pts], [p[3] for p in pts])

with open(f"{DOCS}/verify_pasar-layer-cleaned.csv") as f:
    p1 = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)
          if r["pasar_set"] == "P1 OSM only"]
col["n_pasar"], missed["n_pasar"] = count([p[1] for p in p1], [p[0] for p in p1])
dist_pasar = nearest_m([p[1] for p in p1], [p[0] for p in p1])
dist_mini = nearest_m([p[4] for p in mini_ok], [p[3] for p in mini_ok])

# ---- all scraped places --------------------------------------------------------------
sc = con.execute(f"select g_category, cat, name_signal, lat, lon from "
                 f"read_parquet('{D}/google_scrape_stores.parquet')").fetchall()
col["n_places"], missed["n_places"] = count([s[4] for s in sc], [s[3] for s in sc])
named = [s for s in sc if s[1] == "toko_kelontong" and s[2]]
col["n_warung_named"], _ = count([s[4] for s in named], [s[3] for s in named])
vape = [s for s in sc if s[0] in VAPE]
col["n_vape_tobacco"], _ = count([s[4] for s in vape], [s[3] for s in vape])
groups = [group_of(s[0], s[1]) for s in sc]
for g in GROUP_NAMES:
    sel = [s for s, gg in zip(sc, groups) if gg == g]
    col[f"n_{g}"], _ = count([s[4] for s in sel], [s[3] for s in sel])

by_cell = defaultdict(Counter)
for s, key in zip(sc, cell_of([s[4] for s in sc], [s[3] for s in sc])):
    by_cell[key][s[0]] += 1
entropy = np.full(n, np.nan)
for k, cnt in by_cell.items():
    if k in index:
        tot = sum(cnt.values())
        entropy[index[k]] = -sum(v / tot * math.log(v / tot) for v in cnt.values())

# ---- roads ---------------------------------------------------------------------------
with open(f"{D}/osm_roads_semarang.json") as f:
    roads = json.load(f)
nodes = roads["nodes"]
mlon, mlat, mlen, mart = [], [], [], []
for w in roads["ways"]:
    hw = w["highway"]
    if hw in TOLL:
        continue
    pts = np.array([nodes[str(i)] for i in w["nodes"] if str(i) in nodes])
    if len(pts) < 2:
        continue
    a, b = pts[:-1], pts[1:]
    mlen.append(np.hypot((b[:, 0] - a[:, 0]) * KX, (b[:, 1] - a[:, 1]) * KY))
    mlon.append((a[:, 0] + b[:, 0]) / 2)
    mlat.append((a[:, 1] + b[:, 1]) / 2)
    mart.append(np.full(len(a), hw in ARTERIAL))
mlon, mlat, mlen, mart = map(np.concatenate, (mlon, mlat, mlen, mart))
col["road_m"], _ = count(mlon, mlat, mlen)
col["arterial_m"], _ = count(mlon[mart], mlat[mart], mlen[mart])

# ---- Relative Wealth Index: value of the zoom-14 tile under each cell centre ----------
def tile14(lon, lat):
    nt = 2 ** 14
    x = int((lon + 180) / 360 * nt)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * nt)
    return x, y


rwi_by_tile = {}
if os.path.exists(RWI):
    lo0, lo1 = min(c[0] for c in centres) - 0.05, max(c[0] for c in centres) + 0.05
    la0, la1 = min(c[1] for c in centres) - 0.05, max(c[1] for c in centres) + 0.05
    with open(RWI, newline="") as f:
        for r in csv.DictReader(f):
            la, lo = float(r["latitude"]), float(r["longitude"])
            if lo0 <= lo <= lo1 and la0 <= la <= la1:
                rwi_by_tile[tile14(lo, la)] = (float(r["rwi"]), float(r["error"]))
cell_tile = [tile14(*c) for c in centres]

# ---- table ---------------------------------------------------------------------------
INT_COLS = (["n_minimarket", "n_minimarket_confirmed", "n_minimarket_chain", "n_supermarket",
             "n_warung", "n_warung_named", "n_pasar", "n_places"]
            + [f"n_{g}" for g in GROUP_NAMES] + ["n_vape_tobacco"])
header = (["cell_id", "lon", "lat", "kecamatan", "area_km2", "pop"] + INT_COLS[:7]
          + ["dist_pasar_m", "dist_minimarket_m"] + INT_COLS[7:]
          + ["category_entropy", "road_m", "arterial_m", "rwi", "rwi_error", "rwi_tile"])
table = []
for i, k in enumerate(keys):
    c = cells[k]
    rw = rwi_by_tile.get(cell_tile[i], (None, None))
    row = {"cell_id": k if KIND == "h3" else f"{k[0]}_{k[1]}", "lon": round(ccx[i] / KX, 6),
           "lat": round(ccy[i] / KY, 6), "kecamatan": c["kec"].most_common(1)[0][0],
           "area_km2": round(c["px"] * px_km2, 4), "pop": round(c["pop"], 1),
           "dist_pasar_m": round(float(dist_pasar[i])),
           "dist_minimarket_m": round(float(dist_mini[i])),
           "category_entropy": None if np.isnan(entropy[i]) else round(float(entropy[i]), 4),
           "road_m": round(float(col["road_m"][i])),
           "arterial_m": round(float(col["arterial_m"][i])),
           "rwi": rw[0], "rwi_error": rw[1],
           "rwi_tile": f"{cell_tile[i][0]}_{cell_tile[i][1]}"}
    for name in INT_COLS:
        row[name] = int(col[name][i])
    table.append([row[hh] for hh in header])

types = {"cell_id": "varchar", "kecamatan": "varchar", "rwi_tile": "varchar"}
con.execute("create table g (" + ", ".join(
    f"{hh} {types.get(hh, 'integer' if hh in INT_COLS else 'double')}" for hh in header) + ")")
con.executemany("insert into g values (" + ",".join("?" * len(header)) + ")", table)
con.execute(f"copy g to '{D}/semarang_grid_{TAG}.parquet' (FORMAT parquet)")
with open(f"{DOCS}/verify_grid-{TAG}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(table)

# ---- report --------------------------------------------------------------------------
h("Grid")
area = sum(c["px"] for c in cells.values()) * px_km2
print(f"  grid {GRID}: {n:,} cells; in-city area {area:,.1f} km2; "
      f"population {sum(c['pop'] for c in cells.values()):,.0f}")
print(f"  cells with residents {sum(c['pop'] > 0 for c in cells.values()):,}; "
      f"with any scraped place {int((col['n_places'] > 0).sum()):,}")
print("  totals placed on the grid (and points that fell outside it):")
for name in ["n_minimarket", "n_minimarket_confirmed", "n_minimarket_chain", "n_supermarket",
             "n_warung", "n_pasar", "n_places"]:
    print(f"    {name:24s} {int(col[name].sum()):>7,}   ({missed[name]})")
print("  places by group: " + ", ".join(
    f"{g} {int(col[f'n_{g}'].sum()):,}" for g in GROUP_NAMES))
print(f"  vape and tobacco shops {int(col['n_vape_tobacco'].sum()):,}; "
      f"roads {col['road_m'].sum() / 1000:,.0f} km, arterial "
      f"{col['arterial_m'].sum() / 1000:,.0f} km")
has = [i for i in range(n) if cell_tile[i] in rwi_by_tile]
if rwi_by_tile:
    used = {cell_tile[i] for i in has}
    v = np.array([rwi_by_tile[t][0] for t in used])
    pop_has = sum(cells[keys[i]]["pop"] for i in has)
    print(f"  wealth index: {len(used):,} tiles cover {len(has):,} cells and "
          f"{pop_has / sum(c['pop'] for c in cells.values()) * 100:.1f}% of residents; "
          f"values {v.min():.2f} to {v.max():.2f}, median {np.median(v):.2f}")
else:
    print(f"  wealth index: {RWI} not found, columns left empty")

h("By kecamatan (cells assigned by majority area)")
kcol = [row[header.index("kecamatan")] for row in table]
kec_rows = []
print(f"  {'kecamatan':18s} {'cells':>6s} {'km2':>6s} {'pop':>9s} {'mini':>5s} {'conf.':>6s} "
      f"{'warung':>7s} {'places':>7s} {'road km':>8s}")
for k in sorted(set(kcol)):
    sel = np.array([x == k for x in kcol])
    a = sum(table[i][header.index("area_km2")] for i in np.nonzero(sel)[0])
    p = sum(table[i][header.index("pop")] for i in np.nonzero(sel)[0])
    vals_k = [int(col[c][sel].sum()) for c in
              ["n_minimarket", "n_minimarket_confirmed", "n_warung", "n_places"]]
    rk = col["road_m"][sel].sum() / 1000
    print(f"  {k:18s} {int(sel.sum()):>6,} {a:>6.1f} {p:>9,.0f} {vals_k[0]:>5,} {vals_k[1]:>6,} "
          f"{vals_k[2]:>7,} {vals_k[3]:>7,} {rk:>8,.0f}")
    kec_rows.append([k, int(sel.sum()), round(a, 2), round(p)] + vals_k + [round(rk, 1)])
with open(f"{DOCS}/verify_grid-{TAG}-kecamatan.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kecamatan", "n_cells", "area_km2", "pop", "n_minimarket",
                "n_minimarket_confirmed", "n_warung", "n_places", "road_km"])
    w.writerows(kec_rows)
print(f"\n  wrote {D}/semarang_grid_{TAG}.parquet\n  wrote {DOCS}/verify_grid-{TAG}.csv"
      f"\n  wrote {DOCS}/verify_grid-{TAG}-kecamatan.csv")
