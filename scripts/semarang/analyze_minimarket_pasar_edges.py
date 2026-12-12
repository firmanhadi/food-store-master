#!/usr/bin/env python3
"""
Minimarkets near traditional markets, measured from market edges instead of market points.

Usage (from the repo root, after analyze_minimarket_pasar_buffers.py):
    python3 scripts/semarang/analyze_minimarket_pasar_edges.py

Why
---
Perwal Semarang 39/2014 Pasal 9 measures the 500 m for supermarkets and larger stores
"berdasarkan titik terluar batas kavling dengan titik terluar batas kavling Pasar Rakyat
yang terdekat": between the outermost parcel boundaries. Pasal 5, for minimarkets, names
no method. analyze_minimarket_pasar_buffers.py measures point to point, which is the most
lenient reading. This script gives the stricter ones:

  point to point     market point to minimarket point (as before, for reference)
  point to edge      minimarket point to the nearest edge of the market's outline
  edge to edge       nearest edges of the minimarket's building and the market's outline

Outlines
--------
Market: the OSM way mapped as amenity=marketplace (fetched once from Overpass and cached),
  else the Overture building holding the market point, else the nearest building within
  SNAP_M, else the point itself. An outline is the market building or mapped area, which
  is at most the parcel, so even "edge to edge" is on the lenient side of a parcel-based
  measure.
Minimarket: the Overture building holding the point or nearest within SNAP_M, else the
  point. Outlets in a shared building (a mall, a shophouse row merged by the footprint
  detector) take the whole building.
Markets are set P1 (cleaned OSM); minimarkets are the confirmed ones.
Proximity is not a violation: licence dates and exemptions are not in the data.

Inputs:  docs/semarang/verify_pasar-layer-cleaned.csv, data/semarang/osm_semarang_food.parquet,
         data/semarang/semarang_outlets_best_scrape.parquet,
         data/semarang/overture_buildings/buildings_semarang.parquet
Outputs: data/semarang/osm_market_outlines.json            cache of the Overpass answer
         data/semarang/pasar_p1_outlines.parquet           the outline used for each market
         docs/semarang/verify_minimarket-pasar-edges.csv           city-wide by measure
         docs/semarang/verify_minimarket-pasar-edges-by-market.csv one row per market
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request

import duckdb
import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import Point, Polygon

D = "data/semarang"
DOCS = "docs/semarang"
CACHE = f"{D}/osm_market_outlines.json"
OUTLINES = f"{D}/pasar_p1_outlines.parquet"      # used by analyze_minimarket_location_model.py
R_RULE = 500
RADII = [250, 500, 1000]
SNAP_M = 30
UTM = 32749
OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# ---- markets and their OSM ids -------------------------------------------------------
with open(f"{DOCS}/verify_pasar-layer-cleaned.csv") as f:
    p1 = [r for r in csv.DictReader(f) if r["pasar_set"] == "P1 OSM only"]
con = duckdb.connect()
osm = con.execute(f"select osm_id, lat, lon from read_parquet('{D}/osm_semarang_food.parquet') "
                  "where amenity = 'marketplace'").fetchall()
for m in p1:
    la, lo = float(m["lat"]), float(m["lon"])
    d, oid = min((abs(la - o[1]) + abs(lo - o[2]), o[0]) for o in osm)
    m["osm_id"] = oid if d < 1e-6 else ""

way_ids = sorted(int(m["osm_id"].split("/")[1]) for m in p1 if m["osm_id"].startswith("way/"))
if not os.path.exists(CACHE):
    q = f"[out:json][timeout:60];way(id:{','.join(map(str, way_ids))});out geom;"
    body, last = None, None
    for url in OVERPASS * 2:                       # public servers fail now and then
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                         headers={"User-Agent": "market-outlines/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            json.loads(body)["elements"]
            break
        except Exception as e:                     # noqa: BLE001 - try the next server
            body, last = None, e
            time.sleep(5)
    if body is None:
        raise SystemExit(f"Overpass did not answer ({last}); run again later")
    with open(CACHE, "wb") as f:
        f.write(body)
with open(CACHE) as f:
    ways = {e["id"]: e for e in json.load(f)["elements"] if e["type"] == "way"}

# ---- buildings -----------------------------------------------------------------------
bld = gpd.read_parquet(f"{D}/overture_buildings/buildings_semarang.parquet",
                       columns=["geometry"]).to_crs(UTM)
bgeom = bld.geometry.to_numpy()
tree = shapely.STRtree(bgeom)


def building_at(pt):
    """The footprint holding the point, else the nearest within SNAP_M, else None."""
    hit = tree.query(pt, predicate="within")
    if len(hit):
        return bgeom[hit[0]]
    i = tree.query_nearest(pt, max_distance=SNAP_M)
    return bgeom[i[0]] if len(i) else None


def to_utm(lon, lat):
    return gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(UTM).iloc[0]


m_pt, m_geom, m_src = [], [], []
for m in p1:
    pt = to_utm(float(m["lon"]), float(m["lat"]))
    geom, src = None, ""
    if m["osm_id"].startswith("way/"):
        w = ways.get(int(m["osm_id"].split("/")[1]))
        if w and len(w.get("geometry", [])) >= 4:
            ring = gpd.GeoSeries([Polygon([(p["lon"], p["lat"]) for p in w["geometry"]])],
                                 crs=4326).to_crs(UTM).iloc[0]
            if ring.is_valid and ring.area > 0:
                geom, src = ring, "OSM outline"
    if geom is None:
        b = building_at(pt)
        if b is not None:
            geom, src = b, "building footprint"
    if geom is None:
        geom, src = pt, "point only"
    m_pt.append(pt); m_geom.append(geom); m_src.append(src)

out = con.execute(f"select name, src, lat, lon from "
                  f"read_parquet('{D}/semarang_outlets_best_scrape.parquet') "
                  "where cat = 'minimarket' and src <> 'best:master'").fetchall()
s_pt = gpd.GeoSeries(gpd.points_from_xy([o[3] for o in out], [o[2] for o in out]),
                     crs=4326).to_crs(UTM).to_numpy()
s_geom, n_bld = [], 0
for pt in s_pt:
    b = building_at(pt)
    n_bld += b is not None
    s_geom.append(b if b is not None else pt)
s_geom = np.array(s_geom, dtype=object)
m_pt, m_geom = np.array(m_pt, dtype=object), np.array(m_geom, dtype=object)

gpd.GeoDataFrame({"market": [m["name"] for m in p1], "kecamatan": [m["kecamatan"] for m in p1],
                  "outline_source": m_src}, geometry=list(m_geom), crs=UTM).to_parquet(OUTLINES)

h("Outlines")
area = np.array([g.area for g in m_geom])
for s in ["OSM outline", "building footprint", "point only"]:
    sel = np.array([x == s for x in m_src])
    extra = (f"; median area {np.median(area[sel]):,.0f} m2, largest {area[sel].max():,.0f} m2"
             if sel.any() and s != "point only" else "")
    print(f"  markets with {s:19s} {int(sel.sum()):>3}{extra}")
print(f"  minimarkets matched to a building: {n_bld:,} of {len(s_pt):,}")

MEASURES = {
    "point to point": shapely.distance(s_pt[:, None], m_pt[None, :]),
    "point to edge": shapely.distance(s_pt[:, None], m_geom[None, :]),
    "edge to edge": shapely.distance(s_geom[:, None], m_geom[None, :]),
}

h("Minimarkets within R of a market, by how the distance is measured")
rows = []
print(f"  {'measure':16s} {'radius':>7s} {'minimarkets in':>15s} {'share':>7s} "
      f"{'markets with >=1':>17s} {'median per market':>18s}")
for name, dm in MEASURES.items():
    near = dm.min(axis=1)
    for r in RADII:
        per = (dm <= r).sum(axis=0)
        print(f"  {name:16s} {r:>6,}m {int((near <= r).sum()):>15,} "
              f"{(near <= r).mean() * 100:>6.1f}% {int((per > 0).sum()):>17,} "
              f"{np.median(per):>18.1f}")
        rows.append((name, r, len(s_pt), int((near <= r).sum()), round(float((near <= r).mean()), 4),
                     int((per > 0).sum()), float(np.median(per))))
band = (MEASURES["point to point"].min(axis=1) > R_RULE) & \
       (MEASURES["edge to edge"].min(axis=1) <= R_RULE)
print(f"\n  minimarkets outside {R_RULE} m point to point but inside edge to edge: {int(band.sum()):,}")

h(f"Markets where the measure changes the count most (R = {R_RULE} m)")
mk_rows = []
for j, m in enumerate(p1):
    c = [int((MEASURES[k][:, j] <= R_RULE).sum()) for k in MEASURES]
    mk_rows.append((m["name"], m["kecamatan"], m_src[j], round(area[j]), c[0], c[1], c[2],
                    round(float(MEASURES["edge to edge"][:, j].min()))))
mk_rows.sort(key=lambda t: (-(t[6] - t[4]), t[0]))
print(f"  {'market':30s} {'outline':18s} {'area m2':>9s} {'pt-pt':>6s} {'pt-edge':>8s} "
      f"{'edge-edge':>10s} {'nearest m':>10s}")
for row in mk_rows[:12]:
    print(f"  {row[0][:30]:30s} {row[2]:18s} {row[3]:>9,} {row[4]:>6} {row[5]:>8} {row[6]:>10} "
          f"{row[7]:>10,}")
none = [r for r in mk_rows if r[6] == 0]
print(f"  markets with no minimarket within {R_RULE} m edge to edge: {len(none)}"
      + (": " + ", ".join(f"{r[0]} ({r[7]:,} m)" for r in none) if none else ""))

with open(f"{DOCS}/verify_minimarket-pasar-edges.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["measure", "radius_m", "n_minimarket", "n_within", "share_within",
                "n_pasar_with_minimarket", "median_minimarkets_per_pasar"])
    w.writerows(rows)
with open(f"{DOCS}/verify_minimarket-pasar-edges-by-market.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["market", "kecamatan", "outline_source", "outline_area_m2",
                f"n_within_{R_RULE}m_point_to_point", f"n_within_{R_RULE}m_point_to_edge",
                f"n_within_{R_RULE}m_edge_to_edge", "nearest_minimarket_edge_to_edge_m"])
    w.writerows(mk_rows)
print(f"\n  wrote {DOCS}/verify_minimarket-pasar-edges.csv"
      f"\n  wrote {DOCS}/verify_minimarket-pasar-edges-by-market.csv")
