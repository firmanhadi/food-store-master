#!/usr/bin/env python3
"""
Minimarket saturation around traditional markets (pasar rakyat) in Kota Semarang.

Question
--------
How many minimarkets stand within a regulated distance of a traditional market, and how
dense are minimarkets relative to residents and to markets, by kecamatan?

Proximity is not a violation. This script measures distance only; whether a given outlet
breaches a rule depends on its licence date, road class and exemptions, none of which are
in the data.

Distance threshold
------------------
R_RULE = 500 m, straight line. Source: Peraturan Wali Kota Semarang No. 39 Tahun 2014
tentang Pelaksanaan Penataan Toko Swalayan, Pasal 5, as paraphrased in Dinas Perdagangan
Kota Semarang, "Kajian Toko Swalayan Kota Semarang Pada Tahun 2024" (p. 9): minimarkets
may be sited on any road network system, and the distance is set at "paling dekat dalam
radius 500 (lima ratus) meter dari pasar rakyat".
!! Read from the city's own study, not from the Perwal text itself. Get the Perwal (and
   its parent, Perda Kota Semarang No. 1 Tahun 2014) from JDIH before publication, and
   check whether outlets licensed before 2014 are exempt.
   Do not confuse with Kabupaten Semarang (Perda 9/2024), which uses 1 km.

Layers
------
Minimarkets: data/semarang/semarang_outlets_best.parquet (build_outlets_best_available.py).
  About 85% complete for the two big chains; the master alone is 42% and spatially biased.

Markets: the `pasar` category of the same file. It is classified from names and map tags,
  so it is dirty: it holds car and bird markets, an online shop, weekly and seasonal
  markets, duplicates of one market from two sources, and markets outside the city.
  Two cleaned sets are reported so the reader can see how much the answer depends on it:
    P1  OSM only           amenity=marketplace mapped by hand; fewer, more reliable
    P2  OSM + Overture     adds Overture places whose name starts with "Pasar"
  Both drop non-grocery names (NON_GROCERY), keep points inside the city only, and merge
  points closer than DEDUPE_M (the Johar complex becomes one point; for buffer counts the
  difference is small).
  Neither set is the official list of city-managed markets. That list (Dinas Perdagangan)
  is the layer the regulation most likely refers to and should replace P1/P2 when obtained.

  With the Google scrape merged in (import_google_scrape.py) a third set appears:
    P3  OSM + Google scrape  adds the few markets the "stores" scan returned
  and section 3 reports toko kelontong (warung) per kecamatan. The scan did not cover
  the whole city (see verify_google-scrape-coverage.csv), so warung counts are floors and
  are not comparable between well and poorly scanned districts.

Usage:   python3 scripts/semarang/analyze_minimarket_pasar_buffers.py [outlets.parquet]
         default: semarang_outlets_best_scrape.parquet if it exists, else
         semarang_outlets_best.parquet. The layer used is printed and written to the CSVs.

Inputs:  data/semarang/semarang_outlets_best[_scrape].parquet
         data/semarang/semarang_kecamatan.geojson
         data/semarang/worldpop_semarang_2020.tif
Outputs: docs/semarang/verify_minimarket-pasar-buffers.csv     city-wide, by set and radius
         docs/semarang/verify_minimarket-pasar-kecamatan.csv   by kecamatan (set P1, R_RULE)
         docs/semarang/verify_pasar-layer-cleaned.csv          the cleaned market points
"""
import csv
import json
import os
import re
import sys

import duckdb
import numpy as np
import rasterio
import rasterio.mask
from shapely.geometry import Point, shape
from shapely.prepared import prep

D = "data/semarang"
OUTLETS = (sys.argv[1] if len(sys.argv) > 1 else
           next(p for p in (f"{D}/semarang_outlets_best_scrape.parquet",
                            f"{D}/semarang_outlets_best.parquet") if os.path.exists(p)))
LAYER = os.path.basename(OUTLETS)
KEC = f"{D}/semarang_kecamatan.geojson"
POP = f"{D}/worldpop_semarang_2020.tif"
DOCS = "docs/semarang"

R_RULE = 500                  # Perwal 39/2014 Pasal 5, see above
RADII = [250, 500, 1000]      # sensitivity
DEDUPE_M = 150

# Names that start with "Pasar" but are not grocery markets, or are not permanent.
NON_GROCERY = re.compile(
    r"mobil|online|jual beli|burung|manuk|antik|kembang|anggrek|kambing|maling"
    r"|malam|jumat|durian",
    re.I,
)


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def xy(lat, lon):
    """Equirectangular metres at latitude -7, as in the other Semarang scripts."""
    return np.asarray(lon) * 111320 * 0.99255, np.asarray(lat) * 111320


def chain_of(name):
    n = (name or "").lower()
    if "alfamart" in n:
        return "Alfamart"
    if "indomaret" in n or "indomart" in n:
        return "Indomaret"
    if "alfamidi" in n:
        return "Alfamidi"
    return "other"


# ---- kecamatan polygons and population ---------------------------------------------
with open(KEC) as f:
    kec_feats = json.load(f)["features"]
kec = [(ft["properties"]["name"], shape(ft["geometry"])) for ft in kec_feats]
kec_prep = [(name, prep(g)) for name, g in kec]


def kecamatan_of(lat, lon):
    p = Point(lon, lat)
    for name, g in kec_prep:
        if g.contains(p):
            return name
    return None


pop = {}
with rasterio.open(POP) as r:
    for name, g in kec:
        arr, _ = rasterio.mask.mask(r, [g.__geo_interface__], crop=True, filled=False)
        pop[name] = float(np.ma.masked_less(arr, 0).sum())

# ---- outlets -----------------------------------------------------------------------
con = duckdb.connect()
rows = con.execute(
    f"select cat, name, src, lat, lon from read_parquet('{OUTLETS}') "
    "where cat in ('minimarket', 'pasar', 'toko_kelontong')"
).fetchall()

mini, pasar_raw, warung = [], [], []
for cat, name, src, lat, lon in rows:
    k = kecamatan_of(lat, lon)
    if k is None:                       # outside Kota Semarang
        continue
    rec = {"name": name or "", "src": src or "", "lat": lat, "lon": lon, "kec": k}
    {"minimarket": mini, "pasar": pasar_raw, "toko_kelontong": warung}[cat].append(rec)

n_pasar_all = sum(1 for r in rows if r[0] == "pasar")
n_mini_all = sum(1 for r in rows if r[0] == "minimarket")


def clean_pasar(recs, keep):
    """Filter, then merge points within DEDUPE_M. OSM points win over Overture."""
    cand = [r for r in recs if keep(r) and not NON_GROCERY.search(r["name"])]
    cand.sort(key=lambda r: (0 if r["src"] == "osm" else 1, r["name"]))
    kept = []
    for r in cand:
        x, y = xy(r["lat"], r["lon"])
        if all(np.hypot(x - kx, y - ky) > DEDUPE_M for kx, ky, _ in kept):
            kept.append((float(x), float(y), r))
    return [r for _, _, r in kept]


PASAR_SETS = {
    "P1 OSM only": clean_pasar(pasar_raw, lambda r: r["src"] == "osm"),
    "P2 OSM + Overture": clean_pasar(
        pasar_raw,
        lambda r: r["src"] == "osm"
        or (r["src"] != "gscrape" and r["name"].lower().startswith("pasar")),
    ),
}
if any(r["src"] == "gscrape" for r in pasar_raw):
    PASAR_SETS["P3 OSM + Google scrape"] = clean_pasar(
        pasar_raw, lambda r: r["src"] in ("osm", "gscrape"))

h("Layers")
print(f"  outlet layer: {OUTLETS}")
print(f"  toko kelontong (warung): {len(warung):,} inside the city")
print(f"  minimarkets: {n_mini_all:,} in file, {len(mini):,} inside the city")
print(f"  pasar:       {n_pasar_all:,} in file, {len(pasar_raw):,} inside the city")
for label, ps in PASAR_SETS.items():
    print(f"    {label:20s} {len(ps):>4,} after cleaning and {DEDUPE_M} m merge")
by_chain = {}
for m in mini:
    by_chain[chain_of(m["name"])] = by_chain.get(chain_of(m["name"]), 0) + 1
print("  minimarkets by chain: " + ", ".join(f"{k} {v:,}" for k, v in sorted(by_chain.items())))

mx, my = xy([m["lat"] for m in mini], [m["lon"] for m in mini])
m_chain = np.array([chain_of(m["name"]) for m in mini])


def dist_matrix(ps):
    px, py = xy([p["lat"] for p in ps], [p["lon"] for p in ps])
    return np.hypot(mx[:, None] - px[None, :], my[:, None] - py[None, :])


# ---- 1. city-wide, by market set and radius ------------------------------------------
h("1. Minimarkets within R of a traditional market (city-wide)")
out_rows = []
for label, ps in PASAR_SETS.items():
    dm = dist_matrix(ps)
    nearest = dm.min(axis=1)
    print(f"\n  --- {label} ({len(ps)} markets) ---")
    print(f"  {'radius':>7s} {'minimarkets in':>15s} {'share':>7s} "
          f"{'markets with >=1':>17s} {'share':>7s} {'median per market':>18s}")
    for r in RADII:
        inside = nearest <= r
        per_market = (dm <= r).sum(axis=0)
        with_any = int((per_market > 0).sum())
        print(f"  {r:>6,}m {int(inside.sum()):>15,} {inside.mean() * 100:>6.1f}% "
              f"{with_any:>17,} {with_any / len(ps) * 100:>6.1f}% "
              f"{float(np.median(per_market)):>18.1f}")
        for chain in ["all", "Alfamart", "Indomaret", "Alfamidi", "other"]:
            sel = np.ones(len(mini), bool) if chain == "all" else m_chain == chain
            out_rows.append((LAYER, label, len(ps), r, chain, int(sel.sum()),
                             int((inside & sel).sum()),
                             round(float((inside & sel).sum() / max(sel.sum(), 1)), 4),
                             with_any, round(with_any / len(ps), 4)))
    q = np.percentile(nearest, [25, 50, 75])
    print(f"  nearest market from each minimarket: p25 {q[0]:.0f} m, median {q[1]:.0f} m, "
          f"p75 {q[2]:.0f} m")

# ---- 2. by kecamatan (set P1, rule radius) -------------------------------------------
h(f"2. By kecamatan — set P1, R = {R_RULE} m")
p1 = PASAR_SETS["P1 OSM only"]
near_p1 = dist_matrix(p1).min(axis=1) <= R_RULE
kec_rows = []
print(f"  {'kecamatan':20s} {'pop':>9s} {'mini':>5s} {'/10k':>6s} {'pasar':>6s} "
      f"{'mini/pasar':>11s} {'mini<=R':>8s} {'share':>7s} {'warung':>7s} {'/10k':>6s} "
      f"{'warung/mini':>12s}")
for name, _ in sorted(kec, key=lambda t: t[0]):
    sel = np.array([m["kec"] == name for m in mini])
    n_m = int(sel.sum())
    n_p = sum(1 for p in p1 if p["kec"] == name)
    n_in = int((near_p1 & sel).sum())
    per10k = n_m / pop[name] * 10000 if pop[name] else float("nan")
    ratio = n_m / n_p if n_p else float("nan")
    share = n_in / n_m if n_m else float("nan")
    n_w = sum(1 for w in warung if w["kec"] == name)
    w10k = n_w / pop[name] * 10000 if pop[name] else float("nan")
    wpm = n_w / n_m if n_m else float("nan")
    print(f"  {name:20s} {pop[name]:>9,.0f} {n_m:>5,} {per10k:>6.2f} {n_p:>6,} "
          f"{ratio:>11.1f} {n_in:>8,} {share * 100:>6.1f}% {n_w:>7,} {w10k:>6.2f} {wpm:>12.2f}")
    kec_rows.append((LAYER, name, round(pop[name]), n_m, round(per10k, 3), n_p,
                     "" if not n_p else round(ratio, 2), n_in,
                     "" if not n_m else round(share, 4), n_w, round(w10k, 3),
                     "" if not n_m else round(wpm, 3)))
tot_pop = sum(pop.values())
print(f"  {'Kota Semarang':20s} {tot_pop:>9,.0f} {len(mini):>5,} "
      f"{len(mini) / tot_pop * 10000:>6.2f} {len(p1):>6,} {len(mini) / len(p1):>11.1f} "
      f"{int(near_p1.sum()):>8,} {near_p1.mean() * 100:>6.1f}% {len(warung):>7,} "
      f"{len(warung) / tot_pop * 10000:>6.2f} {len(warung) / len(mini):>12.2f}")

# ---- outputs -------------------------------------------------------------------------
os.makedirs(DOCS, exist_ok=True)


def write(path, header, data):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)
    print(f"  wrote {path}")


h("Outputs")
write(f"{DOCS}/verify_minimarket-pasar-buffers.csv",
      ["outlet_layer", "pasar_set", "n_pasar", "radius_m", "chain", "n_minimarket", "n_within",
       "share_within", "n_pasar_with_minimarket", "share_pasar_with_minimarket"],
      out_rows)
write(f"{DOCS}/verify_minimarket-pasar-kecamatan.csv",
      ["outlet_layer", "kecamatan", "pop_worldpop_2020", "n_minimarket",
       "minimarket_per_10k", "n_pasar_p1", "minimarket_per_pasar",
       f"n_minimarket_within_{R_RULE}m", "share_within", "n_toko_kelontong",
       "toko_kelontong_per_10k", "toko_kelontong_per_minimarket"],
      kec_rows)
write(f"{DOCS}/verify_pasar-layer-cleaned.csv",
      ["pasar_set", "name", "src", "kecamatan", "lat", "lon"],
      [(label, p["name"], p["src"], p["kec"], p["lat"], p["lon"])
       for label, ps in PASAR_SETS.items() for p in ps])
print(f"\n  Reminder: P1/P2 are not the official market list.")
