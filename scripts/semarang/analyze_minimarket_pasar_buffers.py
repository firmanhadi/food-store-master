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
Checked against the texts on the BPK regulation database (peraturan.bpk.go.id, read
2026-12-12):
  Perwal 39/2014 (set 15 December 2014), Pasal 5 ayat (2): "Penataan jarak pendirian
    minimarket ... ditetapkan paling dekat dalam radius 500 (lima ratus) meter dari Pasar
    Rakyat." Pasal 9 sets the same 500 m for supermarkets, department stores, hypermarkets
    and wholesalers, and says that distance is measured between the outermost parcel
    boundaries of the store and of the nearest Pasar Rakyat. Pasal 5 states no measuring
    method for minimarkets. This script measures point to point, so against a parcel-edge
    reading it understates how many outlets are inside the radius.
    Pasal 1: a minimarket is a self-service store with under 400 m2 of sales floor; a
    Pasar Rakyat may be run by government, a private party or a state/city enterprise, so
    the rule is not limited to city-managed markets.
    The BPK copy is a scan with pages missing (8 pages, article numbers skip), so
    articles not seen here may add conditions.
  Perda 1/2014 (16 April 2014), Pasal 5 d: minimarkets may be sited on any road network
    system. Pasal 6: number and distance to traditional markets "atau toko eceran
    tradisional" are set by Perwal. Pasal 35 lists the articles that carry administrative
    sanctions and does not include Pasal 5 or 6. Pasal 36 (transitional) requires existing
    stores to obtain permits within 12 months; it states no exemption from, and no duty to
    meet, the distance for outlets already operating.
Not checked: whether either text has been amended or replaced since 2014.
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
Sections 3 to 5 use set P1 and only minimarkets that a Google source confirms:
  3  each market: minimarkets within 250 m and R_RULE
  4  what the rule covers: share of the city's area, residents and road length that lies
     within R of a market, against the share of minimarkets there. A ratio above 1 means
     minimarkets are over-represented near markets relative to residents or to roads.
  5  chains against independents: share within R_RULE and distance to the nearest market
  6  warung (toko kelontong) by distance band from the nearest market and from the nearest
     confirmed minimarket, against the residents living in each band; then the minimarket
     bands again within thirds of local population density, because warung per resident
     fall with density and minimarkets sit in denser places. One snapshot: a lower rate
     near minimarkets is an association, not evidence that warung closed.

Outputs: docs/semarang/verify_minimarket-pasar-buffers.csv     city-wide, by set and radius
         docs/semarang/verify_minimarket-pasar-by-market.csv   section 3
         docs/semarang/verify_minimarket-pasar-rule-coverage.csv  section 4
         docs/semarang/verify_minimarket-pasar-by-chain.csv    section 5
         docs/semarang/verify_warung-distance-bands.csv        section 6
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
import rasterio.features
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

# ---- 1b. sensitivity: drop chain points no Google source confirms ------------------------
confirmed = np.array([m["src"] != "best:master" for m in mini])
if not confirmed.all():
    h("1b. Sensitivity — without master-only chain points that no Google source confirms")
    print(f"  minimarkets {len(mini):,} -> {int(confirmed.sum()):,} "
          f"({int((~confirmed).sum()):,} dropped)")
    print(f"  {'market set':24s} {'radius':>7s} {'minimarkets in':>15s} {'share':>7s} "
          f"{'markets with >=1':>17s} {'share':>7s}")
    for label, ps in PASAR_SETS.items():
        dm = dist_matrix(ps)[confirmed]
        nearest = dm.min(axis=1)
        for r in RADII:
            inside = nearest <= r
            with_any = int(((dm <= r).sum(axis=0) > 0).sum())
            print(f"  {label:24s} {r:>6,}m {int(inside.sum()):>15,} {inside.mean() * 100:>6.1f}% "
                  f"{with_any:>17,} {with_any / len(ps) * 100:>6.1f}%")
            out_rows.append((LAYER, label, len(ps), r, "all, confirmed only",
                             int(confirmed.sum()), int(inside.sum()),
                             round(float(inside.mean()), 4), with_any,
                             round(with_any / len(ps), 4)))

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

# ---- 3. market by market (P1, confirmed minimarkets) ---------------------------------
h(f"3. Market by market — set P1, confirmed minimarkets, R = {R_RULE} m")
dm1 = dist_matrix(p1)
big = np.isin(m_chain, ["Alfamart", "Indomaret", "Alfamidi"])
market_rows = []
for j, pm in enumerate(p1):
    d = dm1[:, j]
    in_r = (d <= R_RULE) & confirmed
    market_rows.append((pm["name"], pm["kec"], int(((d <= 250) & confirmed).sum()),
                        int(in_r.sum()), int((in_r & big).sum()),
                        round(float(d[confirmed].min()))))
market_rows.sort(key=lambda t: (-t[3], t[0]))
print(f"  {'market':34s} {'kecamatan':18s} {'<=250m':>7s} {f'<={R_RULE}m':>7s} "
      f"{'chain':>6s} {'nearest m':>10s}")
for row in market_rows[:12]:
    print(f"  {row[0][:34]:34s} {row[1]:18s} {row[2]:>7,} {row[3]:>7,} {row[4]:>6,} {row[5]:>10,}")
none = [row for row in market_rows if row[3] == 0]
print(f"  ... {len(market_rows)} markets; {len(none)} with no minimarket within {R_RULE} m: "
      + ", ".join(f"{row[0]} ({row[5]:,} m)" for row in none))
per = np.array([row[3] for row in market_rows])
print(f"  minimarkets within {R_RULE} m per market: median {np.median(per):.0f}, "
      f"mean {per.mean():.1f}, max {per.max()}; markets with 10 or more: {int((per >= 10).sum())}")

# ---- 4. what the rule covers ---------------------------------------------------------
h("4. What the rule covers — share of the city within R of a P1 market")
p1x, p1y = xy([q["lat"] for q in p1], [q["lon"] for q in p1])


def near_market(x, y, chunk=50000):
    out = np.empty(len(x))
    for i in range(0, len(x), chunk):
        out[i:i + chunk] = np.hypot(x[i:i + chunk, None] - p1x[None, :],
                                    y[i:i + chunk, None] - p1y[None, :]).min(axis=1)
    return out


with rasterio.open(POP) as r:
    band = r.read(1, masked=True)
    tr = r.transform
    label = rasterio.features.rasterize(
        [(g, 1) for _, g in kec], out_shape=band.shape, transform=tr, fill=0, dtype="uint8")
rr, cc = np.nonzero(label)
plon, plat = rasterio.transform.xy(tr, rr, cc)
pv = band[rr, cc]
pv = np.where(np.ma.getmaskarray(pv) | (pv.data < 0), 0.0, pv.data).astype(float)
d_px = near_market(*xy(plat, plon))

with open(f"{D}/osm_roads_semarang.json") as f:
    roads = json.load(f)
ARTERIAL = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
slon, slat, slen, sart = [], [], [], []
for w in roads["ways"]:
    if w["highway"] in ("motorway", "motorway_link"):
        continue
    pts = np.array([roads["nodes"][str(i)] for i in w["nodes"] if str(i) in roads["nodes"]])
    if len(pts) < 2:
        continue
    a, b = pts[:-1], pts[1:]
    sx, sy = xy(a[:, 1], a[:, 0])
    ex, ey = xy(b[:, 1], b[:, 0])
    slen.append(np.hypot(ex - sx, ey - sy))
    slon.append((a[:, 0] + b[:, 0]) / 2)
    slat.append((a[:, 1] + b[:, 1]) / 2)
    sart.append(np.full(len(a), w["highway"] in ARTERIAL))
slon, slat, slen, sart = map(np.concatenate, (slon, slat, slen, sart))
col_i, row_i = (~tr) * (slon, slat)
col_i, row_i = np.floor(col_i).astype(int), np.floor(row_i).astype(int)
ok = (row_i >= 0) & (row_i < label.shape[0]) & (col_i >= 0) & (col_i < label.shape[1])
ok[ok] = label[row_i[ok], col_i[ok]] > 0
slon, slat, slen, sart = slon[ok], slat[ok], slen[ok], sart[ok]
d_seg = near_market(*xy(slat, slon))
d_mini = dm1.min(axis=1)

cover_rows = []
print(f"  {'radius':>7s} {'area':>7s} {'residents':>10s} {'all roads':>10s} {'arterial':>9s} "
      f"{'minimarkets':>12s} {'chain':>7s} {'mini/residents':>15s} {'mini/arterial':>14s}")
for r_m in RADII:
    sh_area = float((d_px <= r_m).mean())
    sh_pop = float(pv[d_px <= r_m].sum() / pv.sum())
    sh_road = float(slen[d_seg <= r_m].sum() / slen.sum())
    sh_art = float(slen[(d_seg <= r_m) & sart].sum() / slen[sart].sum())
    sh_mini = float((d_mini[confirmed] <= r_m).mean())
    sh_chain = float((d_mini[confirmed & big] <= r_m).mean())
    print(f"  {r_m:>6,}m {sh_area * 100:>6.1f}% {sh_pop * 100:>9.1f}% {sh_road * 100:>9.1f}% "
          f"{sh_art * 100:>8.1f}% {sh_mini * 100:>11.1f}% {sh_chain * 100:>6.1f}% "
          f"{sh_mini / sh_pop:>15.2f} {sh_mini / sh_art:>14.2f}")
    cover_rows.append((LAYER, r_m, round(sh_area, 4), round(sh_pop, 4), round(sh_road, 4),
                       round(sh_art, 4), round(sh_mini, 4), round(sh_chain, 4),
                       round(sh_mini / sh_pop, 3), round(sh_mini / sh_art, 3)))
print(f"  in-city roads {slen.sum() / 1000:,.0f} km, arterial {slen[sart].sum() / 1000:,.0f} km")

# ---- 5. chains against independents --------------------------------------------------
h(f"5. Chains against independents — set P1, confirmed minimarkets")
chain_rows = []
print(f"  {'chain':12s} {'n':>5s} {f'<={R_RULE}m':>7s} {'share':>7s} {'median m':>9s} "
      f"{'p25 m':>7s} {'p75 m':>7s}")
for ch in ["Alfamart", "Indomaret", "Alfamidi", "other", "all"]:
    sel = confirmed & ((m_chain == ch) if ch != "all" else True)
    dd = d_mini[sel]
    q25, q50, q75 = np.percentile(dd, [25, 50, 75])
    print(f"  {ch:12s} {int(sel.sum()):>5,} {int((dd <= R_RULE).sum()):>7,} "
          f"{(dd <= R_RULE).mean() * 100:>6.1f}% {q50:>9.0f} {q25:>7.0f} {q75:>7.0f}")
    chain_rows.append((LAYER, ch, int(sel.sum()), int((dd <= R_RULE).sum()),
                       round(float((dd <= R_RULE).mean()), 4), round(float(q50)),
                       round(float(q25)), round(float(q75))))

# ---- 6. warung by distance from markets and from minimarkets -------------------------
h("6. Warung by distance band — residents and warung in each band")
cmx, cmy = mx[confirmed], my[confirmed]


def near_mini(x, y, chunk=20000):
    out = np.empty(len(x))
    for i in range(0, len(x), chunk):
        out[i:i + chunk] = np.hypot(x[i:i + chunk, None] - cmx[None, :],
                                    y[i:i + chunk, None] - cmy[None, :]).min(axis=1)
    return out


wx, wy = xy([w["lat"] for w in warung], [w["lon"] for w in warung])
px_x, px_y = xy(plat, plon)
d_w = {"market": near_market(wx, wy), "minimarket": near_mini(wx, wy)}
d_p = {"market": d_px, "minimarket": near_mini(px_x, px_y)}
BANDS = {"market": [0, 250, 500, 1000, np.inf], "minimarket": [0, 100, 250, 500, np.inf]}

# local density: the WorldPop value of the pixel a point falls in, cut into thirds of residents
wc, wr = (~tr) * (np.array([w["lon"] for w in warung]), np.array([w["lat"] for w in warung]))
wc, wr = np.floor(wc).astype(int), np.floor(wr).astype(int)
w_val = np.where(np.ma.getmaskarray(band[wr, wc]), 0.0, band[wr, wc].data).astype(float)
order = np.argsort(pv)
cuts = pv[order][np.searchsorted(np.cumsum(pv[order]) / pv.sum(), [1 / 3, 2 / 3])]
third_p, third_w = np.digitize(pv, cuts), np.digitize(w_val, cuts)

band_rows = []


def band_table(target, sel_p, sel_w, label):
    edges = BANDS[target]
    tot_p, tot_w = pv[sel_p].sum(), int(sel_w.sum())
    print(f"\n  from the nearest {target}; {label}: {tot_p:,.0f} residents, {tot_w:,} warung")
    print(f"  {'band':>12s} {'residents':>10s} {'share':>7s} {'warung':>7s} {'share':>7s} "
          f"{'warung/10k':>11s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        ip = sel_p & (d_p[target] > lo if lo else True) & (d_p[target] <= hi)
        iw = sel_w & (d_w[target] > lo if lo else True) & (d_w[target] <= hi)
        res, nw = pv[ip].sum(), int(iw.sum())
        name = f"{lo:.0f}-{hi:.0f} m" if np.isfinite(hi) else f"> {lo:.0f} m"
        rate = nw / res * 10000 if res else float("nan")
        print(f"  {name:>12s} {res:>10,.0f} {res / tot_p * 100:>6.1f}% {nw:>7,} "
              f"{nw / tot_w * 100:>6.1f}% {rate:>11.2f}")
        band_rows.append((LAYER, target, label, name, round(res), round(res / tot_p, 4), nw,
                          round(nw / tot_w, 4), round(rate, 2)))


all_p, all_w = np.ones(len(pv), bool), np.ones(len(warung), bool)
band_table("market", all_p, all_w, "all")
band_table("minimarket", all_p, all_w, "all")
for t, name in enumerate(["low density third", "middle density third", "high density third"]):
    band_table("minimarket", third_p == t, third_w == t, name)
print(f"\n  warung on a pixel with no residents: {int((w_val == 0).sum()):,} "
      f"(counted in the low density third)")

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
       for label, ps in PASAR_SETS.items() for p in ps
       if p["src"] != "gscrape"])      # Google-derived points are not republished
write(f"{DOCS}/verify_minimarket-pasar-by-market.csv",
      ["market", "kecamatan", "n_minimarket_within_250m", f"n_minimarket_within_{R_RULE}m",
       f"n_chain_within_{R_RULE}m", "nearest_minimarket_m"],
      market_rows)
write(f"{DOCS}/verify_minimarket-pasar-rule-coverage.csv",
      ["outlet_layer", "radius_m", "share_area", "share_residents", "share_road_length",
       "share_arterial_length", "share_minimarkets", "share_chain_minimarkets",
       "ratio_minimarkets_to_residents", "ratio_minimarkets_to_arterial"],
      cover_rows)
write(f"{DOCS}/verify_minimarket-pasar-by-chain.csv",
      ["outlet_layer", "chain", "n_minimarket", f"n_within_{R_RULE}m", "share_within",
       "median_nearest_market_m", "p25_m", "p75_m"],
      chain_rows)
write(f"{DOCS}/verify_warung-distance-bands.csv",
      ["outlet_layer", "distance_from", "stratum", "band", "residents", "share_residents",
       "n_warung", "share_warung", "warung_per_10k"],
      band_rows)
print(f"\n  Reminder: P1/P2 are not the official market list.")
