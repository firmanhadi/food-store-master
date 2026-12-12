#!/usr/bin/env python3
"""
Catchments along the road network: which outlet is nearest to each resident, Kota Semarang.

Usage (from the repo root, after import_google_scrape.py and
analyze_minimarket_pasar_buffers.py):
    python3 scripts/semarang/analyze_catchments_network.py

Every populated WorldPop pixel is assigned to its nearest outlet by walking distance along
OSM roads (semarang_network.py). Three assignments:

  1  among ALL grocery outlets: what kind of outlet is nearest to each resident
  2  among confirmed minimarkets only: residents per minimarket (its catchment), by chain
     and by kecamatan. A small catchment means many minimarkets share few residents.
  3  among the cleaned OSM markets (set P1) only: each market's catchment, and inside its
     walkable part (residents within WALK_M by road) how many residents have a minimarket,
     or any modern outlet, nearer than the market.

Outlets: merged layer (import_google_scrape.py); minimarkets without master-only chain
points that no Google source confirms; warung = toko kelontong, unvalidated and incomplete.
A catchment is "nearest by distance" only. It says nothing about where people actually
shop: prices, range, habit and vehicles are not in the data. Road distances are upper
bounds (no footpaths or alleys in the road file).

Outputs: docs/semarang/verify_catchment-nearest-type.csv   assignment 1
         docs/semarang/verify_catchment-minimarket.csv     assignment 2, summaries only
         docs/semarang/verify_catchment-market.csv         assignment 3, one row per market
"""
import csv
import json
import re

import duckdb
import numpy as np
import rasterio
import rasterio.features
from shapely.geometry import shape

from semarang_network import D, Network, to_m

DOCS = "docs/semarang"
WALK_M = 1000
NEAR_M = 500


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def chain_of(name):
    n = (name or "").lower()
    if re.search(r"alfa\s?mart", n):
        return "Alfamart"
    if "indomaret" in n or "indomart" in n:
        return "Indomaret"
    if "alfamidi" in n:
        return "Alfamidi"
    return "other"


def wq(values, weights, qs):
    o = np.argsort(values)
    c = np.cumsum(weights[o]) / weights.sum()
    return [float(values[o][min(np.searchsorted(c, q), len(o) - 1)]) for q in qs]


# ---- residents -----------------------------------------------------------------------
with open(f"{D}/semarang_kecamatan.geojson") as f:
    feats = json.load(f)["features"]
kec_names = [ft["properties"]["name"] for ft in feats]
kec_shapes = [shape(ft["geometry"]) for ft in feats]
with rasterio.open(f"{D}/worldpop_semarang_2020.tif") as r:
    band = r.read(1, masked=True)
    label = rasterio.features.rasterize(
        [(g, i + 1) for i, g in enumerate(kec_shapes)],
        out_shape=band.shape, transform=r.transform, fill=0, dtype="int32")
    rows, cols = np.nonzero(label)
    plon, plat = rasterio.transform.xy(r.transform, rows, cols)
pv = band[rows, cols]
pv = np.where(np.ma.getmaskarray(pv) | (pv.data < 0), 0.0, pv.data).astype(float)
keep = pv > 0
pv = pv[keep]
P = to_m(np.asarray(plon)[keep], np.asarray(plat)[keep])
pkec = np.array(kec_names)[label[rows, cols][keep] - 1]
POP = pv.sum()

# ---- outlets -------------------------------------------------------------------------
con = duckdb.connect()
out = con.execute(f"select cat, name, src, lat, lon from "
                  f"read_parquet('{D}/semarang_outlets_best_scrape.parquet')").fetchall()
with open(f"{DOCS}/verify_pasar-layer-cleaned.csv") as f:
    p1 = [r for r in csv.DictReader(f) if r["pasar_set"] == "P1 OSM only"]
mini = [o for o in out if o[0] == "minimarket" and o[2] != "best:master"]
sup = [o for o in out if o[0] == "supermarket"]
war = [o for o in out if o[0] == "toko_kelontong"]
mini_chain = np.array([chain_of(o[1]) for o in mini])
M = to_m([o[4] for o in mini], [o[3] for o in mini])
S = to_m([o[4] for o in sup], [o[3] for o in sup])
W = to_m([o[4] for o in war], [o[3] for o in war])
K = to_m([float(r["lon"]) for r in p1], [float(r["lat"]) for r in p1])

net = Network()
d_mini, i_mini = net.nearest_target(P, M)
d_sup, _ = net.nearest_target(P, S)
d_war, _ = net.nearest_target(P, W)
d_mkt, i_mkt = net.nearest_target(P, K)
d_modern = np.minimum(d_mini, d_sup)

# ---- 1. what kind of outlet is nearest -----------------------------------------------
h("1. Nearest grocery outlet of any kind, by road")
stack = np.column_stack([d_war, d_mini, d_sup, d_mkt])
kind = np.array(["warung", "minimarket", "supermarket", "market"])[stack.argmin(axis=1)]
d_any = stack.min(axis=1)
type_rows = []
print(f"  {'nearest outlet is a':20s} {'outlets':>8s} {'residents':>10s} {'share':>7s} "
      f"{f'within {NEAR_M} m':>13s} {'share':>7s}")
for k, n_out in [("warung", len(war)), ("minimarket", len(mini)), ("supermarket", len(sup)),
                 ("market", len(p1))]:
    s = kind == k
    near = s & (d_any <= NEAR_M)
    print(f"  {k:20s} {n_out:>8,} {pv[s].sum():>10,.0f} {pv[s].sum() / POP * 100:>6.1f}% "
          f"{pv[near].sum():>13,.0f} {pv[near].sum() / POP * 100:>6.1f}%")
    type_rows.append((k, n_out, round(pv[s].sum()), round(pv[s].sum() / POP, 4),
                      round(pv[near].sum()), round(pv[near].sum() / POP, 4)))
far = d_any > NEAR_M
print(f"  {'(none within ' + str(NEAR_M) + ' m)':20s} {'':8s} {'':10s} {'':7s} "
      f"{pv[far].sum():>13,.0f} {pv[far].sum() / POP * 100:>6.1f}%")
type_rows.append((f"none within {NEAR_M} m", "", "", "", round(pv[far].sum()),
                  round(pv[far].sum() / POP, 4)))

# ---- 2. minimarket catchments --------------------------------------------------------
h("2. Minimarket catchments — residents nearest to each confirmed minimarket")
catch = np.bincount(i_mini, weights=pv, minlength=len(mini))
catch_near = np.bincount(i_mini[d_mini <= NEAR_M], weights=pv[d_mini <= NEAR_M],
                         minlength=len(mini))
mkec = []
for o in mini:
    pt = shape({"type": "Point", "coordinates": (o[4], o[3])})
    mkec.append(next((n for n, g in zip(kec_names, kec_shapes) if g.contains(pt)), ""))
mkec = np.array(mkec)
mini_rows = []


def cline(label, sel, group):
    c = catch[sel]
    q = np.percentile(c, [10, 25, 50, 75, 90])
    print(f"  {label:18s} {int(sel.sum()):>5,} {c.mean():>8,.0f} {q[2]:>8,.0f} {q[0]:>7,.0f} "
          f"{q[4]:>7,.0f} {int((c < 500).sum()):>10,} {np.median(catch_near[sel]):>14,.0f}")
    mini_rows.append((group, label, int(sel.sum()), round(c.mean()), round(q[2]), round(q[0]),
                      round(q[1]), round(q[3]), round(q[4]), int((c < 500).sum()),
                      round(float(np.median(catch_near[sel])))))


head = (f"  {'':18s} {'n':>5s} {'mean':>8s} {'median':>8s} {'p10':>7s} {'p90':>7s} "
        f"{'under 500':>10s} {f'median <={NEAR_M}m':>14s}")
print(head)
cline("all", np.ones(len(mini), bool), "all")
for ch in ["Alfamart", "Indomaret", "Alfamidi", "other"]:
    cline(ch, mini_chain == ch, "chain")
print()
print(head)
for k in sorted(set(mkec) - {""}):
    cline(k, mkec == k, "kecamatan")

# ---- 3. market catchments ------------------------------------------------------------
h(f"3. Market catchments — residents nearest to each market, and its walkable part "
  f"(<= {WALK_M} m by road)")
market_rows = []
for j, m in enumerate(p1):
    s = i_mkt == j
    walk = s & (d_mkt <= WALK_M)
    res_all, res_walk = pv[s].sum(), pv[walk].sum()
    closer_mini = pv[walk & (d_mini < d_mkt)].sum()
    closer_modern = pv[walk & (d_modern < d_mkt)].sum()
    closer_any = pv[walk & (np.minimum(d_modern, d_war) < d_mkt)].sum()
    n_mini_in = int(((net.nearest_target(M, K[j:j + 1])[0]) <= NEAR_M).sum())
    market_rows.append((m["name"], m["kecamatan"], round(res_all), round(res_walk),
                        "" if not res_walk else round(closer_mini / res_walk, 4),
                        "" if not res_walk else round(closer_modern / res_walk, 4),
                        "" if not res_walk else round(closer_any / res_walk, 4), n_mini_in))
market_rows.sort(key=lambda t: -t[3])
print(f"  {'market':30s} {'kecamatan':17s} {'nearest for':>11s} {'walkable':>9s} "
      f"{'mini nearer':>12s} {'modern nearer':>14s} {f'mini<={NEAR_M}m road':>16s}")
for row in market_rows[:15]:
    print(f"  {row[0][:30]:30s} {row[1]:17s} {row[2]:>11,} {row[3]:>9,} "
          f"{row[4] * 100 if row[4] != '' else float('nan'):>11.1f}% "
          f"{row[5] * 100 if row[5] != '' else float('nan'):>13.1f}% {row[7]:>16,}")
walk_all = d_mkt <= WALK_M
tot = pv[walk_all].sum()
print(f"\n  residents within {WALK_M} m by road of a market: {tot:,.0f} ({tot / POP * 100:.1f}%)")
print(f"    of them a minimarket is nearer than the market for "
      f"{pv[walk_all & (d_mini < d_mkt)].sum() / tot * 100:.1f}%; a minimarket or supermarket "
      f"for {pv[walk_all & (d_modern < d_mkt)].sum() / tot * 100:.1f}%; any other outlet for "
      f"{pv[walk_all & (np.minimum(d_modern, d_war) < d_mkt)].sum() / tot * 100:.1f}%")
print(f"  residents for whom a market is the nearest outlet of all: "
      f"{pv[kind == 'market'].sum():,.0f} ({pv[kind == 'market'].sum() / POP * 100:.1f}%)")
sh = np.array([r[4] for r in market_rows if r[4] != ""])
print(f"  share of the walkable catchment nearer to a minimarket, across {len(sh)} markets: "
      f"median {np.median(sh) * 100:.1f}%, min {sh.min() * 100:.1f}%, max {sh.max() * 100:.1f}%")
nm = np.array([r[7] for r in market_rows])
print(f"  minimarkets within {NEAR_M} m by road of a market: median {np.median(nm):.0f} per "
      f"market, {int((nm == 0).sum())} markets with none")

# ---- outputs -------------------------------------------------------------------------
def write(path, header, data):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)
    print(f"  wrote {path}")


h("Outputs")
write(f"{DOCS}/verify_catchment-nearest-type.csv",
      ["nearest_outlet_type", "n_outlets", "residents", "share_residents",
       f"residents_within_{NEAR_M}m", f"share_within_{NEAR_M}m"], type_rows)
write(f"{DOCS}/verify_catchment-minimarket.csv",
      ["group", "label", "n_minimarket", "mean_residents", "median_residents", "p10", "p25",
       "p75", "p90", "n_catchment_under_500", f"median_residents_within_{NEAR_M}m"], mini_rows)
write(f"{DOCS}/verify_catchment-market.csv",
      ["market", "kecamatan", "residents_nearest", f"residents_within_{WALK_M}m_road",
       "share_minimarket_nearer", "share_modern_nearer", "share_any_outlet_nearer",
       f"n_minimarket_within_{NEAR_M}m_road"], market_rows)
