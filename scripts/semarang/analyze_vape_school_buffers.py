#!/usr/bin/env python3
"""
Vape and tobacco shops near schools, Kota Semarang.

Extends analyze_tobacco_school_buffers.py (minimarkets and warung as cigarette sellers)
to the specialist shops it could not see: Google categories "Vaporizer store",
"Tobacco shop" and "Cigar shop" from the store scrape.

Usage (from the repo root, after import_google_scrape.py):
    python3 scripts/semarang/analyze_vape_school_buffers.py

Rule
----
PP 28/2024: no sale of tobacco products or electronic cigarettes within 200 m of a
satuan pendidikan or a children's playground; no outdoor advertising within 500 m.
!! The radii follow the earlier script; the article text has not been re-read here.
   Whether TK/PAUD count as satuan pendidikan is open, so three school sets are reported.
Proximity is not a violation: licence dates, what a shop actually sells and how the 200 m
is to be measured are not in the data.

Shops
-----
Shops flagged CLOSED are dropped. A shop is counted once even if Google lists it under a
name that suggests a general store. Shops whose NAME says vape but whose category is
something else are reported separately and not added (names like "Vape Cell" are mixed).
The scrape re-finds about 91% of Google-known chain outlets (77% in Semarang Tengah), so
counts are floors.

Schools: data/semarang/schools_semarang_combined.parquet (OSM plus Dukcapil).
  A  SD, SMP, SMA          B  SMP, SMA          C  every school type except universities
  Set A is OSM only in practice and its completeness is unverified.

Distances
---------
Straight line, and along OSM roads (same network as analyze_grocery_access_network.py:
toll roads removed, long segments split, largest component, snap legs added).
As a baseline, the same shares are computed for every scraped store, to show whether
vape and tobacco shops are closer to schools than retail in general.

Outputs: docs/semarang/verify_vape-school-buffers.csv       city-wide, by set and radius
         docs/semarang/verify_vape-school-kecamatan.csv     by kecamatan (set A)
"""
import csv
import json
import re

import duckdb
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

D = "data/semarang"
DOCS = "docs/semarang"
KX, KY = 111320 * 0.99255, 111320
R_SALES, R_ADS = 200, 500
RADII = [100, R_SALES, R_ADS]
DENSIFY_M = 40
VAPE_CATS = ("Vaporizer store", "Tobacco shop", "Cigar shop")
SCHOOL_SETS = [
    ("A SD/SMP/SMA", {"SD", "SMP", "SMA"}),
    ("B SMP/SMA", {"SMP", "SMA"}),
    ("C all except universities", None),
]


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def to_m(lon, lat):
    return np.column_stack([np.asarray(lon, float) * KX, np.asarray(lat, float) * KY])


con = duckdb.connect()
stores = con.execute(
    f"select name, g_category, kec, lat, lon from "
    f"read_parquet('{D}/google_scrape_stores.parquet') where not closed").fetchall()
shops = [s for s in stores if s[1] in VAPE_CATS]
named = [s for s in stores if s[1] not in VAPE_CATS
         and re.search(r"\bvape|vapor|vapestore", s[0] or "", re.I)]
schools = con.execute(
    f"select name, level, lat, lon from read_parquet('{D}/schools_semarang_combined.parquet') "
    "where level <> 'PT'").fetchall()

h("Layers")
print(f"  shops: {len(shops):,} (" + ", ".join(
    f"{c} {sum(s[1] == c for s in shops):,}" for c in VAPE_CATS) + ")")
print(f"  other stores with 'vape' in the name, not added: {len(named):,}")
print(f"  all scraped stores (baseline): {len(stores):,}")
print(f"  schools except universities: {len(schools):,}")

# ---- road graph (as in analyze_grocery_access_network.py) ----------------------------
with open(f"{D}/osm_roads_semarang.json") as f:
    roads = json.load(f)
nid = {k: i for i, k in enumerate(roads["nodes"])}
ll = np.array(list(roads["nodes"].values()))
XY = [to_m(ll[:, 0], ll[:, 1])]
n_nodes = len(ll)
eu, ev, ew = [], [], []
for w in roads["ways"]:
    if w["highway"] in ("motorway", "motorway_link"):
        continue
    ii = np.array([nid[str(i)] for i in w["nodes"] if str(i) in nid])
    if len(ii) < 2:
        continue
    a, b = ii[:-1], ii[1:]
    A, B = XY[0][a], XY[0][b]
    L = np.hypot(*(B - A).T)
    short = L <= DENSIFY_M
    eu.append(a[short]); ev.append(b[short]); ew.append(L[short])
    for j in np.nonzero(~short)[0]:
        k = int(np.ceil(L[j] / DENSIFY_M))
        XY.append(A[j] + (B[j] - A[j]) * (np.arange(1, k) / k)[:, None])
        ids = np.concatenate([[a[j]], n_nodes + np.arange(k - 1), [b[j]]])
        n_nodes += k - 1
        eu.append(ids[:-1]); ev.append(ids[1:]); ew.append(np.full(k, L[j] / k))
XY = np.vstack(XY)
eu, ev, ew = map(np.concatenate, (eu, ev, ew))
G = csr_matrix((ew, (eu, ev)), shape=(n_nodes, n_nodes))
G = G.maximum(G.T)
comp = connected_components(G, directed=False)[1]
on_main = np.nonzero(comp == np.bincount(comp).argmax())[0]
tree = cKDTree(XY[on_main])
gi, gj = G.nonzero()


def road_to_nearest(points, targets):
    """Road distance from each point to the nearest target, snap legs included."""
    td, ti = tree.query(targets)
    best = {}
    for node, d0 in zip(on_main[ti], td):
        if d0 < best.get(node, np.inf):
            best[node] = d0
    s_nodes, s_w = np.fromiter(best.keys(), int), np.fromiter(best.values(), float)
    V = n_nodes
    G2 = csr_matrix((np.concatenate([G.data, s_w + 1e-6]),
                     (np.concatenate([gi, np.full(len(s_nodes), V)]),
                      np.concatenate([gj, s_nodes]))), shape=(V + 1, V + 1))
    dist = dijkstra(G2, directed=True, indices=V)
    pd_, pi = tree.query(points)
    return pd_ + dist[on_main[pi]]


SH = to_m([s[4] for s in shops], [s[3] for s in shops])
ST = to_m([s[4] for s in stores], [s[3] for s in stores])
shop_kec = np.array([s[2] for s in shops])

# ---- city-wide -----------------------------------------------------------------------
h("Shops near schools — straight line and along roads")
rows = []
keep_a = None
for label, levels in SCHOOL_SETS:
    sc = [s for s in schools if levels is None or s[1] in levels]
    SC = to_m([s[3] for s in sc], [s[2] for s in sc])
    sc_tree = cKDTree(SC)
    d_st = {"straight": sc_tree.query(SH)[0], "road": road_to_nearest(SH, SC)}
    base = {"straight": sc_tree.query(ST)[0], "road": road_to_nearest(ST, SC)}
    d_school = {"straight": cKDTree(SH).query(SC)[0], "road": road_to_nearest(SC, SH)}
    if label.startswith("A"):
        keep_a = (sc, d_st, d_school)
    print(f"\n  --- set {label}: {len(sc):,} schools ---")
    print(f"  {'measure':>9s} {'radius':>7s} {'shops in':>9s} {'share':>7s} {'all stores':>11s} "
          f"{'ratio':>6s} {'schools with a shop':>20s} {'share':>7s}")
    for m in ("straight", "road"):
        for r in RADII:
            n_in = int((d_st[m] <= r).sum())
            sh = n_in / len(shops)
            bsh = float((base[m] <= r).mean())
            n_sc = int((d_school[m] <= r).sum())
            print(f"  {m:>9s} {r:>6,}m {n_in:>9,} {sh * 100:>6.1f}% {bsh * 100:>10.1f}% "
                  f"{sh / bsh:>6.2f} {n_sc:>20,} {n_sc / len(sc) * 100:>6.1f}%")
            rows.append((label, len(sc), m, r, len(shops), n_in, round(sh, 4), round(bsh, 4),
                         round(sh / bsh, 3), n_sc, round(n_sc / len(sc), 4)))
    q = np.percentile(d_st["straight"], [25, 50, 75])
    print(f"  nearest school from each shop, straight: p25 {q[0]:.0f} m, median {q[1]:.0f} m, "
          f"p75 {q[2]:.0f} m; by road median {np.median(d_st['road']):.0f} m")

# ---- by kecamatan and by category (set A) --------------------------------------------
sc, d_st, d_school = keep_a
h(f"Set A — by shop category and by kecamatan, R = {R_SALES} m")
print(f"  {'category':18s} {'shops':>6s} {'straight':>9s} {'road':>6s}")
for c in VAPE_CATS:
    sel = np.array([s[1] == c for s in shops])
    print(f"  {c:18s} {int(sel.sum()):>6,} {int((d_st['straight'][sel] <= R_SALES).sum()):>9,} "
          f"{int((d_st['road'][sel] <= R_SALES).sum()):>6,}")
kec_rows = []
print(f"\n  {'kecamatan':18s} {'shops':>6s} {'<=200 straight':>15s} {'<=200 road':>11s} "
      f"{'<=500 straight':>15s}")
for k in sorted(set(shop_kec)):
    sel = shop_kec == k
    v = [int(sel.sum()), int((d_st["straight"][sel] <= R_SALES).sum()),
         int((d_st["road"][sel] <= R_SALES).sum()), int((d_st["straight"][sel] <= R_ADS).sum())]
    print(f"  {k:18s} {v[0]:>6,} {v[1]:>15,} {v[2]:>11,} {v[3]:>15,}")
    kec_rows.append([k] + v)

with open(f"{DOCS}/verify_vape-school-buffers.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["school_set", "n_schools", "measure", "radius_m", "n_shops", "n_shops_within",
                "share_shops_within", "share_all_stores_within", "ratio_to_all_stores",
                "n_schools_with_shop", "share_schools_with_shop"])
    w.writerows(rows)
with open(f"{DOCS}/verify_vape-school-kecamatan.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kecamatan", "n_shops", f"n_within_{R_SALES}m_straight",
                f"n_within_{R_SALES}m_road", f"n_within_{R_ADS}m_straight"])
    w.writerows(kec_rows)
print(f"\n  wrote {DOCS}/verify_vape-school-buffers.csv\n  wrote {DOCS}/verify_vape-school-kecamatan.csv")
