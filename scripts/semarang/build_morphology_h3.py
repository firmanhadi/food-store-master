#!/usr/bin/env python3
"""
Urban morphology typology of Kota Semarang on the H3 grid.

Usage (from the repo root, after build_grid.py and analyze_street_centrality.py):
    python3 scripts/semarang/build_morphology_h3.py [k]

Each H3 resolution 8 cell (about 0.74 km2) is described by its terrain, land cover, street
pattern, population and commercial intensity.

Two steps, because a single clustering only separates town from countryside and puts
two thirds of residents into one type:
  1  by rule: cells with fewer than OPEN_POP residents per km2, or almost no roads, are
     set aside as O, open land.
  2  the remaining, lived-in cells are grouped into k types with k-means on standardised
     measures. Without an argument, k is the value between K_MIN and K_MAX with the best
     silhouette score. Types are numbered from the most to the least densely populated.
  3  type 1, the dense city, still holds more than half of all residents, so it is split
     again on form alone (FORM: no land cover) into k2 sub-types, lettered from the most
     to the least commercial: 1a, 1b, ...
Silhouette scores are low (about 0.2): the city is a continuum and the types are a
convenient partition of it, not sharply separate kinds of place.

    python3 scripts/semarang/build_morphology_h3.py [k [k2]]

Measures
--------
  terrain      elev_m, slope_deg     surface interpolated from RBI 1:25,000 contours
                                     (12.5 m interval), spot heights and the coastline
  land cover   settlement_share, sawah_share, dryland_share (kebun + ladang),
               RBI polygons rasterised on the WorldPop pixel grid
  streets      road_km_km2, junction_km2 (nodes joining 3 or more segments),
               deadend_ratio (dead ends / (dead ends + junctions)), segment_m (mean
               length), orient_entropy (0 = one street direction, 1 = all directions
               alike; a regular grid scores low), arterial_share (of road length),
               centrality_pct (mean betweenness percentile, 1,000 m radius)
  buildings    bld_km2 (footprints per km2), coverage (footprint area / cell area),
               footprint_m2 (median footprint), large_share (share of footprint area in
               buildings over LARGE_M2: sheds, malls, factories, campuses).
               Overture buildings, a mix of OSM and machine-detected footprints; a
               building belongs to the cell holding a point inside it. Heights and floor
               counts are almost entirely missing in Semarang, so form is two-dimensional.
               Download once (about 100 MB):
                 overturemaps download --bbox=110.26,-7.13,110.52,-6.92 -f geoparquet \
                   --type=building -o data/semarang/overture_buildings/buildings_semarang.parquet
               Without the file the building measures are left out.
  people       pop_km2 (WorldPop 2020)
  commerce     places_km2 (all Google-scrape stores)

Limits
------
* Machine-detected footprints merge terraced houses and miss small or tree-covered ones,
  so counts and median sizes are indicative. No heights.
* The RBI sheets carry no survey date; land cover may be older than the other layers.
* 0.74 km2 cells mix fabrics. Resolution 9 would separate them better but leaves too few
  streets and stores per cell for stable measures.
* The types describe form today. Nothing here shows how the city grew.

Inputs:  docs/semarang/verify_grid-h3r8.csv, data/semarang/street_centrality_edges.parquet,
         data/semarang/rbi/KotaSemarang/RBI25K_*.shp, worldpop_semarang_2020.tif,
         semarang_kecamatan.geojson
Outputs: docs/semarang/verify_morphology-h3r8.csv         measures and type per cell
         docs/semarang/verify_morphology-types.csv        mean profile of each type
         docs/semarang/verify_morphology-kecamatan.csv    share of each kecamatan's residents
                                                          by type
         docs/semarang/verify_morphology-outlets.csv      minimarkets, warung and stores by type
"""
import csv
import json
import os
import sys

import geopandas as gpd
import h3
import numpy as np
import rasterio
import rasterio.features
import shapely
from pyproj import Transformer
from scipy.interpolate import griddata
from shapely.geometry import shape
from shapely.ops import unary_union
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

D = "data/semarang"
DOCS = "docs/semarang"
RBI = f"{D}/rbi/KotaSemarang/RBI25K_"
RES = 8
K_MIN, K_MAX = 4, 7
OPEN_POP = 300                 # residents per km2 below which a cell is not clustered
OPEN_ROAD = 0.5                # km of road per km2 below which a cell is not clustered
K2_MIN, K2_MAX = 3, 4
FORM = ["pop_km2", "elev_m", "slope_deg", "junction_km2", "deadend_ratio", "segment_m",
        "orient_entropy", "arterial_share", "centrality_pct", "places_km2"]
MIN_AREA_KM2 = 0.15            # smaller border slivers are assigned a type, not used to fit
KX, KY = 111320 * 0.99255, 111320
BUILDINGS = f"{D}/overture_buildings/buildings_semarang.parquet"
LARGE_M2 = 500
ARTERIAL = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
# Names given after reading the profiles of the k = 4, k2 = 3 run on the six-scan data with
# Overture buildings. They are a reading of the numbers, not field knowledge. If the inputs
# or k change, the codes can land on different places: read the profiles again before
# trusting the names.
TYPE_NAMES = {
    "1a": "Fine-grained residential",    # small footprints, few large buildings, gentle slopes
    "1b": "Compact lowland city",        # flat, about 17 m, densest, 41% of the ground built on
    "1c": "Coarse-grained mixed",        # most arterial road, 30% of footprint in large buildings
    "2": "Lowland large-building belt",  # flat coast, 58% of footprint in large buildings
    "3": "Upland suburbs",               # about 175 m, dry fields and gardens between housing
    "4": "Sparse upland villages",       # few, long streets, many dead ends
    "O": "Open land",                    # set aside by rule
}


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# ---- grid ----------------------------------------------------------------------------
with open(f"{DOCS}/verify_grid-h3r{RES}.csv") as f:
    grid = list(csv.DictReader(f))
idx = {r["cell_id"]: i for i, r in enumerate(grid)}
n = len(grid)
area = np.array([float(r["area_km2"]) for r in grid])
pop = np.array([float(r["pop"]) for r in grid])
places = np.array([float(r["n_places"]) for r in grid])
kec = np.array([r["kecamatan"] for r in grid])

# ---- pixels: terrain and land cover --------------------------------------------------
with open(f"{D}/semarang_kecamatan.geojson") as f:
    city = unary_union([shape(ft["geometry"]) for ft in json.load(f)["features"]])
with rasterio.open(f"{D}/worldpop_semarang_2020.tif") as r:
    tr, shp = r.transform, (r.height, r.width)
incity = rasterio.features.rasterize([(city, 1)], out_shape=shp, transform=tr, fill=0,
                                     dtype="uint8").astype(bool)
rr, cc = np.nonzero(incity)
plon, plat = rasterio.transform.xy(tr, rr, cc)
pcell = np.array([idx.get(h3.latlng_to_cell(float(a), float(o), RES), -1)
                  for o, a in zip(plon, plat)])
ok = pcell >= 0


def cell_mean(values):
    s = np.bincount(pcell[ok], weights=values[ok], minlength=n)
    c = np.bincount(pcell[ok], minlength=n)
    return s / np.maximum(c, 1)


def read(name):
    return gpd.read_file(f"{RBI}{name}.shp")


# elevation surface from contours, spot heights and the coastline (0 m)
pts, val = [], []
kontur = read("KONTUR_LN_25K")
for geom, v in zip(kontur.geometry, kontur["VALKNT"]):
    c = shapely.get_coordinates(shapely.segmentize(geom, 0.0005))
    pts.append(c); val.append(np.full(len(c), float(v)))
spot = read("SPOTHEIGHT_PT_25K")
pts.append(shapely.get_coordinates(spot.geometry.to_numpy())); val.append(spot["ELEVAS"].to_numpy(float))
coast = read("GARISRPANTAI_LN_25K")
c = shapely.get_coordinates(shapely.segmentize(coast.geometry.to_numpy(), 0.0005))
pts.append(c); val.append(np.zeros(len(c)))
pts, val = np.vstack(pts), np.concatenate(val)
gy, gx = np.mgrid[0:shp[0], 0:shp[1]]
glon, glat = rasterio.transform.xy(tr, gy.ravel(), gx.ravel())
G = np.column_stack([glon, glat])
elev = griddata(pts, val, G, method="linear")
miss = np.isnan(elev)
elev[miss] = griddata(pts, val, G[miss], method="nearest")
elev = elev.reshape(shp)
dzdy, dzdx = np.gradient(elev, abs(tr.e) * KY, abs(tr.a) * KX)
slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
elev_m, slope_deg = cell_mean(elev[rr, cc]), cell_mean(slope[rr, cc])


def cover(names):
    geoms = [g for nm in names for g in read(nm).geometry if g is not None and not g.is_empty]
    ras = rasterio.features.rasterize([(g, 1) for g in geoms], out_shape=shp, transform=tr,
                                      fill=0, dtype="uint8")
    return cell_mean(ras[rr, cc].astype(float))


settlement = cover(["PEMUKIMAN_AR", "BANGUNAN_AR"])
sawah = cover(["AGRISAWAH_AR"])
dryland = cover(["AGRIKEBUN_AR", "AGRILADANG_AR"])

# ---- streets -------------------------------------------------------------------------
edges = gpd.read_parquet(f"{D}/street_centrality_edges.parquet")
to_ll = Transformer.from_crs(32749, 4326, always_xy=True)
geom = edges.geometry.to_numpy()
first = shapely.get_coordinates(shapely.get_point(geom, 0))
last = shapely.get_coordinates(shapely.get_point(geom, -1))
length = edges["length_m"].to_numpy()
mid = shapely.get_coordinates(shapely.line_interpolate_point(geom, 0.5, normalized=True))


def cells_of(xy):
    lo, la = to_ll.transform(xy[:, 0], xy[:, 1])
    return np.array([idx.get(h3.latlng_to_cell(float(a), float(o), RES), -1)
                     for o, a in zip(lo, la)])


ecell = cells_of(mid)
eok = ecell >= 0
road_m = np.bincount(ecell[eok], weights=length[eok], minlength=n)
n_seg = np.bincount(ecell[eok], minlength=n)
art = edges["highway"].isin(ARTERIAL).to_numpy()
art_m = np.bincount(ecell[eok & art], weights=length[eok & art], minlength=n)

b = edges["betweenness_1000"].to_numpy()
inc = edges["in_city"].to_numpy()
order = np.argsort(b[inc])
pct = np.interp(b, b[inc][order], np.cumsum(length[inc][order]) / length[inc].sum() * 100)
cent = np.bincount(ecell[eok], weights=(pct * length)[eok], minlength=n) / np.maximum(road_m, 1)

# street direction: length-weighted histogram of bearings folded to 0-180 degrees, 18 bins
bearing = np.degrees(np.arctan2(last[:, 0] - first[:, 0], last[:, 1] - first[:, 1])) % 180
bins = np.minimum((bearing / 10).astype(int), 17)
hist = np.zeros((n, 18))
np.add.at(hist, (ecell[eok], bins[eok]), length[eok])
p = hist / np.maximum(hist.sum(axis=1, keepdims=True), 1)
orient = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(axis=1) / np.log(18)

# junctions and dead ends from segment end points
ends = np.round(np.vstack([first, last]), 1)
uniq, inv, deg = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
ncell = cells_of(uniq)
nok = ncell >= 0
junction = np.bincount(ncell[nok & (deg >= 3)], minlength=n)
deadend = np.bincount(ncell[nok & (deg == 1)], minlength=n)

a = np.maximum(area, 1e-9)

# ---- buildings -----------------------------------------------------------------------
B = {}
if os.path.exists(BUILDINGS):
    bld = gpd.read_parquet(BUILDINGS, columns=["sources", "geometry"])
    rp = bld.geometry.representative_point()
    bcell = np.array([idx.get(h3.latlng_to_cell(float(y), float(x), RES), -1)
                      for x, y in zip(rp.x.to_numpy(), rp.y.to_numpy())])
    barea = bld.geometry.to_crs(32749).area.to_numpy()
    bok = (bcell >= 0) & shapely.contains_xy(city, rp.x.to_numpy(), rp.y.to_numpy())
    n_b = np.bincount(bcell[bok], minlength=n)
    sum_a = np.bincount(bcell[bok], weights=barea[bok], minlength=n)
    big = bok & (barea > LARGE_M2)
    sum_big = np.bincount(bcell[big], weights=barea[big], minlength=n)
    med = np.zeros(n)
    o = np.argsort(bcell[bok], kind="stable")
    cs, ar = bcell[bok][o], barea[bok][o]
    for c_, grp in zip(*np.unique(cs, return_index=True)):
        end = grp + n_b[c_]
        med[c_] = np.median(ar[grp:end])
    B = {"bld_km2": n_b / a, "coverage": sum_a / 1e6 / a, "footprint_m2": med,
         "large_share": sum_big / np.maximum(sum_a, 1)}
    src = {}
    for v in bld["sources"][bok][::20]:
        k = v[0].get("dataset") if v is not None and len(v) else "?"
        src[k] = src.get(k, 0) + 1
    tot = sum(src.values())
    h("Buildings")
    print(f"  {int(bok.sum()):,} footprints in the city, {sum_a.sum() / 1e6:.1f} km2 "
          f"({sum_a.sum() / 1e6 / area.sum() * 100:.1f}% of the area); median "
          f"{np.median(barea[bok]):.0f} m2; over {LARGE_M2} m2: {int(big.sum()):,}")
    print("  source of footprints (1 in 20 sampled): " + ", ".join(
        f"{k} {v / tot * 100:.0f}%" for k, v in sorted(src.items(), key=lambda t: -t[1])))
M = {
    "pop_km2": pop / a,
    "settlement_share": settlement,
    "sawah_share": sawah,
    "dryland_share": dryland,
    "elev_m": elev_m,
    "slope_deg": slope_deg,
    "road_km_km2": road_m / 1000 / a,
    "junction_km2": junction / a,
    "deadend_ratio": deadend / np.maximum(deadend + junction, 1),
    "segment_m": road_m / np.maximum(n_seg, 1),
    "orient_entropy": orient,
    "arterial_share": art_m / np.maximum(road_m, 1),
    "centrality_pct": cent,
    "places_km2": places / a,
}
M.update(B)
LOG = {"pop_km2", "road_km_km2", "junction_km2", "places_km2", "elev_m", "segment_m",
       "bld_km2", "footprint_m2"}
FORM = FORM + list(B)
names = list(M)
X = np.column_stack([np.log1p(np.maximum(M[k], 0)) if k in LOG else M[k] for k in names])
lived = (M["pop_km2"] >= OPEN_POP) & (M["road_km_km2"] >= OPEN_ROAD)
fit = lived & (area >= MIN_AREA_KM2)
sc = StandardScaler().fit(X[fit])
Z = sc.transform(X)

h("Choosing k")
scores = {}
for k in range(3, 10):
    lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Z[fit])
    scores[k] = silhouette_score(Z[fit], lab)
    print(f"  k = {k}: silhouette {scores[k]:.3f}")
K = int(sys.argv[1]) if len(sys.argv) > 1 else max(range(K_MIN, K_MAX + 1), key=scores.get)
km = KMeans(n_clusters=K, n_init=50, random_state=0).fit(Z[fit])
raw = km.predict(Z)
dens = [pop[lived & (raw == c)].sum() / area[lived & (raw == c)].sum() for c in range(K)]
rank = {c: str(i + 1) for i, c in enumerate(np.argsort(dens)[::-1])}
typ = np.array([rank[c] for c in raw], dtype=object)
typ[~lived] = "O"
print(f"  using k = {K}: {int(lived.sum())} lived-in cells ({fit.sum()} of at least "
      f"{MIN_AREA_KM2} km2 used to fit); {int((typ == 'O').sum())} open land")

h("Splitting type 1, the dense city, on form")
core = typ == "1"
cfit = core & fit
Xf = np.column_stack([X[:, names.index(k)] for k in FORM])
Zf = StandardScaler().fit(Xf[cfit]).transform(Xf)
s2 = {}
for k in range(2, 7):
    lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Zf[cfit])
    s2[k] = silhouette_score(Zf[cfit], lab)
    print(f"  k2 = {k}: silhouette {s2[k]:.3f}")
K2 = int(sys.argv[2]) if len(sys.argv) > 2 else max(range(K2_MIN, K2_MAX + 1), key=s2.get)
km2 = KMeans(n_clusters=K2, n_init=50, random_state=0).fit(Zf[cfit])
sub = km2.predict(Zf)
comm = [places[core & (sub == c)].sum() / area[core & (sub == c)].sum() for c in range(K2)]
letter = {c: "abcdef"[i] for i, c in enumerate(np.argsort(comm)[::-1])}
for i in np.nonzero(core)[0]:
    typ[i] = "1" + letter[sub[i]]
TYPES = ["1" + "abcdef"[i] for i in range(K2)] + [str(t) for t in range(2, K + 1)] + ["O"]
print(f"  using k2 = {K2}: {int(core.sum())} cells")

h("Type profiles (area-weighted means; shares of the city in the first columns)")
cols = ["cells", "area", "residents"] + names
print("  type " + " ".join(f"{c[:11]:>11s}" for c in cols))
type_rows = []
for t in TYPES:
    s = typ == t
    w = area[s]
    prof = [float((M[k][s] * w).sum() / w.sum()) for k in names]
    prof[0] = float(pop[s].sum() / w.sum())
    row = [int(s.sum()), area[s].sum() / area.sum(), pop[s].sum() / pop.sum()] + prof
    print(f"  {t:>4s} {row[0]:>11d} {row[1] * 100:>10.1f}% {row[2] * 100:>10.1f}% "
          + " ".join(f"{v:>11.2f}" for v in prof))
    type_rows.append([t, TYPE_NAMES.get(t, "")] + [row[0], round(row[1], 4), round(row[2], 4)]
                     + [round(v, 3) for v in prof])

h("Outlets by type")
mini_c = np.array([float(r["n_minimarket_confirmed"]) for r in grid])
war_c = np.array([float(r["n_warung"]) for r in grid])
store_rows = []
print(f"  {'type':28s} {'residents':>10s} {'mini':>6s} {'/10k':>6s} {'warung':>7s} {'/10k':>6s} "
      f"{'warung/mini':>12s} {'stores/km2':>11s}")
for t in TYPES:
    s = typ == t
    nm, nw, pp = mini_c[s].sum(), war_c[s].sum(), pop[s].sum()
    print(f"  {t + ' ' + TYPE_NAMES.get(t, ''):28s} {pp:>10,.0f} {nm:>6,.0f} {nm / pp * 1e4:>6.2f} "
          f"{nw:>7,.0f} {nw / pp * 1e4:>6.2f} {nw / max(nm, 1):>12.2f} "
          f"{places[s].sum() / area[s].sum():>11.1f}")
    store_rows.append([t, TYPE_NAMES.get(t, ""), round(pp), int(nm), round(nm / pp * 1e4, 2),
                       int(nw), round(nw / pp * 1e4, 2), round(nw / max(nm, 1), 2),
                       round(places[s].sum() / area[s].sum(), 1)])
with open(f"{DOCS}/verify_morphology-outlets.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["type", "type_name", "residents", "n_minimarket_confirmed", "minimarket_per_10k",
                "n_warung", "warung_per_10k", "warung_per_minimarket", "stores_per_km2"])
    w.writerows(store_rows)

h("Share of each kecamatan's residents by type")
kec_rows = []
print(f"  {'kecamatan':18s} " + " ".join(f"{t:>6s}" for t in TYPES))
for k in sorted(set(kec)):
    s = kec == k
    sh = [pop[s & (typ == t)].sum() / pop[s].sum() for t in TYPES]
    print(f"  {k:18s} " + " ".join(f"{v * 100:>5.0f}%" for v in sh))
    kec_rows.append([k] + [round(float(v), 4) for v in sh])

with open(f"{DOCS}/verify_morphology-h3r{RES}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cell_id", "lon", "lat", "kecamatan", "area_km2", "type", "type_name"] + names)
    for i, r in enumerate(grid):
        w.writerow([r["cell_id"], r["lon"], r["lat"], r["kecamatan"], r["area_km2"], typ[i],
                    TYPE_NAMES.get(typ[i], "")] + [round(float(M[k][i]), 3) for k in names])
with open(f"{DOCS}/verify_morphology-types.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["type", "type_name", "n_cells", "share_area", "share_residents"] + names)
    w.writerows(type_rows)
with open(f"{DOCS}/verify_morphology-kecamatan.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kecamatan"] + [f"share_residents_type_{t}" for t in TYPES])
    w.writerows(kec_rows)
print(f"\n  wrote {DOCS}/verify_morphology-h3r{RES}.csv\n  wrote {DOCS}/verify_morphology-types.csv"
      f"\n  wrote {DOCS}/verify_morphology-kecamatan.csv")
