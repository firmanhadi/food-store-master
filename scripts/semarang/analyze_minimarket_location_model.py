#!/usr/bin/env python3
"""
Where minimarkets locate: a street-segment model, Kota Semarang.

Usage (from the repo root, after analyze_street_centrality.py and
analyze_minimarket_pasar_edges.py):
    python3 scripts/semarang/analyze_minimarket_location_model.py

Question
--------
Once the street's position in the network, its class and the people living around it are
accounted for, is a street within 500 m of a traditional market more or less likely to
hold a minimarket? If the 500 m rule of Perwal 39/2014 kept minimarkets away, the rate
inside the radius would be well below 1; if markets attracted them, above 1.

Model
-----
Unit: every in-city street segment that is not a service road (parking aisles and
driveways are not sites). Outcome: the number of outlets whose nearest such segment it is
(within SNAP_M). Poisson regression with segment length as exposure, so coefficients are
rate ratios per metre of street. Standard errors are clustered by H3 resolution 8 cell,
because neighbouring segments are not independent.

Predictors
  market band     distance from the segment to the nearest market outline (set P1; outlines
                  from analyze_minimarket_pasar_edges.py): 0-250, 250-500, 500-1,000 m,
                  against beyond 1,000 m
  centrality      betweenness percentile within 1,000 m, per 10 percentile points
  road class      arterial, tertiary/unclassified, against residential/living street
  residents       people within POP_R metres (WorldPop 2020), per doubling
  kecamatan       fixed effects in the last model

Models  M1 market bands only; M2 + residents and road class; M3 + centrality;
        M4 + kecamatan fixed effects.
Outcomes  chain minimarkets (Alfamart, Indomaret, Alfamidi), all confirmed minimarkets,
          and warung for contrast.

Also reported: the share of minimarkets expected within 500 m of a market if location
depended only on centrality, road class and residents (M3 without the market bands),
against the observed share.

Limits
------
* One snapshot. The model describes where outlets are, not where they were allowed or
  refused, and not whether the rule changed anything after 2014.
* No rents, land use zoning, parcel sizes or competitors' positions.
* Centrality comes from the street network's shape only.
* Warung are from an incomplete, unvalidated scrape.

Outputs: docs/semarang/verify_location-model.csv            rate ratios, all models
         docs/semarang/verify_location-model-expected.csv   expected against observed share
"""
import csv
import re
import warnings

import duckdb
import geopandas as gpd
import h3
import numpy as np
import rasterio
import shapely
import statsmodels.api as sm
from pyproj import Transformer
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
D = "data/semarang"
DOCS = "docs/semarang"
SNAP_M = 100
POP_R = 500
ARTERIAL = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
MIDDLE = {"tertiary", "tertiary_link", "unclassified"}
CHAIN = re.compile(r"alfa\s?mart|indomaret|indomart|alfamidi", re.I)
to_utm = Transformer.from_crs(4326, 32749, always_xy=True)
to_ll = Transformer.from_crs(32749, 4326, always_xy=True)


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# ---- candidate segments --------------------------------------------------------------
e = gpd.read_parquet(f"{D}/street_centrality_edges.parquet")
e = e[e["in_city"] & (e["highway"] != "service")].reset_index(drop=True)
geom = e.geometry.to_numpy()
length = e["length_m"].to_numpy()
mid = shapely.get_coordinates(shapely.line_interpolate_point(geom, 0.5, normalized=True))
n = len(e)

b = e["betweenness_1000"].to_numpy()
o = np.argsort(b)
cent = np.interp(b, b[o], np.cumsum(length[o]) / length.sum() * 100) / 10     # per 10 points
arterial = e["highway"].isin(ARTERIAL).to_numpy().astype(float)
middle = e["highway"].isin(MIDDLE).to_numpy().astype(float)

# residents within POP_R of the segment midpoint
with rasterio.open(f"{D}/worldpop_semarang_2020.tif") as r:
    band = r.read(1, masked=True)
    rr, cc = np.nonzero(~np.ma.getmaskarray(band) & (band.filled(0) > 0))
    plon, plat = rasterio.transform.xy(r.transform, rr, cc)
    pv = band[rr, cc].filled(0).astype(float)
px, py = to_utm.transform(np.asarray(plon), np.asarray(plat))
ptree = cKDTree(np.column_stack([px, py]))
res = np.array([pv[i].sum() for i in ptree.query_ball_point(mid, POP_R)])
log_res = np.log2(res + 50)

# distance to the nearest market outline
mk = gpd.read_parquet(f"{D}/pasar_p1_outlines.parquet").geometry.to_numpy()
d_mk = np.full(n, np.inf)
for g in mk:
    d_mk = np.minimum(d_mk, shapely.distance(geom, g))
b250 = (d_mk <= 250).astype(float)
b500 = ((d_mk > 250) & (d_mk <= 500)).astype(float)
b1000 = ((d_mk > 500) & (d_mk <= 1000)).astype(float)

# H3 cell (clusters) and kecamatan of each segment
lo, la = to_ll.transform(mid[:, 0], mid[:, 1])
cell = np.array([h3.latlng_to_cell(float(a), float(x), 8) for x, a in zip(lo, la)])
with open(f"{DOCS}/verify_grid-h3r8.csv") as f:
    cell_kec = {r["cell_id"]: r["kecamatan"] for r in csv.DictReader(f)}
kec = np.array([cell_kec.get(c, "") for c in cell])
groups = np.unique(cell, return_inverse=True)[1]
kec_names = sorted(set(kec) - {""})
K = np.column_stack([(kec == k).astype(float) for k in kec_names[1:]])

# ---- outcomes ------------------------------------------------------------------------
dense = shapely.segmentize(geom, 20)
coords, owner = shapely.get_coordinates(dense, return_index=True)
stree = cKDTree(coords)
con = duckdb.connect()
out = con.execute(f"select cat, name, src, lat, lon from "
                  f"read_parquet('{D}/semarang_outlets_best_scrape.parquet')").fetchall()


def counts(pts):
    x, y = to_utm.transform(np.array([p[1] for p in pts]), np.array([p[0] for p in pts]))
    d, i = stree.query(np.column_stack([x, y]))
    ok = d <= SNAP_M
    return np.bincount(owner[i[ok]], minlength=n).astype(float), int(ok.sum()), len(pts)


mini = [o for o in out if o[0] == "minimarket" and o[2] != "best:master"]
OUTCOMES = {
    "chain minimarkets": [(o[3], o[4]) for o in mini if CHAIN.search(o[1] or "")],
    "all minimarkets": [(o[3], o[4]) for o in mini],
    "warung": [(o[3], o[4]) for o in out if o[0] == "toko_kelontong"],
}

h("Data")
print(f"  candidate street segments {n:,}, {length.sum() / 1000:,.0f} km; "
      f"within 250 m of a market {b250.mean() * 100:.1f}% of segments, 250-500 m "
      f"{b500.mean() * 100:.1f}%, 500-1,000 m {b1000.mean() * 100:.1f}%")

TERMS = ["market 0-250 m", "market 250-500 m", "market 500-1,000 m", "residents (per doubling)",
         "arterial road", "tertiary road", "centrality (per 10 pct points)"]
BASE = [b250, b500, b1000]
DESIGNS = {
    "M1 market only": (BASE, TERMS[:3]),
    "M2 + residents, road class": (BASE + [log_res, arterial, middle], TERMS[:6]),
    "M3 + centrality": (BASE + [log_res, arterial, middle, cent], TERMS),
    "M4 + kecamatan": (BASE + [log_res, arterial, middle, cent], TERMS),
}
rows, exp_rows = [], []
for label, pts in OUTCOMES.items():
    y, n_ok, n_all = counts(pts)
    h(f"{label}: {n_ok:,} of {n_all:,} snapped; rate ratios with 95% intervals")
    print(f"  {'term':30s} " + " ".join(f"{m.split(' ')[0]:>20s}" for m in DESIGNS))
    table = {t: [] for t in TERMS}
    for mname, (cols, terms) in DESIGNS.items():
        X = np.column_stack(cols + ([K] if mname.startswith("M4") else []))
        X = sm.add_constant(X)
        fit = sm.GLM(y, X, family=sm.families.Poisson(), exposure=length).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        ci = fit.conf_int()
        for j, t in enumerate(terms, start=1):
            irr, lo_, hi_ = np.exp(fit.params[j]), np.exp(ci[j, 0]), np.exp(ci[j, 1])
            table[t].append(f"{irr:.2f} [{lo_:.2f}, {hi_:.2f}]")
            rows.append((label, mname, t, round(float(irr), 3), round(float(lo_), 3),
                         round(float(hi_), 3), round(float(fit.pvalues[j]), 4)))
        for t in TERMS:
            if t not in terms:
                table[t].append("")
    for t in TERMS:
        print(f"  {t:30s} " + " ".join(f"{v:>20s}" for v in table[t]))

    # expected share within 500 m if only centrality, road class and residents mattered
    X0 = sm.add_constant(np.column_stack([log_res, arterial, middle, cent]))
    f0 = sm.GLM(y, X0, family=sm.families.Poisson(), exposure=length).fit()
    mu = f0.predict(X0, exposure=length)
    inside = d_mk <= 500
    exp_share, obs_share = mu[inside].sum() / mu.sum(), y[inside].sum() / y.sum()
    by_len, by_res = length[inside].sum() / length.sum(), None
    print(f"\n  share within 500 m of a market: observed {obs_share * 100:.1f}%; expected from "
          f"centrality, road class and residents {exp_share * 100:.1f}%; share of street length "
          f"{by_len * 100:.1f}%")
    exp_rows.append((label, int(y.sum()), round(float(obs_share), 4), round(float(exp_share), 4),
                     round(float(by_len), 4), round(float(obs_share / exp_share), 3)))

with open(f"{DOCS}/verify_location-model.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["outcome", "model", "term", "rate_ratio", "ci_low", "ci_high", "p_value"])
    w.writerows(rows)
with open(f"{DOCS}/verify_location-model-expected.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["outcome", "n_outlets", "observed_share_within_500m", "expected_share_within_500m",
                "share_of_street_length_within_500m", "observed_over_expected"])
    w.writerows(exp_rows)
print(f"\n  wrote {DOCS}/verify_location-model.csv\n  wrote {DOCS}/verify_location-model-expected.csv")
