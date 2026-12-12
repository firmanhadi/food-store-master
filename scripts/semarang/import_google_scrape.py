#!/usr/bin/env python3
"""
Import a Google Maps scrape of Kota Semarang ("stores" keyword scan) and merge it into
the outlet layer.

Usage (from the repo root):
    python3 scripts/semarang/import_google_scrape.py [results.csv ...]
With no argument it reads every ../semarang/data/results-*.csv. Several scans (for
example a second one covering Mijen) are combined; a place found twice is kept once.

What it does
------------
1. Reads the raw export and keeps only the columns the analyses need. Phone numbers,
   emails, websites, social links, owner/people fields, images and review links are
   never read into the output. The raw file stays where it is and must not be committed.
2. Keeps places inside Kota Semarang (kecamatan polygons); the scan spills into Demak.
3. Classifies each place into the master's categories. Google's category is self-declared
   and noisy here ("Supermarket" holds "Toko Rohim", "Produce market" holds a pet shop),
   so, as in semarang_food_rules.py, the NAME decides and the category only gates:
     minimarket      chain name (Alfamart, Indomaret, ...) or the word "mart"/"minimarket",
                     and a food-retail Google category
     supermarket     chain name or "swalayan"/"supermarket"/..., same gate
     pasar           a market category with "pasar"/"market" in the name, or a name that
                     starts with "Pasar" in a market category
     toko_kelontong  Grocery / General / Asian grocery / Convenience (non-chain) / Kiosk,
                     or "Store" with a food word in the name; minus non-food, eatery and
                     company names. `name_signal` marks the ones whose name also says
                     toko / warung / sembako / ... (the stricter subset).
     (null)          everything else; kept in the slim file with its Google category.
4. Merges into data/semarang/semarang_outlets_best.parquet:
     chain minimarket   added unless the same chain is within MATCH_M (100 m)
     other minimarket   added unless any minimarket is within MATCH_M
     supermarket        added unless a supermarket is within MATCH_M
     toko_kelontong     added unless a toko_kelontong is within DEDUP_M (50 m)
     pasar              added as src='gscrape'; the analysis script dedupes markets itself
   A master-only chain point that the scrape re-finds gets src=best:master+gscrape; the
   ones left as best:master are confirmed by no Google source and are doubtful.
   Places flagged CLOSED are not added. The meaning of that flag (permanent or temporary)
   is not verified.
5. Reports how much of the existing chain layer the scrape re-finds, by kecamatan. A low
   share means the scan did not cover that district, so its warung count is a floor too.

Licence: Google-derived points cannot be republished as points. Use them for statistics
only; published maps stay on OSM/Overture points (same rule as the tobacco study).

Outputs: <scrape folder>/semarang_stores_google_combined.csv  every unique place from
                                                             all scans, in or out of the
                                                             city, without contact fields
         data/semarang/google_scrape_stores.parquet          slim, all in-city places
         data/semarang/semarang_outlets_best_scrape.parquet  merged outlet layer
         docs/semarang/verify_google-scrape-coverage.csv     by kecamatan
         docs/semarang/verify_google-scrape-categories.csv   Google category x assigned cat
"""
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

import duckdb
import numpy as np
from shapely.geometry import Point, shape
from shapely.prepared import prep

from semarang_food_rules import (B2B_ENTITY, CHAINS, EATERY, FOOD_SIGNAL,
                                 FORMAT_MINIMARKET, FORMAT_SUPERMARKET, NON_FOOD)

RAW = sys.argv[1:] or sorted(glob.glob("../semarang/data/results-*.csv")
                      + glob.glob("../semarang/data/Kota-Semarang*.csv"))
if not RAW:
    sys.exit("no scrape file given and none found in ../semarang/data/")
D = "data/semarang"
DOCS = "docs/semarang"
KEC = f"{D}/semarang_kecamatan.geojson"
BASE = f"{D}/semarang_outlets_best.parquet"
OUT_SLIM = f"{D}/google_scrape_stores.parquet"
OUT_MERGED = f"{D}/semarang_outlets_best_scrape.parquet"

DEDUP_M = 50     # same convention as estimate_chain_truth.py
MATCH_M = 100

FOOD_RETAIL = {"Convenience store", "Grocery store", "Supermarket", "Store",
               "Department store", "General store", "Asian grocery store",
               "Discount supermarket", "Hypermarket", "Kiosk", "Warehouse store"}
MARKET_CATS = {"Market", "Traditional market", "Produce market"}
WARUNG_CATS = {"Grocery store", "General store", "Asian grocery store",
               "Convenience store", "Kiosk"}


def words(ws):
    return re.compile(r"\b(" + "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in ws)
                      + r")\b", re.I)


def anyof(ws):
    return re.compile("|".join(re.escape(w) for w in ws), re.I)


RE_NONFOOD, RE_EATERY, RE_B2B = anyof(NON_FOOD), anyof(EATERY), words(B2B_ENTITY)
RE_FOOD = anyof(FOOD_SIGNAL)
RE_SHOP = words(["toko", "warung", "waroeng", "agen", "kios", "depo", "src", "blanjan"])
RE_SUP_CHAIN = anyof(CHAINS["supermarket"])
RE_SUP_FMT, RE_MINI_FMT = words(FORMAT_SUPERMARKET), words(FORMAT_MINIMARKET)
RE_PASAR_START = re.compile(r"^\s*pasar\b", re.I)
RE_PASAR_WORD = re.compile(r"\b(pasar|market)\b", re.I)
# Markets that are not permanent grocery markets, or are a stall inside one.
RE_PASAR_BAD = re.compile(r"pasar mini|tiban|senggol|minggu|senin|selasa|rabu|kamis|jumat|sabtu|semarangan|pedagang|antik"
                          r"|onderdil|\bud\b|\bcv\b", re.I)
CHAIN_NAMES = [("Alfamart", r"alfa\s?mart"), ("Indomaret", r"indomaret|indomart"),
               ("Alfamidi", r"alfamidi"), ("Circle K", r"circle k"), ("Lawson", r"lawson"),
               ("FamilyMart", r"family\s?mart"), ("Basmalah", r"basmalah")]
CHAIN_NAMES = [(c, re.compile(p, re.I)) for c, p in CHAIN_NAMES]


def chain_of(name):
    for c, rx in CHAIN_NAMES:
        if rx.search(name):
            return c
    return None


def classify(name, gcat):
    """-> (cat or None, chain or None, name_signal)."""
    food_cat = gcat in FOOD_RETAIL
    ch = chain_of(name)
    if ch:
        return ("minimarket", ch, True) if food_cat else (None, None, False)
    if RE_SUP_CHAIN.search(name) and food_cat:
        return "supermarket", None, True
    if gcat in MARKET_CATS and RE_PASAR_WORD.search(name) and not RE_PASAR_BAD.search(name):
        return "pasar", None, True
    if RE_NONFOOD.search(name) or RE_EATERY.search(name) or RE_B2B.search(name):
        return None, None, False
    if RE_SUP_FMT.search(name) and food_cat:
        return "supermarket", None, True
    if RE_MINI_FMT.search(name) and food_cat:
        return "minimarket", "other", True
    signal = bool(RE_SHOP.search(name) or RE_FOOD.search(name))
    if gcat in WARUNG_CATS:
        return "toko_kelontong", None, signal
    if gcat in {"Store", "Supermarket", "Discount supermarket"} and RE_FOOD.search(name):
        return "toko_kelontong", None, True
    return None, None, False


def h(t):
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def xy(lat, lon):
    return np.asarray(lon, float) * 111320 * 0.99255, np.asarray(lat, float) * 111320


def norm(name):
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


# ---- read ----------------------------------------------------------------------------
with open(KEC) as f:
    kec = [(ft["properties"]["name"], prep(shape(ft["geometry"])))
           for ft in json.load(f)["features"]]
kec_names = sorted(n for n, _ in kec)


def kecamatan_of(lat, lon):
    p = Point(lon, lat)
    for name, g in kec:
        if g.contains(p):
            return name
    return None


csv.field_size_limit(10 ** 9)
recs, seen, n_raw, n_dup, n_out = [], set(), 0, 0, 0
combined = []
OUT_COMBINED = os.path.join(os.path.dirname(RAW[0]), "semarang_stores_google_combined.csv")
COMBINED_COLS = ["place_id", "name", "google_category", "assigned_cat", "chain", "latitude",
                 "longitude", "kecamatan", "address", "review_count", "review_rating",
                 "open_hours", "closed", "google_maps_link"]
def raw_rows():
    for path in RAW:
        with open(path, newline="", encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)


if True:
    for r in raw_rows():
        n_raw += 1
        pid = r["place_id"] or r["cid"]
        if pid in seen:
            n_dup += 1
            continue
        seen.add(pid)
        try:
            lat, lon = float(r["latitude"]), float(r["longitude"])
        except ValueError:
            continue
        k = kecamatan_of(lat, lon)
        name = (r["title"] or "").strip()
        cat, chain, signal = classify(name, r["category"])
        combined.append([pid, name, r["category"], cat or "", chain or "", lat, lon, k or "",
                         r["address"], int(float(r["review_count"] or 0)),
                         float(r["review_rating"] or 0),
                         "" if r["open_hours"] in ("", "{}") else r["open_hours"],
                         int(r["status"].strip().upper() == "CLOSED"), r["link"]])
        if k is None:
            n_out += 1
            continue
        recs.append({
            "place_id": pid, "name": name, "g_category": r["category"], "cat": cat,
            "chain": chain, "name_signal": signal, "lat": lat, "lon": lon, "kec": k,
            "review_count": int(float(r["review_count"] or 0)),
            "review_rating": float(r["review_rating"] or 0),
            "has_hours": r["open_hours"] not in ("", "{}"),
            "closed": r["status"].strip().upper() == "CLOSED",
        })

with open(OUT_COMBINED, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(COMBINED_COLS)
    w.writerows(combined)

h("Scrape")
print(f"  combined CSV: {OUT_COMBINED} ({len(combined):,} unique places)")
print("  files: " + ", ".join(os.path.basename(p) for p in RAW))
print(f"  rows {n_raw:,}; duplicate place ids {n_dup:,}; outside Kota Semarang {n_out:,}; "
      f"kept {len(recs):,}")
print(f"  flagged CLOSED: {sum(r['closed'] for r in recs):,}")
cc = Counter(r["cat"] or "(none)" for r in recs)
for c in ["minimarket", "supermarket", "pasar", "toko_kelontong", "(none)"]:
    print(f"    {c:16s} {cc[c]:>7,}")
tk = [r for r in recs if r["cat"] == "toko_kelontong"]
print(f"  toko_kelontong with a shop/food word in the name: "
      f"{sum(r['name_signal'] for r in tk):,} of {len(tk):,}")
print("  minimarket by chain: " + ", ".join(
    f"{k} {v:,}" for k, v in Counter(r["chain"] for r in recs
                                     if r["cat"] == "minimarket").most_common()))
print("  pasar candidates:")
for r in recs:
    if r["cat"] == "pasar":
        print(f"    {r['name'][:48]:48s} {r['kec']:18s} [{r['g_category']}] "
              f"rev {r['review_count']}")

con = duckdb.connect()
con.execute("""create table s (place_id varchar, name varchar, g_category varchar,
  cat varchar, chain varchar, name_signal boolean, lat double, lon double, kec varchar,
  review_count integer, review_rating double, has_hours boolean, closed boolean)""")
con.executemany("insert into s values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [tuple(r.values()) for r in recs])
con.execute(f"copy s to '{OUT_SLIM}' (FORMAT parquet)")

# ---- merge into the outlet layer -----------------------------------------------------
base = con.execute(f"select cat, name, src, lat, lon from read_parquet('{BASE}')").fetchall()
base = [{"cat": c, "name": n or "", "src": s, "lat": la, "lon": lo}
        for c, n, s, la, lo in base]
for b in base:
    b["chain"] = (chain_of(b["name"]) or "other") if b["cat"] == "minimarket" else None


def nearest(cands, pool):
    """Distance from each candidate to the nearest point in pool (inf if pool is empty)."""
    if not cands or not pool:
        return np.full(len(cands), np.inf)
    cx, cy = xy([c["lat"] for c in cands], [c["lon"] for c in cands])
    px, py = xy([p["lat"] for p in pool], [p["lon"] for p in pool])
    return np.hypot(cx[:, None] - px[None, :], cy[:, None] - py[None, :]).min(axis=1)


def self_dedupe(cands, key):
    """Drop a candidate when an earlier one with the same key is within DEDUP_M."""
    kept = []
    for c in sorted(cands, key=lambda r: -r["review_count"]):
        same = [k for k in kept if key(k) == key(c)]
        if nearest([c], same)[0] > DEDUP_M:
            kept.append(c)
    return kept


live = [r for r in recs if not r["closed"]]
added, merge_log = [], []

s_mini = [r for r in live if r["cat"] == "minimarket"]
b_mini = [b for b in base if b["cat"] == "minimarket"]
for ch in sorted({r["chain"] for r in s_mini}):
    cand = self_dedupe([r for r in s_mini if r["chain"] == ch],
                       (lambda r: 0) if ch != "other" else (lambda r: norm(r["name"])))
    pool = b_mini if ch == "other" else [b for b in b_mini if b["chain"] == ch]
    new = [c for c, d in zip(cand, nearest(cand, pool)) if d > MATCH_M]
    merge_log.append((f"minimarket/{ch}", len(pool) if ch != "other" else
                      sum(b["chain"] == "other" for b in b_mini), len(cand), len(new)))
    added += new

for cat, radius in [("supermarket", MATCH_M), ("toko_kelontong", DEDUP_M)]:
    cand = self_dedupe([r for r in live if r["cat"] == cat], lambda r: norm(r["name"]))
    pool = [b for b in base if b["cat"] == cat]
    new = [c for c, d in zip(cand, nearest(cand, pool)) if d > radius]
    merge_log.append((cat, len(pool), len(cand), len(new)))
    added += new

s_pasar = [r for r in live if r["cat"] == "pasar"]
merge_log.append(("pasar", sum(b["cat"] == "pasar" for b in base), len(s_pasar),
                  len(s_pasar)))
added += s_pasar

h("Merge into the outlet layer")
print(f"  {'category':22s} {'existing':>9s} {'in scrape':>10s} {'added':>7s}")
for label, n_base, n_cand, n_new in merge_log:
    print(f"  {label:22s} {n_base:>9,} {n_cand:>10,} {n_new:>7,}")

# A master-only chain point (src best:master: no Google Places point within MATCH_M when
# the chain layer was built) that the scrape now re-finds is marked as confirmed. The rest
# stay best:master; two Google sources miss them, so the analysis can drop them.
m_only = [b for b in base if b["src"] == "best:master" and b["chain"] not in (None, "other")]
n_conf = 0
for ch in {b["chain"] for b in m_only}:
    grp = [b for b in m_only if b["chain"] == ch]
    for b, d in zip(grp, nearest(grp, [r for r in recs if r["chain"] == ch])):
        if d <= MATCH_M:
            b["src"] = "best:master+gscrape"
            n_conf += 1
print(f"\n  master-only chain points: {len(m_only):,}, of which the scrape confirms {n_conf:,}")

merged = [(b["cat"], b["name"], b["src"], b["lat"], b["lon"]) for b in base] + \
         [(r["cat"], r["name"], "gscrape", r["lat"], r["lon"]) for r in added]
con.execute("create table m (cat varchar, name varchar, src varchar, lat double, lon double)")
con.executemany("insert into m values (?,?,?,?,?)", merged)
con.execute(f"copy m to '{OUT_MERGED}' (FORMAT parquet)")
print(f"\n  {len(base):,} existing + {len(added):,} added = {len(merged):,} outlets")

# ---- coverage check: how much of the existing chain layer does the scrape re-find? ---
h(f"Coverage check — existing chain minimarkets re-found by the scrape (<= {MATCH_M} m)")
chains = [b for b in b_mini if b["chain"] != "other"]
for b in chains:
    b["kec"] = kecamatan_of(b["lat"], b["lon"])
chains = [b for b in chains if b["kec"]]
found = np.zeros(len(chains), bool)
for ch in {b["chain"] for b in chains}:
    idx = [i for i, b in enumerate(chains) if b["chain"] == ch]
    pool = [r for r in recs if r["chain"] == ch]
    found[idx] = nearest([chains[i] for i in idx], pool) <= MATCH_M
cov_rows = []
print(f"  {'kecamatan':20s} {'places':>7s} {'existing chain':>15s} {'re-found':>9s} "
      f"{'share':>7s} {'warung':>7s} {'of which named':>15s}")
for k in kec_names:
    sel = np.array([b["kec"] == k for b in chains])
    n_e, n_f = int(sel.sum()), int((found & sel).sum())
    n_pl = sum(r["kec"] == k for r in recs)
    n_w = sum(r["kec"] == k for r in tk)
    n_ws = sum(r["kec"] == k and r["name_signal"] for r in tk)
    share = n_f / n_e if n_e else float("nan")
    print(f"  {k:20s} {n_pl:>7,} {n_e:>15,} {n_f:>9,} {share * 100:>6.1f}% {n_w:>7,} "
          f"{n_ws:>15,}")
    cov_rows.append((k, n_pl, n_e, n_f, "" if not n_e else round(share, 4), n_w, n_ws))
print(f"  {'Kota Semarang':20s} {len(recs):>7,} {len(chains):>15,} {int(found.sum()):>9,} "
      f"{found.mean() * 100:>6.1f}% {len(tk):>7,} {sum(r['name_signal'] for r in tk):>15,}")

os.makedirs(DOCS, exist_ok=True)
with open(f"{DOCS}/verify_google-scrape-coverage.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kecamatan", "n_places_scraped", "n_existing_chain_minimarket",
                "n_refound_by_scrape", "share_refound", "n_toko_kelontong_scraped",
                "n_toko_kelontong_named"])
    w.writerows(cov_rows)
with open(f"{DOCS}/verify_google-scrape-categories.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["g_category", "assigned_cat", "n"])
    for (g, c), n in sorted(Counter((r["g_category"], r["cat"] or "") for r in recs).items(),
                            key=lambda t: -t[1]):
        w.writerow([g, c, n])
print(f"\n  wrote {OUT_SLIM}\n  wrote {OUT_MERGED}\n  wrote {DOCS}/verify_google-scrape-*.csv")
