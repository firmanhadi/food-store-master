#!/usr/bin/env python3
"""
Draw a blind sample for checking the warung (toko kelontong) classification by hand.

Usage (from the repo root, after import_google_scrape.py):
    python3 scripts/semarang/make_warung_validation_sample.py

Two blocks, shuffled together so the person labelling cannot tell them apart:
  200  places the rules classified as toko_kelontong            -> precision
  100  places in the same Google categories (Grocery, General, Asian grocery, Convenience,
       Kiosk, Store, Supermarket) that the rules did NOT classify as any food outlet
                                                                -> what the rules miss
The sheet carries no class. The key, kept in a separate file, says which block each row
came from. Label each row in the `label` column:
    warung   a small neighbourhood shop selling daily groceries (sembako, snacks, drinks)
    other    anything else (eatery, non-food shop, wholesaler, minimarket, not a shop)
    unsure   cannot tell from the name and the map page
Then run with `score` to get precision and the miss rate:
    python3 scripts/semarang/make_warung_validation_sample.py score

Both files hold Google-derived names and links: keep them out of public repositories.

Input:   <scrape folder>/semarang_stores_google_combined.csv
Outputs: <scrape folder>/warung_validation_sheet.csv   to label
         <scrape folder>/warung_validation_key.csv     do not open while labelling
"""
import csv
import os
import random
import sys

FOLDER = "../semarang/data"
COMBINED = f"{FOLDER}/semarang_stores_google_combined.csv"
SHEET = f"{FOLDER}/warung_validation_sheet.csv"
KEY = f"{FOLDER}/warung_validation_key.csv"
SEED = 20261212
N_POS, N_NEG = 200, 100
SAME_CATS = {"Grocery store", "General store", "Asian grocery store", "Convenience store",
             "Kiosk", "Store", "Supermarket"}

if len(sys.argv) > 1 and sys.argv[1] == "score":
    with open(KEY, newline="") as f:
        key = {r["id"]: r["block"] for r in csv.DictReader(f)}
    with open(SHEET, newline="", encoding="utf-8") as f:
        lab = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}
    for block, what in [("classified", "precision"), ("not_classified", "miss rate")]:
        got = [lab[i] for i, b in key.items() if b == block and lab.get(i) in ("warung", "other")]
        unsure = sum(1 for i, b in key.items() if b == block and lab.get(i) == "unsure")
        blank = sum(1 for i, b in key.items() if b == block and not lab.get(i))
        if not got:
            print(f"  {block}: nothing labelled yet ({blank} blank)")
            continue
        share = sum(g == "warung" for g in got) / len(got)
        se = (share * (1 - share) / len(got)) ** 0.5
        print(f"  {block:15s} labelled {len(got)}, unsure {unsure}, blank {blank}: "
              f"warung {share * 100:.1f}% (+/- {1.96 * se * 100:.1f}) -> {what}")
    sys.exit()

if os.path.exists(SHEET):
    sys.exit(f"{SHEET} exists; delete it first if you really want a new sample "
             "(labels in it would be lost)")

with open(COMBINED, newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["kecamatan"] and r["closed"] == "0"]
pos = [r for r in rows if r["assigned_cat"] == "toko_kelontong"]
neg = [r for r in rows if not r["assigned_cat"] and r["google_category"] in SAME_CATS]
rnd = random.Random(SEED)
sample = [(r, "classified") for r in rnd.sample(pos, N_POS)] + \
         [(r, "not_classified") for r in rnd.sample(neg, N_NEG)]
rnd.shuffle(sample)

with open(SHEET, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "name", "google_category", "kecamatan", "address", "review_count",
                "google_maps_link", "label", "note"])
    for i, (r, _) in enumerate(sample, 1):
        w.writerow([i, r["name"], r["google_category"], r["kecamatan"], r["address"],
                    r["review_count"], r["google_maps_link"], "", ""])
with open(KEY, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "block", "place_id"])
    for i, (r, block) in enumerate(sample, 1):
        w.writerow([i, block, r["place_id"]])
print(f"  population: {len(pos):,} classified as warung, {len(neg):,} unclassified in the same "
      f"Google categories")
print(f"  wrote {SHEET} ({len(sample)} rows to label)\n  wrote {KEY}")
