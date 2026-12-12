#!/usr/bin/env python3
"""
Map of the morphology types: one small map per type.

Usage (from the repo root, after build_morphology_h3.py):
    python3 scripts/semarang/make_morphology_map.py

Six types on one map would need six colours that can all touch each other, and no such set
stays distinguishable for colour-blind readers. So each type gets its own panel: its cells
in one blue, every other cell in light grey, kecamatan boundaries as hairlines. Open land
is the grey that is never highlighted.

Input:  docs/semarang/verify_morphology-h3r8.csv, verify_morphology-types.csv
        data/semarang/semarang_kecamatan.geojson
Output: docs/semarang/fig_morphology-h3r8.png
"""
import csv
import json

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from shapely.geometry import shape

DOCS = "docs/semarang"
BLUE, GREY, HAIR, INK, INK2 = "#257de0", "#e7e7e7", "#c2c2c2", "#191919", "#666666"

with open(f"{DOCS}/verify_morphology-h3r8.csv") as f:
    cells = list(csv.DictReader(f))
with open(f"{DOCS}/verify_morphology-types.csv") as f:
    types = [r for r in csv.DictReader(f) if r["type"] != "O"]
with open("data/semarang/semarang_kecamatan.geojson") as f:
    kec = [shape(ft["geometry"]) for ft in json.load(f)["features"]]

poly = {c["cell_id"]: [(lo, la) for la, lo in h3.cell_to_boundary(c["cell_id"])] for c in cells}
fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=150)
fig.patch.set_facecolor("white")
for ax, t in zip(axes.ravel(), types):
    on = [poly[c["cell_id"]] for c in cells if c["type"] == t["type"]]
    off = [poly[c["cell_id"]] for c in cells if c["type"] != t["type"]]
    ax.add_collection(PolyCollection(off, facecolors=GREY, edgecolors="white", linewidths=0.4))
    ax.add_collection(PolyCollection(on, facecolors=BLUE, edgecolors="white", linewidths=0.4))
    for g in kec:
        for part in getattr(g, "geoms", [g]):
            x, y = part.exterior.xy
            ax.plot(x, y, color=HAIR, linewidth=0.5)
    ax.set_title(f"{t['type']}  {t['type_name']}", loc="left", fontsize=12, color=INK,
                 fontweight="bold", pad=20)
    ax.text(0, 1.012, f"{float(t['share_residents']) * 100:.0f}% of residents, "
                      f"{float(t['share_area']) * 100:.0f}% of area, "
                      f"{float(t['pop_km2']):,.0f} people per km²",
            transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.set_aspect(1 / 0.99255)
    ax.autoscale()
    ax.axis("off")
fig.suptitle("Kota Semarang by urban form: six types of lived-in area on the H3 grid",
             x=0.012, ha="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.012, 0.012, "Each panel highlights one type; grey cells are the other types and open "
         "land. Lines are kecamatan boundaries. Cells are H3 resolution 8 (about 0.74 km²).",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(f"{DOCS}/fig_morphology-h3r8.png", facecolor="white")
print(f"  wrote {DOCS}/fig_morphology-h3r8.png")
