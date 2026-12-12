#!/usr/bin/env python3
"""
Walking network for Kota Semarang, shared by the network scripts.

Roads: data/semarang/osm_roads_semarang.json, toll roads removed, every other road
walkable in both directions. Segments longer than DENSIFY_M are split so that snapping a
point to the nearest node is never far from the nearest point on the road. Only the
largest connected component is used. Coordinates are the equirectangular metres of the
other Semarang scripts.

A distance from a point to a target is: point to its nearest road node (straight) +
shortest path along roads + road node to the target (straight).

analyze_grocery_access_network.py and analyze_vape_school_buffers.py were written before
this module and carry their own copy of the same construction.
"""
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

D = "data/semarang"
KX, KY = 111320 * 0.99255, 111320
DENSIFY_M = 40
TOLL = {"motorway", "motorway_link"}


def to_m(lon, lat):
    return np.column_stack([np.asarray(lon, float) * KX, np.asarray(lat, float) * KY])


class Network:
    def __init__(self, path=f"{D}/osm_roads_semarang.json"):
        with open(path) as f:
            roads = json.load(f)
        nid = {k: i for i, k in enumerate(roads["nodes"])}
        ll = np.array(list(roads["nodes"].values()))
        xy = [to_m(ll[:, 0], ll[:, 1])]
        n = len(ll)
        eu, ev, ew = [], [], []
        for w in roads["ways"]:
            if w["highway"] in TOLL:
                continue
            ii = np.array([nid[str(i)] for i in w["nodes"] if str(i) in nid])
            if len(ii) < 2:
                continue
            a, b = ii[:-1], ii[1:]
            A, B = xy[0][a], xy[0][b]
            L = np.hypot(*(B - A).T)
            short = L <= DENSIFY_M
            eu.append(a[short]); ev.append(b[short]); ew.append(L[short])
            for j in np.nonzero(~short)[0]:
                k = int(np.ceil(L[j] / DENSIFY_M))
                xy.append(A[j] + (B[j] - A[j]) * (np.arange(1, k) / k)[:, None])
                ids = np.concatenate([[a[j]], n + np.arange(k - 1), [b[j]]])
                n += k - 1
                eu.append(ids[:-1]); ev.append(ids[1:]); ew.append(np.full(k, L[j] / k))
        self.xy = np.vstack(xy)
        eu, ev, ew = map(np.concatenate, (eu, ev, ew))
        g = csr_matrix((ew, (eu, ev)), shape=(n, n))
        self.g = g.maximum(g.T)
        self.n = n
        comp = connected_components(self.g, directed=False)[1]
        self.on_main = np.nonzero(comp == np.bincount(comp).argmax())[0]
        self.tree = cKDTree(self.xy[self.on_main])
        self._ij = self.g.nonzero()

    def snap(self, points):
        """-> (straight distance to the nearest road node, node index)."""
        d, i = self.tree.query(points)
        return d, self.on_main[i]

    def nearest_target(self, points, targets):
        """Road distance from each point to its nearest target, and which target it is.

        One extra node per target, joined to the target's road node by its snap distance,
        makes the last leg part of the path, so "nearest" already accounts for it.
        """
        td, tn = self.snap(targets)
        m = len(targets)
        gi, gj = self._ij
        g2 = csr_matrix((np.concatenate([self.g.data, td + 1e-6]),
                         (np.concatenate([gi, self.n + np.arange(m)]),
                          np.concatenate([gj, tn]))), shape=(self.n + m, self.n + m))
        dist, _, src = dijkstra(g2, directed=True, indices=self.n + np.arange(m),
                                min_only=True, return_predecessors=True)
        pd_, pn = self.snap(points)
        which = src[pn] - self.n
        return pd_ + dist[pn], np.where(src[pn] < 0, -1, which)
