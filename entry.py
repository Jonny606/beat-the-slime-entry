"""Railway designer.

Coverage corridors from crowded cells, then repair (cut off, detour), then
prune.  python entry.py city.json network.json
"""
import json
import math
import os
import sys
import time

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

COVER = float(os.environ.get("COVER", "0.80"))
MAXEDGE = float(os.environ.get("MAXEDGE", "14.0"))
CELLSEP = float(os.environ.get("CELLSEP", "2.0"))
MAXCELLS = int(os.environ.get("MAXCELLS", "300"))
KNN = int(os.environ.get("KNN", "10"))
TPL = float(os.environ.get("TPL", "0.78"))
TDET = float(os.environ.get("TDET", "1.34"))
TCUT = float(os.environ.get("TCUT", "0.012"))
BUDGET = float(os.environ.get("BUDGET", "420"))


def graph_of(pts, links):
    G = nx.Graph()
    G.add_nodes_from(range(len(pts)))
    for a, b in links:
        G.add_edge(a, b, km=float(math.dist(pts[a], pts[b])))
    return G


def detailed(pts, G, X, P):
    """length, people_near, mean_detour, cut_off_share, stranded bridges."""
    comp = nx.node_connected_component(G, 0)
    H = G.subgraph(comp)
    if any(int(i) not in comp for i in range(len(P))):
        return 1e9, 0.0, 99.0, 1.0, [], {}
    length = sum(d["km"] for _, _, d in H.edges(data=True)) or 1e-9
    S = []
    for a, b, d in H.edges(data=True):
        m = max(2, int(d["km"] / 0.25) + 1)
        S.append(np.asarray(pts[a]) + (np.asarray(pts[b]) - np.asarray(pts[a])) * np.linspace(0, 1, m)[:, None])
    S = np.vstack(S) if S else np.zeros((1, 2))
    near = cKDTree(S).query(X[:, :2])[0] <= 1.0
    ppl = float(X[near, 2].sum() / X[:, 2].sum())
    det, paths = [], {}
    for i in range(len(P)):
        if i not in H:
            return length, 0.0, 99.0, 1.0, [], {}
        dist, path = nx.single_source_dijkstra(H, i, weight="km")
        paths[i] = (dist, path)
        for j in range(i + 1, len(P)):
            s = math.dist(P[i], P[j])
            if s > 0:
                det.append(dist[j] / s)
    mean_det = float(np.mean(det)) if det else 99.0
    # cut off
    br = list(nx.bridges(H))
    low, costly = 0.0, []
    if br:
        H2 = H.copy()
        H2.remove_edges_from(br)
        part = {}
        for i, c in enumerate(nx.connected_components(H2)):
            for u in c:
                part[u] = i
        T = nx.Graph()
        T.add_nodes_from(set(part.values()))
        held = {}
        for a in range(len(P)):
            if a in part:
                held[part[a]] = held.get(part[a], 0) + 1
        for u, v in br:
            T.add_edge(part[u], part[v], km=H[u][v]["km"], uv=(u, v))
        for c in nx.connected_components(T):
            root = next(iter(c))
            total = sum(held.get(i, 0) for i in c)
            below = {}
            par = {}
            for pa, ch in nx.dfs_edges(T, root):
                par[ch] = pa
            for u in nx.dfs_postorder_nodes(T, root):
                below[u] = below.get(u, 0) + held.get(u, 0)
                if u in par:
                    below[par[u]] = below.get(par[u], 0) + below[u]
                    if 0 < below[u] < total:
                        e = T[u][par[u]]
                        low += e["km"]
                        costly.append((e["km"], e["uv"]))
    costly.sort(reverse=True)
    return length, ppl, mean_det, low / length, costly, paths


def build(people, peaks, deadline):
    X = np.asarray(people, float)
    P = np.asarray(peaks, float)
    W = X[:, 2].sum()
    nP = len(P)
    cells = []
    if MAXCELLS:
        order = np.argsort(-X[:, 2], kind="stable")
        for i in order[:6000]:
            if len(cells) >= MAXCELLS:
                break
            p = X[i, :2]
            if cells and cKDTree(np.asarray(cells)).query(p)[0] < CELLSEP:
                continue
            cells.append(tuple(p))
    node = [tuple(p) for p in np.round(P, 3)] + [tuple(np.round(c, 3)) for c in cells]
    node = list(dict.fromkeys(node))
    pts = np.asarray(node, float)

    edges = set()
    tri = Delaunay(pts)
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            a, b = int(min(a, b)), int(max(a, b))
            if math.dist(pts[a], pts[b]) <= MAXEDGE:
                edges.add((a, b))
    # a few long corridors through crowded cells
    t2 = cKDTree(pts[nP:]) if len(pts) > nP else None
    if t2 is not None and KNN:
        for i in range(nP, len(pts)):
            d, j = t2.query(pts[i], KNN + 1)
            for jj in j[1:]:
                a, b = int(min(i, nP + jj)), int(max(i, nP + jj))
                if a != b and math.dist(pts[a], pts[b]) <= 20.0:
                    edges.add((a, b))
    M = minimum_spanning_tree(cdist(P, P) + np.eye(nP) * 1e9).tocoo()
    for a, b in zip(M.row, M.col):
        a, b = int(min(a, b)), int(max(a, b))
        if a != b:
            edges.add((a, b))
    elen = {e: float(math.dist(pts[e[0]], pts[e[1]])) for e in edges}

    tree = cKDTree(X[:, :2])
    covered = np.zeros(len(X), bool)
    bag = {}
    for e in edges:
        a, b = pts[e[0]], pts[e[1]]
        m = max(2, int(elen[e] / 0.2) + 1)
        ids = set()
        for p in (a + (b - a) * np.linspace(0, 1, m)[:, None]):
            ids.update(tree.query_ball_point(p, 1.0))
        bag[e] = ids

    def benefit(e):
        return sum(X[j, 2] for j in bag[e] if not covered[j])

    def mark(e):
        for j in bag[e]:
            covered[j] = True

    par = list(range(nP))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    keep = set()
    for e in sorted(edges, key=lambda q: elen[q]):
        if e[0] >= nP or e[1] >= nP:
            continue
        ra, rb = find(e[0]), find(e[1])
        if ra != rb:
            par[ra] = rb
            keep.add(e)
            mark(e)
    cov = float(X[covered, 2].sum()) / W

    cand = [e for e in edges if e not in keep]
    while cov < COVER and cand and time.time() < deadline:
        best, bestr = None, 0.0
        for e in cand:
            b = benefit(e)
            if b > 0:
                r = b / elen[e]
                if r > bestr:
                    best, bestr = e, r
        if best is None:
            break
        keep.add(best)
        cand.remove(best)
        mark(best)
        cov = float(X[covered, 2].sum()) / W

    # repair: cut off, then detour
    G = graph_of(pts, keep)
    spare = [e for e in edges if e not in keep]
    while time.time() < deadline:
        L, ppl, det, cut, costly, paths = detailed(pts, G, X, P)
        if cut > TCUT and costly:
            Lb, (u, v) = costly[0]
            Hs = G.subgraph(nx.node_connected_component(G, 0)).copy()
            Hs.remove_edge(u, v)
            side = nx.node_connected_component(Hs, u)
            opts = [e for e in spare if (e[0] in side) != (e[1] in side)]
            if opts:
                e = min(opts, key=lambda q: elen[q])
                keep.add(e)
                spare.remove(e)
                G.add_edge(e[0], e[1], km=elen[e])
                continue
        if det > TDET:
            # add the chord that most reduces mean detour per km
            best, bestv = None, 0.0
            comp = nx.node_connected_component(G, 0)
            cands = [e for e in spare if e[0] in comp and e[1] in comp]
            cands.sort(key=lambda q: elen[q])
            for e in cands[:250]:
                u, v = e
                d = elen[e]
                gain = 0.0
                for i in range(len(P)):
                    dist, _ = paths[i]
                    base_i = dist[u]
                    base_j = dist[v]
                    for j in range(i + 1, len(P)):
                        s = math.dist(P[i], P[j])
                        if s <= 0:
                            continue
                        cur = max(dist[j], 1e-9)
                        alt = min(base_i + d + paths[j][0][v], base_j + d + paths[j][0][u])
                        if alt < cur:
                            gain += (cur - alt) / s
                val = gain / d
                if val > bestv:
                    best, bestv = e, val
            if best is None or bestv <= 0:
                break
            keep.add(best)
            spare.remove(best)
            G.add_edge(best[0], best[1], km=elen[best])
            continue
        break

    # prune longest edges first while margins hold
    links = sorted(keep, key=lambda e: -elen[e])
    for e in links:
        if time.time() > deadline:
            break
        G.remove_edge(*e)
        L, ppl, det, cut, _, _ = detailed(pts, G, X, P)
        if ppl >= TPL and det <= TDET and cut <= TCUT:
            continue
        G.add_edge(*e, km=elen[e])
    return pts, list(G.edges())


def fallback(city):
    P = np.asarray(city["peaks"], float)
    M = minimum_spanning_tree(cdist(P, P) + np.eye(len(P)) * 1e9).tocoo()
    links = [(int(a), int(b)) for a, b in zip(M.row, M.col) if int(a) != int(b)]
    return P, links


def main():
    t0 = time.time()
    city = json.load(open(sys.argv[1]))
    P = np.asarray(city["peaks"], float)
    try:
        pts, links = build(city["people"], city["peaks"], t0 + BUDGET)
        net = {"nodes": pts.tolist(), "links": [[int(a), int(b)] for a, b in links],
               "peaks": [int(i) for i in cKDTree(pts).query(P)[1]]}
        json.dump(net, open(sys.argv[2], "w"))
        return
    except Exception:
        pass
    pts, links = fallback(city)
    json.dump({"nodes": pts.tolist(), "links": [[int(a), int(b)] for a, b in links],
               "peaks": list(range(len(P)))}, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
