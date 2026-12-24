"""Railway designer v2: greedy coverage, constraint repair, pruning, shortcut."""
import json, math, os, sys, time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

COVER = 0.80
DETOUR = 1.32
CUTOFF = 0.02
MAXEDGE = 12.0
CELLSEP = 1.0
MAXCELLS = 800
KNN = 8
REPAIR_MAX = 32.0
COV_R = 0.99


class Net:
    def __init__(self, pts, X):
        self.pts = pts
        self.X = X
        self.W = float(X[:, 2].sum())
        self.tree = cKDTree(X[:, :2])
        self.n = len(pts)
        self.elen = {}
        self.bags = {}
        self.sel = set()
        self.counts = np.zeros(len(X), int)
        self.covw = 0.0

    def seg_bag(self, a, b):
        pa, pb = self.pts[a], self.pts[b]
        w = pb - pa
        dlen = float(math.hypot(w[0], w[1]))
        if dlen < 1e-9:
            ids = self.tree.query_ball_point(pa, COV_R)
            ids = np.asarray(ids, int)
        else:
            mid = (pa + pb) * 0.5
            cand = self.tree.query_ball_point(mid, dlen * 0.5 + 1.05)
            if not cand:
                return np.empty(0, int)
            ids = np.asarray(cand, int)
            C = self.X[ids, :2]
            t = ((C - pa) @ w) / (w @ w)
            t = np.clip(t, 0.0, 1.0)
            proj = pa + t[:, None] * w
            d2 = np.sum((C - proj) ** 2, axis=1)
            ids = ids[d2 <= COV_R * COV_R]
        if len(ids):
            ids = ids[self.X[ids, 2].argsort(kind="stable")]
        return ids

    def add_cand(self, start, end):
        a, b = int(start), int(end)
        if a > b:
            a, b = b, a
        if a == b:
            return None
        if (a, b) in self.elen:
            return (a, b)
        e = (a, b)
        self.elen[e] = float(math.dist(self.pts[a], self.pts[b]))
        self.bags[e] = self.seg_bag(a, b)
        return e

    def add_sel(self, e):
        self.sel.add(e)
        for j in self.bags[e]:
            if self.counts[j] == 0:
                self.covw += self.X[j, 2]
            self.counts[j] += 1

    def remove_sel(self, e):
        self.sel.discard(e)
        for j in self.bags[e]:
            self.counts[j] -= 1
            if self.counts[j] == 0:
                self.covw -= self.X[j, 2]

    def dist_from_peaks(self, nP):
        if not self.sel:
            return None
        E = list(self.sel)
        u = np.array([e[0] for e in E], int)
        v = np.array([e[1] for e in E], int)
        w = np.array([self.elen[e] for e in E], float)
        A = csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(self.n, self.n))
        return dijkstra(A, directed=False, indices=np.arange(nP))


def analyze(N, nP, Dpp, invS, npairs):
    det = float(np.sum(Dpp * invS) / (2.0 * npairs))
    adj = [[] for _ in range(N.n)]
    used = set()
    for e in N.sel:
        a, b = e
        adj[a].append((b, e))
        adj[b].append((a, e))
        used.add(a); used.add(b)
    disc = [-1] * N.n
    low = [0] * N.n
    bridges = []
    timer = [0]
    sys.setrecursionlimit(10000)

    def dfs(u, pe):
        disc[u] = low[u] = timer[0]; timer[0] += 1
        for v, e in adj[u]:
            if e == pe:
                continue
            if disc[v] < 0:
                dfs(v, e)
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    bridges.append(e)
            else:
                if disc[v] < low[u]:
                    low[u] = disc[v]

    for u in used:
        if disc[u] < 0:
            dfs(u, None)
    par = list(range(N.n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    brset = set(bridges)
    for e in N.sel:
        if e not in brset:
            a, b = find(e[0]), find(e[1])
            if a != b:
                par[a] = b
    comp = {}
    for u in used:
        r = find(u)
        if r not in comp:
            comp[r] = len(comp)
    c_of = {u: comp[find(u)] for u in used}
    nc = len(comp)
    held = [0] * nc
    for i in range(nP):
        if i in used:
            held[c_of[i]] += 1
    total = sum(held)
    tadj = [[] for _ in range(nc)]
    for e in bridges:
        a, b = c_of[e[0]], c_of[e[1]]
        L = N.elen[e]
        tadj[a].append((b, L, e))
        tadj[b].append((a, L, e))
    costly_len = 0.0
    root = c_of.get(0, next(iter(c_of.values()), 0))
    seen = [False] * nc
    below = [0] * nc
    par_t = [None] * nc
    order = []
    stack = [root]
    seen[root] = True
    while stack:
        u = stack.pop()
        order.append(u)
        for v, L, e in tadj[u]:
            if not seen[v]:
                seen[v] = True
                par_t[v] = (u, L, e)
                stack.append(v)
    costly_flag = {}
    for u in reversed(order):
        below[u] += held[u]
        if par_t[u] is not None:
            p, L, e = par_t[u]
            below[p] += below[u]
            if 0 < below[u] < total:
                costly_len += L
                costly_flag[e] = L
    if nc:
        tu, tv, tw = [], [], []
        for e in bridges:
            a, b = c_of[e[0]], c_of[e[1]]
            tu.append(a); tv.append(b); tw.append(costly_flag.get(e, 0.0))
        T = csr_matrix((np.r_[tw, tw], (np.r_[tu, tv], np.r_[tv, tu])), shape=(nc, nc))
        Wt = dijkstra(T, directed=False, indices=np.arange(nc))
    else:
        Wt = np.zeros((1, 1))
    length = sum(N.elen[e] for e in N.sel)
    return det, costly_len, costly_len / max(1e-9, length), c_of, Wt, costly_len


def is_connected(N):
    if not N.sel:
        return False
    adj = {}
    for i in range(getattr(N, "nP", 0)):
        adj[i] = []
    for a, b in N.sel:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    start = 0 if 0 in adj else next(iter(adj))
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(adj)
