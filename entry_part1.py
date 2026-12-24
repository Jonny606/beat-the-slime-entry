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
