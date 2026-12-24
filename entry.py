"""Railway designer v3: dense covering, detour/cutoff-aware repair, vertex deletion,
edge swaps, multi-order pruning, continuous Steiner & leaf optimization."""
import heapq
import json
import math
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

# Strict contest-safe thresholds (adjust only if your scorer allows looser margins)
COVER = 0.8001
DETOUR = 1.319
CUTOFF = 0.0199
COV_R = 0.995

# Graph / candidate generation
CELLSEP = 0.85
MAXCELLS = 1100
MAXEDGE = 13.0
KNN = 10
REPAIR_MAX = 36.0
REPAIR_DET = 14.0
TIME_BUDGET = 120.0  # seconds soft budget for iterative polishing


class Net:
    def __init__(self, pts, X, nP):
        self.pts = pts.astype(float, copy=True)
        self.X = X
        self.W = float(X[:, 2].sum())
        self.tree = cKDTree(X[:, :2])
        self.n = len(pts)
        self.nP = nP
        self.elen = {}
        self.bags = {}
        self.sel = set()
        self.counts = np.zeros(len(X), dtype=np.int32)
        self.covw = 0.0

    def seg_bag(self, a, b):
        pa, pb = self.pts[a], self.pts[b]
        w = pb - pa
        d2_seg = float(w[0] * w[0] + w[1] * w[1])
        if d2_seg < 1e-18:
            ids = self.tree.query_ball_point(pa, COV_R)
            return np.asarray(ids, dtype=np.int32) if ids else np.empty(0, dtype=np.int32)
        dlen = math.sqrt(d2_seg)
        mid = (pa + pb) * 0.5
        cand = self.tree.query_ball_point(mid, dlen * 0.5 + COV_R + 0.05)
        if not cand:
            return np.empty(0, dtype=np.int32)
        ids = np.asarray(cand, dtype=np.int32)
        C = self.X[ids, :2]
        t = ((C - pa) @ w) / d2_seg
        np.clip(t, 0.0, 1.0, out=t)
        proj = pa + t[:, None] * w
        d2 = np.sum((C - proj) ** 2, axis=1)
        return ids[d2 <= COV_R * COV_R]

    def ensure_edge(self, a, b):
        a, b = int(a), int(b)
        if a > b:
            a, b = b, a
        if a == b:
            return None
        e = (a, b)
        if e not in self.elen:
            self.elen[e] = float(math.dist(self.pts[a], self.pts[b]))
            self.bags[e] = self.seg_bag(a, b)
        return e

    def add_cand(self, a, b):
        a, b = int(a), int(b)
        if a > b:
            a, b = b, a
        if a == b:
            return None
        e = (a, b)
        self.elen[e] = float(math.dist(self.pts[a], self.pts[b]))
        self.bags[e] = self.seg_bag(a, b)
        return e

    def add_sel(self, e):
        if e in self.sel:
            return
        self.sel.add(e)
        bag = self.bags[e]
        if len(bag):
            c = self.counts
            w = self.X[:, 2]
            newly = c[bag] == 0
            if np.any(newly):
                self.covw += float(w[bag[newly]].sum())
            c[bag] += 1

    def remove_sel(self, e):
        if e not in self.sel:
            return
        self.sel.discard(e)
        bag = self.bags[e]
        if len(bag):
            c = self.counts
            w = self.X[:, 2]
            c[bag] -= 1
            dropped = c[bag] == 0
            if np.any(dropped):
                self.covw -= float(w[bag[dropped]].sum())

    def total_len(self):
        return sum(self.elen[e] for e in self.sel)

    def exclusive_loss(self, e):
        bag = self.bags[e]
        if not len(bag):
            return 0.0
        ex = bag[self.counts[bag] == 1]
        return float(self.X[ex, 2].sum()) if len(ex) else 0.0

    def adj(self):
        a = {}
        for i in range(self.nP):
            a[i] = set()
        for u, v in self.sel:
            a.setdefault(u, set()).add(v)
            a.setdefault(v, set()).add(u)
        return a

    def dist_from_peaks(self):
        if not self.sel:
            return None
        E = list(self.sel)
        u = np.fromiter((e[0] for e in E), dtype=np.int32, count=len(E))
        v = np.fromiter((e[1] for e in E), dtype=np.int32, count=len(E))
        w = np.fromiter((self.elen[e] for e in E), dtype=np.float64, count=len(E))
        A = csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(self.n, self.n))
        return dijkstra(A, directed=False, indices=np.arange(self.nP))

    def snapshot(self):
        return (set(self.sel), self.counts.copy(), float(self.covw))

    def restore(self, snap):
        self.sel, self.counts, self.covw = set(snap[0]), snap[1].copy(), float(snap[2])


def is_connected(N):
    if not N.sel:
        return False
    adj = {}
    for i in range(N.nP):
        adj[i] = []
    for a, b in N.sel:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(adj)


def analyze(N, Dpp, invS, npairs, need_matrix=True):
    det = float(np.sum(Dpp * invS) / (2.0 * npairs))
    adj = {}
    used = set()
    for e in N.sel:
        a, b = e
        adj.setdefault(a, []).append((b, e))
        adj.setdefault(b, []).append((a, e))
        used.add(a)
        used.add(b)
    if not used:
        return det, 0.0, 0.0, {}, np.zeros((1, 1))

    # Iterative Tarjan bridge finder (no recursion limit issues)
    disc = {}
    low = {}
    bridges = []
    timer = 0
    for start in used:
        if start in disc:
            continue
        disc[start] = low[start] = timer
        timer += 1
        stack = [(start, None, 0)]
        while stack:
            u, pe, idx = stack[-1]
            nbrs = adj[u]
            if idx < len(nbrs):
                stack[-1] = (u, pe, idx + 1)
                v, e = nbrs[idx]
                if e == pe:
                    continue
                if v not in disc:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, e, 0))
                elif disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                if pe is not None:
                    p = stack[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.append(pe)

    par = {u: u for u in used}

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
    for i in range(N.nP):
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
    costly_flag = {}
    seen = [False] * nc
    below = [0] * nc
    par_t = [None] * nc
    for root in range(nc):
        if seen[root]:
            continue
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
        for u in reversed(order):
            below[u] += held[u]
            if par_t[u] is not None:
                p, L, e = par_t[u]
                below[p] += below[u]
                if 0 < below[u] < total:
                    costly_len += L
                    costly_flag[e] = L

    if need_matrix and nc > 0:
        tu, tv, tw = [], [], []
        for e in bridges:
            tu.append(c_of[e[0]])
            tv.append(c_of[e[1]])
            tw.append(costly_flag.get(e, 0.0))
        T = csr_matrix((np.r_[tw, tw], (np.r_[tu, tv], np.r_[tv, tu])), shape=(nc, nc))
        Wt = dijkstra(T, directed=False, indices=np.arange(nc))
    else:
        Wt = np.zeros((1, 1))

    length = N.total_len()
    return det, costly_len, costly_len / max(1e-9, length), c_of, Wt


def feasible(N, invS, npairs, check_conn=True):
    if N.covw < COVER * N.W - 1e-9:
        return False
    if check_conn and not is_connected(N):
        return False
    D = N.dist_from_peaks()
    if D is None or np.any(~np.isfinite(D[:, :N.nP])):
        return False
    det, _, cut, _, _ = analyze(N, D[:, :N.nP], invS, npairs, need_matrix=False)
    return det <= DETOUR and cut <= CUTOFF


def select_candidate_nodes(X, P):
    """Select dense population cells well separated from each other and peaks."""
    order = np.argsort(-X[:, 2], kind="stable")
    cells = []
    # Maintain a fast grid hash for separation checks
    inv_sep = 1.0 / CELLSEP
    grid = {}
    sep2 = CELLSEP * CELLSEP
    for p in P:
        gx, gy = int(math.floor(p[0] * inv_sep)), int(math.floor(p[1] * inv_sep))
        grid.setdefault((gx, gy), []).append((float(p[0]), float(p[1])))
    for i in order:
        if len(cells) >= MAXCELLS:
            break
        px, py = float(X[i, 0]), float(X[i, 1])
        gx, gy = int(math.floor(px * inv_sep)), int(math.floor(py * inv_sep))
        too_close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for qx, qy in grid.get((gx + dx, gy + dy), ()):
                    if (px - qx) ** 2 + (py - qy) ** 2 < sep2:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                break
        if too_close:
            continue
        cells.append((round(px, 4), round(py, 4)))
        grid.setdefault((gx, gy), []).append((px, py))
    return cells


def build_candidate_edges(pts, P, nP):
    cand_pairs = set()
    tri = Delaunay(pts)
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            a, b = int(min(a, b)), int(max(a, b))
            if math.dist(pts[a], pts[b]) <= MAXEDGE:
                cand_pairs.add((a, b))
    if KNN:
        t2 = cKDTree(pts)
        d, j = t2.query(pts, min(KNN + 1, len(pts)))
        for i in range(len(pts)):
            for kk in range(1, j.shape[1]):
                jj = int(j[i, kk])
                if i != jj and d[i, kk] <= 20.0:
                    cand_pairs.add((min(i, jj), max(i, jj)))
    # Peak MST + peak k-NN to prevent overly brittle tree starts
    Pdist = cdist(P, P)
    M = minimum_spanning_tree(Pdist + np.eye(nP) * 1e9).tocoo()
    mst_edges = []
    for a, b in zip(M.row, M.col):
        a, b = int(min(a, b)), int(max(a, b))
        if a != b:
            cand_pairs.add((a, b))
            mst_edges.append((a, b))
    return cand_pairs, mst_edges


def greedy_cover(N, X, mst_edges, alpha_spanner=0.0):
    """Grow a connected covering network from MST using lazy greedy benefit/length."""
    for e in mst_edges:
        N.add_sel(e)
    dsu = list(range(N.n))

    def find(a):
        while dsu[a] != a:
            dsu[a] = dsu[dsu[a]]
            a = dsu[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            dsu[ra] = rb
            return True
        return False

    for a, b in mst_edges:
        union(a, b)
    root0 = find(0)

    def benefit(e):
        bag = N.bags[e]
        if not len(bag):
            return 0.0
        ex = bag[N.counts[bag] == 0]
        return float(X[ex, 2].sum()) if len(ex) else 0.0

    heap = []
    for e, L in N.elen.items():
        if e in N.sel or L < 1e-9:
            continue
        b = benefit(e)
        if b > 0:
            heap.append((-(b / L), e))
    heapq.heapify(heap)
    blocked = []
    while N.covw / N.W < COVER and (heap or blocked):
        if not heap:
            for item in blocked:
                heapq.heappush(heap, item)
            blocked = []
            if not heap:
                break
        negs, e = heapq.heappop(heap)
        if e in N.sel:
            continue
        ru, rv = find(e[0]), find(e[1])
        if ru != root0 and rv != root0:
            blocked.append((negs, e))
            continue
        b = benefit(e)
        r = b / N.elen[e]
        if r <= 0:
            continue
        if heap and r < -heap[0][0] - 1e-15:
            heapq.heappush(heap, (-r, e))
            continue
        grew = ru != rv
        N.add_sel(e)
        union(e[0], e[1])
        root0 = find(0)
        if grew and blocked:
            for item in blocked:
                heapq.heappush(heap, item)
            blocked = []


def cover_local_search(N, X, rounds=3):
    """Destroy-and-regrow + cycle-shortcut on the covering network (fast, pre-repair)."""
    cell_edges = [[] for _ in range(len(X))]
    for ee, bag in N.bags.items():
        for j in bag:
            cell_edges[j].append(ee)
    eb = {}
    for ee in N.elen:
        if ee not in N.sel:
            bag = N.bags[ee]
            ex = bag[N.counts[bag] == 0]
            eb[ee] = float(X[ex, 2].sum()) if len(ex) else 0.0

    def cov_add(ee):
        N.sel.add(ee)
        for j in N.bags[ee]:
            if N.counts[j] == 0:
                w = float(X[j, 2])
                N.covw += w
                for f in cell_edges[j]:
                    if f not in N.sel:
                        eb[f] -= w
            N.counts[j] += 1

    def cov_remove(ee):
        N.sel.discard(ee)
        eb[ee] = 0.0
        for j in N.bags[ee]:
            N.counts[j] -= 1
            if N.counts[j] == 0:
                w = float(X[j, 2])
                N.covw -= w
                for f in cell_edges[j]:
                    if f not in N.sel:
                        eb[f] += w

    def regrow(forbidden):
        dsu = list(range(N.n))

        def ff(a):
            while dsu[a] != a:
                dsu[a] = dsu[dsu[a]]
                a = dsu[a]
            return a

        for a, b in N.sel:
            ra, rb = ff(a), ff(b)
            if ra != rb:
                dsu[ra] = rb
        r0 = ff(0)
        heap = []
        for ee, L in N.elen.items():
            if ee in N.sel or ee in forbidden or L <= 1e-9:
                continue
            v = eb.get(ee, 0.0)
            if v > 0:
                heap.append((-(v / L), ee))
        heapq.heapify(heap)
        blocked = []
        while N.covw / N.W < COVER and (heap or blocked):
            if not heap:
                for item in blocked:
                    heapq.heappush(heap, item)
                blocked = []
                if not heap:
                    break
            negs, ee = heapq.heappop(heap)
            if ee in N.sel or ee in forbidden:
                continue
            v = eb.get(ee, 0.0)
            r = v / N.elen[ee] if N.elen[ee] > 0 else 0.0
            if r <= 0:
                continue
            if heap and r < -heap[0][0] - 1e-15:
                heapq.heappush(heap, (-r, ee))
                continue
            ru, rv = ff(ee[0]), ff(ee[1])
            if ru != r0 and rv != r0:
                blocked.append((negs, ee))
                continue
            cov_add(ee)
            ra, rb = ff(ee[0]), ff(ee[1])
            if ra != rb:
                dsu[ra] = rb
            r0 = ff(0)
            if blocked:
                for item in blocked:
                    heapq.heappush(heap, item)
                blocked = []

    for _ in range(rounds):
        nacc = 0
        trial_edges = sorted(N.sel, key=lambda ee: -N.elen[ee])
        for et in trial_edges:
            if et not in N.sel:
                continue
            snap = N.snapshot()
            eb0 = eb.copy()
            old_len = N.total_len()
            cov_remove(et)
            regrow({et})
            new_len = N.total_len()
            if is_connected(N) and N.covw / N.W >= COVER - 1e-9 and new_len < old_len - 0.03:
                nacc += 1
                continue
            N.restore(snap)
            eb = eb0
        if nacc == 0:
            break

    # Cycle replacement on covering network
    for _ in range(3):
        usedn = set(u for ee in N.sel for u in ee)
        moved = 0
        for e2, L2 in sorted(N.elen.items(), key=lambda kv: kv[1]):
            if e2 in N.sel:
                continue
            a, b = e2
            if a not in usedn or b not in usedn or L2 < 0.05:
                continue
            adj2 = {}
            for ee in N.sel:
                x, y = ee
                adj2.setdefault(x, []).append((y, ee))
                adj2.setdefault(y, []).append((x, ee))
            par = {a: None}
            stack = [a]
            found = False
            while stack:
                u = stack.pop()
                if u == b:
                    found = True
                    break
                for v, ee in adj2.get(u, ()):
                    if v not in par:
                        par[v] = (u, ee)
                        stack.append(v)
            if not found:
                continue
            path = []
            cur = b
            while cur != a:
                p, ee = par[cur]
                path.append(ee)
                cur = p
            oldsum = sum(N.elen[ee] for ee in path)
            if L2 >= oldsum - 0.03:
                continue
            cov_add(e2)
            okm = False
            for f in sorted(path, key=lambda ee: -N.elen[ee]):
                loss = N.exclusive_loss(f)
                if N.covw - loss < COVER * N.W - 1e-9:
                    continue
                if N.elen[f] - L2 > 0.03:
                    cov_remove(f)
                    okm = True
                    moved += 1
                    break
            if not okm:
                cov_remove(e2)
        if moved == 0:
            break


def repair_network(N, invS, npairs, max_repair=250, short_det_iters=45):
    """Greedily add best chord (progress per km) until detour and cut-off are satisfied."""
    nP = N.nP
    pu, pv = np.triu_indices(nP, 1)
    inv_f = invS[pu, pv]

    for it in range(max_repair):
        D = N.dist_from_peaks()
        Dpp = D[:, :nP].copy()
        det, costly, cut, c_of, Wt = analyze(N, Dpp, invS, npairs, need_matrix=True)
        need_det = det > DETOUR
        need_cut = cut > CUTOFF
        if not need_det and not need_cut:
            break
        used = sorted(set(q for e in N.sel for q in e))
        up = N.pts[used]
        U = len(used)
        DD = cdist(up, up)
        iu, iv = np.triu_indices(U, 1)
        okp = (DD[iu, iv] > 0.05) & (DD[iu, iv] <= REPAIR_MAX)
        iu, iv = iu[okp], iv[okp]
        used_arr = np.asarray(used, dtype=np.int32)
        uu = used_arr[iu]
        vv = used_arr[iv]
        uu, vv = np.minimum(uu, vv), np.maximum(uu, vv)
        keep_mask = np.fromiter(
            ((int(a), int(b)) not in N.sel for a, b in zip(uu, vv)),
            dtype=bool,
            count=len(uu),
        )
        uu, vv = uu[keep_mask], vv[keep_mask]
        if len(uu) == 0:
            break
        dlen = DD[iu[keep_mask], iv[keep_mask]]
        mu = np.array([c_of.get(int(q), 0) for q in uu])
        mv = np.array([c_of.get(int(q), 0) for q in vv])
        need_d = max(det - DETOUR, 1e-4) if need_det else 1.0
        need_c = max((cut - CUTOFF) * N.total_len(), 1.0) if need_cut else 1.0
        Dpp_f = Dpp[pu, pv]

        def evaluate(mask):
            us, vs, ds = uu[mask], vv[mask], dlen[mask]
            ms = len(ds)
            gd = np.zeros(ms)
            if need_det:
                Aall = D[:, us].T
                Ball = D[:, vs].T
                chunk = 400
                for s0 in range(0, ms, chunk):
                    t0 = min(ms, s0 + chunk)
                    Aj = Aall[s0:t0][:, pu]
                    Ai = Aall[s0:t0][:, pv]
                    Bj = Ball[s0:t0][:, pu]
                    Bi = Ball[s0:t0][:, pv]
                    d3 = ds[s0:t0][:, None]
                    nm = np.minimum(Dpp_f[None], np.minimum(Ai + d3 + Bj, Bi + d3 + Aj))
                    gd[s0:t0] = 2.0 * np.sum(np.maximum(Dpp_f[None] - nm, 0.0) * inv_f[None], axis=1) / npairs
            gc = np.zeros(ms)
            if need_cut:
                mus, mvs = mu[mask], mv[mask]
                gc = Wt[mus, mvs]
                gc[mus == mvs] = 0.0
            prog = (gd / need_d if need_det else 0.0) + (gc / need_c if need_cut else 0.0)
            sc = prog / ds
            b = int(np.argmax(sc))
            return float(sc[b]), int(us[b]), int(vs[b])

        choice = None
        if need_det and it < short_det_iters:
            smask = dlen <= REPAIR_DET
            if np.any(smask):
                sb, ub, vb = evaluate(smask)
                if sb > 1e-12:
                    choice = (sb, ub, vb)
        if choice is None:
            choice = evaluate(np.ones(len(uu), dtype=bool))
        sb, ub, vb = choice
        if sb <= 1e-12:
            break
        e = N.ensure_edge(ub, vb)
        if e is not None:
            N.add_sel(e)


def try_removals(N, X, invS, npairs, order_edges):
    removed = 0.0
    cnt = 0
    for e in order_edges:
        if e not in N.sel:
            continue
        loss = N.exclusive_loss(e)
        if N.covw - loss < COVER * N.W - 1e-9:
            continue
        N.remove_sel(e)
        if feasible(N, invS, npairs, check_conn=True):
            removed += N.elen[e]
            cnt += 1
        else:
            N.add_sel(e)
    return removed, cnt


def prune_pass(N, X, invS, npairs):
    def edge_cov_weight(e):
        bag = N.bags[e]
        return float(X[bag, 2].sum()) if len(bag) else 0.0

    orders = [
        sorted(N.sel, key=lambda e: -N.elen[e]),
        sorted(N.sel, key=lambda e: -N.elen[e] / max(1, len(N.bags[e]))),
        sorted(N.sel, key=lambda e: N.exclusive_loss(e) / max(N.elen[e], 1e-6)),
        sorted(N.sel, key=lambda e: N.elen[e] / max(1.0, edge_cov_weight(e))),
    ]
    base_snap = N.snapshot()
    best_snap = None
    best_len = N.total_len()
    for order_edges in orders:
        N.restore(base_snap)
        try_removals(N, X, invS, npairs, order_edges)
        cur = N.total_len()
        if cur < best_len - 1e-6:
            best_len = cur
            best_snap = N.snapshot()
    if best_snap is not None:
        N.restore(best_snap)
    else:
        N.restore(base_snap)
    return best_len


def shortcut_pass(N, invS, npairs, max_iters=10):
    any_imp = False
    for _ in range(max_iters):
        improved = False
        adj = N.adj()
        for w in range(N.nP, N.n):
            nbrs = list(adj.get(w, ()))
            if len(nbrs) != 2:
                continue
            u, v = nbrs
            e1 = (min(u, w), max(u, w))
            e2 = (min(v, w), max(v, w))
            if e1 not in N.sel or e2 not in N.sel:
                continue
            newlen = float(math.dist(N.pts[u], N.pts[v]))
            oldlen = N.elen[e1] + N.elen[e2]
            if newlen >= oldlen - 1e-5:
                continue
            ne = (min(u, v), max(u, v))
            old_has = ne in N.sel
            snap = N.snapshot()
            N.remove_sel(e1)
            N.remove_sel(e2)
            if not old_has:
                N.ensure_edge(u, v)
                N.add_sel(ne)
            if feasible(N, invS, npairs, check_conn=True):
                improved = True
                any_imp = True
                adj[u].discard(w)
                adj[v].discard(w)
                adj[w] = set()
                adj[u].add(v)
                adj[v].add(u)
            else:
                N.restore(snap)
        if not improved:
            break
    return any_imp


def vertex_delete_pass(N, invS, npairs):
    """Try removing non-peak vertices of degree >= 3 and reconnecting neighbors with their MST."""
    any_imp = False
    adj = N.adj()
    cand_w = [w for w in range(N.nP, N.n) if len(adj.get(w, ())) >= 3]
    for w in cand_w:
        nbrs = sorted(adj.get(w, ()))
        if len(nbrs) < 3:
            continue
        inc = [(min(w, u), max(w, u)) for u in nbrs]
        if any(e not in N.sel for e in inc):
            continue
        old_len = sum(N.elen[e] for e in inc)
        pts_n = N.pts[nbrs]
        k = len(nbrs)
        M = minimum_spanning_tree(cdist(pts_n, pts_n) + np.eye(k) * 1e9).tocoo()
        new_edges = []
        new_len = 0.0
        for a, b in zip(M.row, M.col):
            ua, ub = nbrs[int(a)], nbrs[int(b)]
            e = (min(ua, ub), max(ua, ub))
            if e not in N.sel:
                new_edges.append(e)
                new_len += float(math.dist(N.pts[ua], N.pts[ub]))
        if new_len >= old_len - 0.02:
            continue
        snap = N.snapshot()
        for e in inc:
            N.remove_sel(e)
        for ua, ub in new_edges:
            e = N.ensure_edge(ua, ub)
            N.add_sel(e)
        if feasible(N, invS, npairs, check_conn=True):
            any_imp = True
            for u in nbrs:
                adj[u].discard(w)
            adj[w] = set()
            for ua, ub in new_edges:
                adj[ua].add(ub)
                adj[ub].add(ua)
        else:
            N.restore(snap)
    return any_imp


def edge_swap_pass(N, invS, npairs, max_len_delta=0.05, max_trials=120):
    """Remove a long edge and replace it with a shorter chord if feasible."""
    any_imp = False
    used = sorted(set(q for e in N.sel for q in e))
    if len(used) < 3:
        return False
    trial_edges = sorted(N.sel, key=lambda e: -N.elen[e])[:max_trials]
    for e_rem in trial_edges:
        if e_rem not in N.sel:
            continue
        L_rem = N.elen[e_rem]
        a, b = e_rem
        # Candidate replacement edges touching neighborhoods of a or b
        snap = N.snapshot()
        N.remove_sel(e_rem)
        # Try shortest feasible edge between two used nodes that isn't already selected
        # Restrict to edges shorter than L_rem - max_len_delta
        best_e = None
        best_L = L_rem - max_len_delta
        # Sample nearby pairs around a and b
        near_a = [u for u in used if u != a and math.dist(N.pts[a], N.pts[u]) < best_L]
        near_b = [u for u in used if u != b and math.dist(N.pts[b], N.pts[u]) < best_L]
        cands = set()
        for u in near_a[:10]:
            for v in near_b[:10]:
                if u != v:
                    ee = (min(u, v), max(u, v))
                    if ee not in N.sel and ee != e_rem:
                        L = float(math.dist(N.pts[u], N.pts[v]))
                        if L < best_L:
                            cands.add((L, ee))
        # Direct edges to closer neighbors of endpoints
        for u in near_a[:12]:
            ee = (min(a, u), max(a, u))
            if ee not in N.sel and ee != e_rem:
                L = float(math.dist(N.pts[a], N.pts[u]))
                if L < best_L:
                    cands.add((L, ee))
        for u in near_b[:12]:
            ee = (min(b, u), max(b, u))
            if ee not in N.sel and ee != e_rem:
                L = float(math.dist(N.pts[b], N.pts[u]))
                if L < best_L:
                    cands.add((L, ee))
        for _, ee in sorted(cands)[:10]:
            e_add = N.ensure_edge(ee[0], ee[1])
            N.add_sel(e_add)
            if feasible(N, invS, npairs, check_conn=True):
                best_e = e_add
                break
            N.remove_sel(e_add)
        if best_e is not None:
            any_imp = True
        else:
            N.restore(snap)
    return any_imp


def refine_steiner(N, invS, npairs, rounds=3, check_constraints=True):
    """Move non-peak nodes toward their geometric median (degree >= 3) or segment projection (degree 2)."""
    for _ in range(rounds):
        adj = N.adj()
        n_moves = 0
        for w in range(N.nP, N.n):
            nbrs = sorted(adj.get(w, ()))
            if len(nbrs) < 2:
                continue
            inc = [(min(w, u), max(w, u)) for u in nbrs]
            if any(e not in N.sel for e in inc):
                continue
            w0 = N.pts[w].copy()
            if len(nbrs) == 2:
                a, b = N.pts[nbrs[0]], N.pts[nbrs[1]]
                dvec = b - a
                dd = float(dvec @ dvec)
                if dd < 1e-12:
                    continue
                t = min(1.0, max(0.0, float((w0 - a) @ dvec / dd)))
                target = a + t * dvec
            else:
                pts_n = N.pts[nbrs]
                med = pts_n.mean(axis=0)
                for _ in range(8):
                    dv = med[None, :] - pts_n
                    dist = np.sqrt(np.sum(dv * dv, axis=1))
                    wt = 1.0 / np.maximum(dist, 1e-6)
                    med = (pts_n * wt[:, None]).sum(axis=0) / wt.sum()
                target = med
            if float(np.sum((target - w0) ** 2)) < 1e-6:
                continue

            cur_pt = w0.copy()

            def apply_point(newpt):
                old_bags = {e: N.bags[e] for e in inc}
                old_len = {e: N.elen[e] for e in inc}
                for e in inc:
                    N.remove_sel(e)
                N.pts[w] = newpt
                for e in inc:
                    N.elen[e] = float(math.dist(N.pts[e[0]], N.pts[e[1]]))
                    N.bags[e] = N.seg_bag(e[0], e[1])
                for e in inc:
                    N.add_sel(e)
                if check_constraints:
                    ok = feasible(N, invS, npairs, check_conn=False)
                else:
                    ok = N.covw / N.W >= COVER - 1e-9
                if ok:
                    return True
                for e in inc:
                    N.remove_sel(e)
                N.pts[w] = cur_pt
                for e in inc:
                    N.bags[e] = old_bags[e]
                    N.elen[e] = old_len[e]
                for e in inc:
                    N.add_sel(e)
                return False

            # Binary search along segment w0 -> target for max feasible move
            if apply_point(target):
                n_moves += 1
                continue
            lo, hi = 0.0, 1.0
            moved = False
            for _ in range(6):
                mid = (lo + hi) * 0.5
                pt = w0 + mid * (target - w0)
                if apply_point(pt):
                    cur_pt = pt.copy()
                    lo = mid
                    moved = True
                else:
                    hi = mid
            if moved:
                n_moves += 1
        if n_moves == 0:
            break


def leaf_shorten(N, X, rounds=4, n_angles=65):
    """Exact minimum-radius direction search for non-peak degree-1 leaf nodes."""
    R2 = (COV_R - 0.002) ** 2
    for _ in range(rounds):
        adj = N.adj()
        moved = 0
        for w in range(N.nP, N.n):
            nbrs = sorted(adj.get(w, ()))
            if len(nbrs) != 1:
                continue
            u = nbrs[0]
            e = (min(w, u), max(w, u))
            if e not in N.sel:
                continue
            w0 = N.pts[w].copy()
            up = N.pts[u]
            cur_len = float(math.dist(w0, up))
            if cur_len < 0.05:
                continue
            bag = N.bags[e]
            excl = bag[N.counts[bag] == 1] if len(bag) else np.empty(0, dtype=np.int32)
            if not len(excl):
                continue
            Pex = X[excl, :2] - up
            d0 = (w0 - up) / cur_len
            a0 = math.atan2(d0[1], d0[0])
            angs = a0 + np.linspace(-math.pi * 0.5, math.pi * 0.5, n_angles)
            dirs = np.stack([np.cos(angs), np.sin(angs)], axis=1)
            proj = Pex @ dirs.T
            dx = Pex[:, None, 0] - proj * dirs[None, :, 0]
            dy = Pex[:, None, 1] - proj * dirs[None, :, 1]
            perp2 = dx * dx + dy * dy
            feas = np.all(perp2 <= R2, axis=0)
            if not np.any(feas):
                continue
            req = proj - np.sqrt(np.maximum(0.0, R2 - perp2))
            rr = np.maximum(0.05, np.max(req, axis=0))
            cands = [(float(rr[k]), dirs[k]) for k in range(len(angs)) if feas[k] and rr[k] < cur_len - 1e-4]
            cands.sort(key=lambda t: t[0])
            old_bag = N.bags[e]
            old_len = N.elen[e]
            for r, dd in cands:
                pt = up + r * dd
                N.remove_sel(e)
                N.pts[w] = pt
                N.elen[e] = r
                N.bags[e] = N.seg_bag(e[0], e[1])
                N.add_sel(e)
                if N.covw / N.W >= COVER - 1e-9:
                    moved += 1
                    break
                N.remove_sel(e)
                N.pts[w] = w0
                N.elen[e] = old_len
                N.bags[e] = old_bag
                N.add_sel(e)
        if moved == 0:
            break


def build(people, peaks):
    t0 = time.time()
    X = np.asarray(people, float)
    P = np.asarray(peaks, float)
    nP = len(P)

    cells = select_candidate_nodes(X, P)
    node = [tuple(p) for p in P] + cells
    pts = np.asarray(node, float)

    N = Net(pts, X, nP)
    S = cdist(P, P)
    with np.errstate(divide="ignore", invalid="ignore"):
        invS = np.where(S > 0, 1.0 / S, 0.0)
    npairs = nP * (nP - 1) / 2.0

    cand_pairs, mst_edges = build_candidate_edges(pts, P, nP)
    for e in cand_pairs:
        N.add_cand(*e)

    # 1. Greedy covering network + local search on cover
    greedy_cover(N, X, mst_edges)
    cover_local_search(N, X, rounds=3)
    refine_steiner(N, invS, npairs, rounds=2, check_constraints=False)
    leaf_shorten(N, X, rounds=3)

    # 2. Repair detour and cut-off constraints
    repair_network(N, invS, npairs, max_repair=250, short_det_iters=45)

    # 3. Iterative prune, shortcut, vertex delete, Steiner refine, leaf shorten
    prune_pass(N, X, invS, npairs)
    for _ in range(4):
        if time.time() - t0 > TIME_BUDGET:
            break
        L0 = N.total_len()
        refine_steiner(N, invS, npairs, rounds=3, check_constraints=True)
        leaf_shorten(N, X, rounds=3)
        vertex_delete_pass(N, invS, npairs)
        shortcut_pass(N, invS, npairs)
        prune_pass(N, X, invS, npairs)
        L1 = N.total_len()
        if L1 >= L0 - 0.05:
            break

    # 4. Final constraint repair if anything drifted, then edge swaps & polish
    repair_network(N, invS, npairs, max_repair=120, short_det_iters=30)
    prune_pass(N, X, invS, npairs)
    if time.time() - t0 < TIME_BUDGET:
        edge_swap_pass(N, invS, npairs)
        shortcut_pass(N, invS, npairs)
        prune_pass(N, X, invS, npairs)
        refine_steiner(N, invS, npairs, rounds=2, check_constraints=True)
        leaf_shorten(N, X, rounds=2)
        prune_pass(N, X, invS, npairs)

    D = N.dist_from_peaks()
    det, costly, cut, _, _ = analyze(N, D[:, :nP], invS, npairs, need_matrix=False)
    print(
        "FINAL len %.1f det %.3f cut %.4f cov %.4f time %.1fs"
        % (N.total_len(), det, cut, N.covw / N.W, time.time() - t0),
        file=sys.stderr,
    )

    used = sorted(set(list(range(nP)) + [q for e in N.sel for q in e]))
    remap = {u: i for i, u in enumerate(used)}
    nodes = [N.pts[u].tolist() for u in used]
    links = [[remap[e[0]], remap[e[1]]] for e in sorted(N.sel)]
    peaks_idx = [remap[i] for i in range(nP)]
    return {"nodes": nodes, "links": links, "peaks": peaks_idx}


def fallback(city):
    P = np.asarray(city["peaks"], float)
    nP = len(P)
    M = minimum_spanning_tree(cdist(P, P) + np.eye(nP) * 1e9).tocoo()
    links = [[int(min(a, b)), int(max(a, b))] for a, b in zip(M.row, M.col) if int(a) != int(b)]
    return {"nodes": P.tolist(), "links": links, "peaks": list(range(nP))}


def main():
    with open(sys.argv[1]) as f:
        city = json.load(f)
    try:
        net = build(city["people"], city["peaks"])
        if not net["links"] or len(net["peaks"]) != len(city["peaks"]):
            raise ValueError("bad network")
    except Exception:
        net = fallback(city)
    with open(sys.argv[2], "w") as f:
        json.dump(net, f)


if __name__ == "__main__":
    main()
