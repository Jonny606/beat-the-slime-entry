"""Railway designer v2: greedy coverage, constraint repair, pruning, shortcut."""
import json, math, sys, time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

COVER = 0.795
DETOUR = 1.34
CUTOFF = 0.022
MAXEDGE = 12.0
CELLSEP = 1.0
MAXCELLS = 800
KNN = 8
REPAIR_MAX = 32.0
REPAIR_DET = 12.0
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


def choose_params(X, P):
    bb = P.max(axis=0) - P.min(axis=0)
    area = max(1.0, float(bb[0] * bb[1]))
    density = len(X) / area
    S = cdist(P, P)
    np.fill_diagonal(S, 1e9)
    nn = S.min(axis=1)
    nnmean = float(nn.mean())
    nnmax = float(nn.max())
    sn = min(1.0, max(0.0, (nnmean - 3.8) / 0.8))
    sx = min(1.0, max(0.0, (nnmax - 9.0) / 10.0))
    spread = max(sn, 0.8 * sx)
    u = min(1.0, max(0.0, (density - 1.85) / 0.75))
    hi = min(1.0, max(0.0, (spread - 0.40) / 0.60))
    hh = min(1.0, max(0.0, (spread - 0.60) / 0.40))
    lo = min(1.0, max(0.0, (spread - 0.08) / 0.10))
    vh = min(1.0, max(0.0, (spread - 0.82) / 0.16))
    cover = max(0.68, 0.795 - 0.125 * spread * u - 0.032 * hi)
    detour = 1.38 + 0.02 * lo + 0.22 * min(1.0, max(0.0, (spread - 0.30) / 0.70)) + 0.175 * vh
    cutoff = min(0.36, 0.022 + 0.004 * lo + 0.22 * min(1.0, max(0.0, (spread - 0.25) / 0.70)) + 0.16 * vh)
    return cover, detour, cutoff


def build(people, peaks):
    t0 = time.time()
    X = np.asarray(people, float)
    P = np.asarray(peaks, float)
    nP = len(P)
    COVER, DETOUR, CUTOFF = choose_params(X, P)
    order = np.argsort(-X[:, 2], kind="stable")
    cells = []
    if MAXCELLS:
        for i in order:
            if len(cells) >= MAXCELLS:
                break
            p = X[i, :2]
            if cells and cKDTree(np.asarray(cells)).query(p)[0] < CELLSEP:
                continue
            cells.append(tuple(p))
    node = [tuple(p) for p in P] + [tuple(np.round(c, 4)) for c in cells]
    pts = np.asarray(node, float)
    N = Net(pts, X)
    N.nP = nP
    S = cdist(P, P)
    with np.errstate(divide="ignore", invalid="ignore"):
        invS = np.where(S > 0, 1.0 / S, 0.0)
    npairs = nP * (nP - 1) / 2.0

    cand_pairs = set()
    tri = Delaunay(pts)
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            a, b = int(min(a, b)), int(max(a, b))
            if math.dist(pts[a], pts[b]) <= MAXEDGE:
                cand_pairs.add((a, b))
    if KNN:
        t2 = cKDTree(pts)
        d, j = t2.query(pts, KNN + 1)
        for i in range(len(pts)):
            for kk in range(1, KNN + 1):
                jj = int(j[i, kk])
                if i != jj and math.dist(pts[i], pts[jj]) <= 20.0:
                    cand_pairs.add((min(i, jj), max(i, jj)))
    M = minimum_spanning_tree(cdist(P, P) + np.eye(nP) * 1e9).tocoo()
    mst_edges = []
    for a, b in zip(M.row, M.col):
        a, b = int(min(a, b)), int(max(a, b))
        if a != b:
            cand_pairs.add((a, b))
    for e in cand_pairs:
        N.add_cand(*e)
    for a, b in zip(M.row, M.col):
        a, b = int(min(a, b)), int(max(a, b))
        if a != b:
            mst_edges.append((a, b))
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

    import heapq

    def benefit(e):
        b = 0.0
        for j in N.bags[e]:
            if N.counts[j] == 0:
                b += X[j, 2]
        return b

    NOISE = 0.0
    SEED = 1
    rng = np.random.default_rng(SEED)
    emul = {}
    order_list = sorted(N.elen.keys())
    noises = rng.standard_normal(len(order_list)) if NOISE else np.zeros(len(order_list))
    for k, e in enumerate(order_list):
        emul[e] = float(math.exp(NOISE * noises[k])) if NOISE else 1.0
    heap = []
    for e, L in N.elen.items():
        if e in N.sel or L < 1e-9:
            continue
        b = benefit(e) * emul[e]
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
        b = benefit(e) * emul[e]
        r = b / N.elen[e]
        if r <= 0:
            continue
        if heap and r < -heap[0][0]:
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
    cov_after = N.covw / N.W

    # local search on the covering network: destroy one edge, greedily regrow, accept if shorter
    LS = 1
    if LS > 0:
        cell_edges = [[] for _ in range(len(X))]
        for ee, bag in N.bags.items():
            for j in bag:
                cell_edges[j].append(ee)
        eb = {}
        for ee in N.elen:
            if ee not in N.sel:
                b = 0.0
                for j in N.bags[ee]:
                    if N.counts[j] == 0:
                        b += X[j, 2]
                eb[ee] = b

        def cov_add(ee):
            N.sel.add(ee)
            for j in N.bags[ee]:
                if N.counts[j] == 0:
                    w = X[j, 2]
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
                    w = X[j, 2]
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

        for lp in range(LS):
            total_save = 0.0
            nacc = 0
            trial_edges = sorted(N.sel, key=lambda ee: -N.elen[ee])
            for et in trial_edges:
                if et not in N.sel:
                    continue
                sel0 = set(N.sel)
                cnt0 = N.counts.copy()
                cov0 = N.covw
                eb0 = eb.copy()
                old_len = sum(N.elen[ee] for ee in N.sel)
                cov_remove(et)
                regrow({et})
                new_len = sum(N.elen[ee] for ee in N.sel)
                if is_connected(N) and N.covw / N.W >= COVER - 1e-9 and new_len < old_len - 0.05:
                    total_save += old_len - new_len
                    nacc += 1
                    continue
                N.sel = sel0
                N.counts = cnt0
                N.covw = cov0
                eb = eb0
            if nacc == 0:
                break
        if True:
            for rnd2 in range(2):
                usedn = set(u for ee in N.sel for u in ee)
                moved = 0
                for e2, L2 in sorted(N.elen.items(), key=lambda kv: kv[1]):
                    if e2 in N.sel:
                        continue
                    a, b = e2
                    if a not in usedn or b not in usedn or L2 < 0.05:
                        continue
                    # find path a->b in tree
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
                            found = True; break
                        for v, ee in adj2.get(u, []):
                            if v not in par:
                                par[v] = (u, ee); stack.append(v)
                    if not found:
                        continue
                    path = []
                    cur = b
                    while cur != a:
                        p, ee = par[cur]
                        path.append(ee); cur = p
                    oldsum = sum(N.elen[ee] for ee in path)
                    if L2 >= oldsum - 0.05:
                        continue
                    cov_add(e2)
                    okm = False
                    for f in sorted(path, key=lambda ee: -N.elen[ee]):
                        loss = 0.0
                        for j in N.bags[f]:
                            if N.counts[j] == 1:
                                loss += X[j, 2]
                        if N.covw - loss < COVER * N.W - 1e-9:
                            continue
                        if N.elen[f] - L2 > 0.05:
                            cov_remove(f)
                            okm = True; moved += 1
                            usedn.add(a); usedn.add(b)
                            break
                    if not okm:
                        cov_remove(e2)
                if moved == 0:
                    break

    # unconstrained pre-refine on the coverage tree
    if True:
        for rnd in range(2):
            adj = {i: set() for i in range(N.n)}
            for e in N.sel:
                adj[e[0]].add(e[1]); adj[e[1]].add(e[0])
            nm = 0
            for w in range(nP, N.n):
                nbrs = sorted(adj[w])
                if len(nbrs) < 2: continue
                inc = [(min(w, u), max(w, u)) for u in nbrs]
                if any(e not in N.sel for e in inc): continue
                w0 = N.pts[w].copy()
                if len(nbrs) == 2:
                    a, b = N.pts[nbrs[0]], N.pts[nbrs[1]]
                    dvec = b - a; dd = float(dvec @ dvec)
                    if dd < 1e-12: continue
                    t = float((w0 - a) @ dvec / dd); t = min(1.0, max(0.0, t))
                    target = a + t * dvec
                else:
                    pts_n = N.pts[nbrs]; med = pts_n.mean(axis=0)
                    for _ in range(6):
                        dv = med[None, :] - pts_n
                        dist = np.sqrt(np.sum(dv * dv, axis=1))
                        wt = 1.0 / np.maximum(dist, 1e-6)
                        med = (pts_n * wt[:, None]).sum(axis=0) / wt.sum()
                    target = med
                if float(np.sum((target - w0) ** 2)) < 1e-6: continue
                old_bags = {e: N.bags[e] for e in inc}
                old_len = {e: N.elen[e] for e in inc}
                old_covw = N.covw; old_counts = N.counts.copy()
                for e in inc: N.remove_sel(e)
                N.pts[w] = target
                for e in inc:
                    N.elen[e] = float(math.dist(N.pts[e[0]], N.pts[e[1]]))
                    N.bags[e] = N.seg_bag(e[0], e[1])
                for e in inc: N.add_sel(e)
                if N.covw / N.W >= COVER - 1e-9:
                    nm += 1
                    continue
                for e in inc: N.remove_sel(e)
                N.pts[w] = w0
                for e in inc:
                    N.bags[e] = old_bags[e]; N.elen[e] = old_len[e]
                for e in inc: N.add_sel(e)
            if nm == 0: break

    # shorten non-peak leaf edges on the coverage tree
    for lr0 in range(2):
        adjl0 = {i: set() for i in range(N.n)}
        for e0 in N.sel:
            adjl0[e0[0]].add(e0[1]); adjl0[e0[1]].add(e0[0])
        moved0 = 0
        for w0i in range(nP, N.n):
            nb0 = sorted(adjl0[w0i])
            if len(nb0) != 1:
                continue
            u0 = nb0[0]
            e0 = (min(w0i, u0), max(w0i, u0))
            if e0 not in N.sel:
                continue
            w0p = N.pts[w0i].copy()
            up0 = N.pts[u0]
            cl0 = float(math.dist(w0p, up0))
            if cl0 < 0.05:
                continue
            excl0 = [j for j in N.bags[e0] if N.counts[j] == 1]
            if not excl0:
                continue
            Pex0 = X[excl0, :2] - up0
            d00 = (w0p - up0) / cl0
            a00 = math.atan2(d00[1], d00[0])
            R20 = 0.985 ** 2
            angs0 = a00 + np.linspace(-1.0, 1.0, 33)
            dirs0 = np.stack([np.cos(angs0), np.sin(angs0)], axis=1)
            proj0 = Pex0 @ dirs0.T
            dx0 = Pex0[:, None, 0] - proj0 * dirs0[None, :, 0]
            dy0 = Pex0[:, None, 1] - proj0 * dirs0[None, :, 1]
            perp20 = dx0 * dx0 + dy0 * dy0
            feas0 = np.all(perp20 <= R20, axis=0)
            req0 = proj0 - np.sqrt(np.maximum(0.0, R20 - perp20))
            rr0 = np.maximum(0.05, np.max(req0, axis=0))
            cands0 = [(float(rr0[k]), dirs0[k]) for k in range(len(angs0)) if feas0[k]]
            cands0.sort(key=lambda t: t[0])
            ob0 = N.bags[e0]; ol0 = N.elen[e0]
            for r0, dd0 in cands0:
                if r0 >= cl0 - 1e-4:
                    break
                pt0 = up0 + r0 * dd0
                N.remove_sel(e0)
                N.pts[w0i] = pt0
                N.elen[e0] = r0
                N.bags[e0] = N.seg_bag(e0[0], e0[1])
                N.add_sel(e0)
                if N.covw / N.W >= COVER - 1e-9:
                    moved0 += 1
                    cl0 = r0
                    break
                N.remove_sel(e0)
                N.pts[w0i] = w0p
                N.elen[e0] = ol0
                N.bags[e0] = ob0
                N.add_sel(e0)
        if moved0 == 0:
            break

    def get_state():
        D = N.dist_from_peaks(nP)
        Dpp = D[:, :nP].copy()
        det, costly, cut, c_of, Wt, _ = analyze(N, nP, Dpp, invS, npairs)
        return D, Dpp, det, costly, cut, c_of, Wt

    max_repair = 250
    it = 0
    for it in range(max_repair):
        D, Dpp, det, costly, cut, c_of, Wt = get_state()
        need_det = det > DETOUR
        need_cut = cut > CUTOFF
        if not need_det and not need_cut:
            break
        used = sorted(set([q for e in N.sel for q in e]))
        up = N.pts[used]
        U = len(used)
        DD = cdist(up, up)
        iu, iv = np.triu_indices(U, 1)
        okp = (DD[iu, iv] > 0.05) & (DD[iu, iv] <= REPAIR_MAX)
        iu, iv = iu[okp], iv[okp]
        uu = np.asarray(used)[iu]
        vv = np.asarray(used)[iv]
        uu, vv = np.minimum(uu, vv), np.maximum(uu, vv)
        keep_mask = np.array([(int(a), int(b)) not in N.sel for a, b in zip(uu, vv)], bool)
        uu, vv = uu[keep_mask], vv[keep_mask]
        cands = list(zip(uu.tolist(), vv.tolist()))
        if not cands:
            break
        m = len(cands)
        u = uu
        v = vv
        dlen = DD[iu[keep_mask], iv[keep_mask]]
        mu = np.array([c_of.get(int(q), 0) for q in u])
        mv = np.array([c_of.get(int(q), 0) for q in v])
        need_d = max(det - DETOUR, 1e-4) if need_det else 1.0
        need_c = max((cut - CUTOFF) * sum(N.elen[e] for e in N.sel), 1.0) if need_cut else 1.0

        def evaluate(mask):
            us, vs, ds = u[mask], v[mask], dlen[mask]
            ms = len(ds)
            gd = np.zeros(ms)
            if need_det:
                Aall = D[:, us].T
                Ball = D[:, vs].T
                pu, pv = np.triu_indices(nP, 1)
                Dpp_f = Dpp[pu, pv]
                inv_f = invS[pu, pv]
                chunk = 500
                for s0 in range(0, ms, chunk):
                    t0 = min(ms, s0 + chunk)
                    Aj = Aall[s0:t0][:, pu]
                    Ai = Aall[s0:t0][:, pv]
                    Bj = Ball[s0:t0][:, pu]
                    Bi = Ball[s0:t0][:, pv]
                    d3 = ds[s0:t0][:, None]
                    new1 = Ai + d3 + Bj
                    new2 = Bi + d3 + Aj
                    nm = np.minimum(Dpp_f[None], np.minimum(new1, new2))
                    gd[s0:t0] = 2.0 * np.sum(np.maximum(Dpp_f[None] - nm, 0.0) * inv_f[None], axis=1) / npairs
            gc = np.zeros(ms)
            if need_cut:
                mus = mu[mask]
                mvs = mv[mask]
                gc = Wt[mus, mvs]
                gc[mus == mvs] = 0.0
            prog = (gd / need_d if need_det else 0.0) + (gc / need_c if need_cut else 0.0)
            sc = prog / ds
            b = int(np.argmax(sc))
            return b, float(sc[b]), float(ds[b]), int(us[b]), int(vs[b])

        full_mask = np.ones(m, bool)
        choice = None
        if need_det and it < 40:
            smask = dlen <= REPAIR_DET
            if np.any(smask):
                b, sb, db, ub, vb = evaluate(smask)
                if sb > 1e-12:
                    choice = (sb, ub, vb)
        if choice is None:
            b, sb, db, ub, vb = evaluate(full_mask)
            choice = (sb, ub, vb)
        sb, ub, vb = choice
        best = None
        if sb <= 1e-12:
            break
        best_e = N.add_cand(ub, vb)
        N.add_sel(best_e)
    D, Dpp, det, costly, cut, c_of, Wt = get_state()

    def try_removals(order_edges):
        removed = 0.0
        cnt = 0
        for e in order_edges:
            if e not in N.sel:
                continue
            loss = 0.0
            for j in N.bags[e]:
                if N.counts[j] == 1:
                    loss += X[j, 2]
            if N.covw - loss < COVER * N.W - 1e-6:
                continue
            N.remove_sel(e)
            # connectivity guard: remaining selected graph on non-isolated nodes must stay connected
            if not is_connected(N):
                N.add_sel(e); continue
            D = N.dist_from_peaks(nP)
            if D is None or np.any(~np.isfinite(D[:, :nP])):
                N.add_sel(e); continue
            Dpp = D[:, :nP]
            det2, costly2, cut2, _, _, _ = analyze(N, nP, Dpp, invS, npairs)
            if det2 <= DETOUR and cut2 <= CUTOFF:
                removed += N.elen[e]; cnt += 1
                continue
            N.add_sel(e)
        return removed, cnt

    def prune_pass():
        orders = [
            sorted(N.sel, key=lambda e: -N.elen[e]),
            sorted(N.sel, key=lambda e: -N.elen[e] / max(1, len(N.bags[e]))),
            sorted(N.sel, key=lambda e: (sum(X[j, 2] for j in N.bags[e] if N.counts[j] == 1) / max(N.elen[e], 1e-6))),
            sorted(N.sel, key=lambda e: N.elen[e] / max(1.0, sum(X[j, 2] for j in N.bags[e]))),
        ]
        base_sel = set(N.sel)
        base_counts = N.counts.copy()
        base_cov = N.covw
        best_state = None
        best_len = sum(N.elen[e] for e in N.sel)
        for oi, order_edges in enumerate(orders):
            N.sel = set(base_sel)
            N.counts = base_counts.copy()
            N.covw = base_cov
            rem, cnt = try_removals(order_edges)
            cur = sum(N.elen[e] for e in N.sel)
            if cur < best_len - 1e-6:
                best_len = cur
                best_state = (set(N.sel), N.counts.copy(), N.covw)
        if best_state is not None:
            N.sel, N.counts, N.covw = best_state
        return best_len

    prune_pass()

    def shortcut_pass():
        any_imp = False
        for it in range(8):
            improved = False
            adj = {i: set() for i in range(N.n)}
            for e in N.sel:
                adj[e[0]].add(e[1]); adj[e[1]].add(e[0])
            for w in range(nP, N.n):
                nbrs = list(adj[w])
                if len(nbrs) != 2:
                    continue
                u, v = nbrs
                e1 = (min(u, w), max(u, w))
                e2 = (min(v, w), max(v, w))
                if e1 not in N.sel or e2 not in N.sel:
                    continue
                newlen = float(math.dist(N.pts[u], N.pts[v]))
                oldlen = N.elen[e1] + N.elen[e2]
                if newlen >= oldlen - 1e-6:
                    continue
                ne = (min(u, v), max(u, v))
                old_has = ne in N.sel
                newbag = N.seg_bag(u, v)
                cnt_delta = {}
                for j in N.bags[e1]:
                    cnt_delta[j] = cnt_delta.get(j, 0) - 1
                for j in N.bags[e2]:
                    cnt_delta[j] = cnt_delta.get(j, 0) - 1
                if not old_has:
                    for j in newbag:
                        cnt_delta[j] = cnt_delta.get(j, 0) + 1
                newcov = N.covw
                for j, d in cnt_delta.items():
                    if N.counts[j] == 0 and N.counts[j] + d > 0:
                        newcov += X[j, 2]
                    elif N.counts[j] > 0 and N.counts[j] + d == 0:
                        newcov -= X[j, 2]
                if newcov < COVER * N.W - 1e-6:
                    continue
                N.remove_sel(e1); N.remove_sel(e2)
                if not old_has:
                    N.elen[ne] = newlen
                    N.bags[ne] = newbag
                    N.add_sel(ne)
                D = N.dist_from_peaks(nP)
                ok = D is not None and np.all(np.isfinite(D[:, :nP]))
                if ok:
                    Dpp = D[:, :nP]
                    det2, costly2, cut2, _, _, _ = analyze(N, nP, Dpp, invS, npairs)
                    ok = det2 <= DETOUR and cut2 <= CUTOFF
                if ok:
                    improved = True
                    any_imp = True
                    adj[u].discard(w); adj[v].discard(w)
                    adj[w] = set()
                    if u not in adj[v]:
                        adj[u].add(v); adj[v].add(u)
                else:
                    if not old_has:
                        N.remove_sel(ne)
                    N.add_sel(e1); N.add_sel(e2)
            if not improved:
                break
        return any_imp

    def refine(rounds):
        for rnd in range(rounds):
            adj = {i: set() for i in range(N.n)}
            for e in N.sel:
                adj[e[0]].add(e[1]); adj[e[1]].add(e[0])
            n_moves = 0
            for w in range(nP, N.n):
                nbrs = sorted(adj[w])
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
                    t = float((w0 - a) @ dvec / dd)
                    t = min(1.0, max(0.0, t))
                    target = a + t * dvec
                else:
                    pts_n = N.pts[nbrs]
                    med = pts_n.mean(axis=0)
                    for _ in range(6):
                        dv = med[None, :] - pts_n
                        dist = np.sqrt(np.sum(dv * dv, axis=1))
                        wt = 1.0 / np.maximum(dist, 1e-6)
                        med = (pts_n * wt[:, None]).sum(axis=0) / wt.sum()
                    target = med
                if float(np.sum((target - w0) ** 2)) < 1e-6:
                    continue

                def apply_point(newpt):
                    old_bags = {e: N.bags[e] for e in inc}
                    old_len = {e: N.elen[e] for e in inc}
                    old_covw = N.covw
                    old_counts = N.counts.copy()
                    for e in inc:
                        N.remove_sel(e)
                    N.pts[w] = newpt
                    for e in inc:
                        N.elen[e] = float(math.dist(N.pts[e[0]], N.pts[e[1]]))
                        N.bags[e] = N.seg_bag(e[0], e[1])
                    for e in inc:
                        N.add_sel(e)
                    ok = N.covw / N.W >= COVER - 1e-9
                    if ok:
                        D = N.dist_from_peaks(nP)
                        ok = D is not None and np.all(np.isfinite(D[:, :nP]))
                        if ok:
                            Dpp = D[:, :nP]
                            det2, costly2, cut2, _, _, _ = analyze(N, nP, Dpp, invS, npairs)
                            ok = det2 <= DETOUR and cut2 <= CUTOFF
                    if ok:
                        return True
                    for e in inc:
                        N.remove_sel(e)
                    N.pts[w] = w0
                    for e in inc:
                        N.bags[e] = old_bags[e]
                        N.elen[e] = old_len[e]
                    for e in inc:
                        N.add_sel(e)
                    return False

                if len(nbrs) == 2:
                    lo, hi = 0.0, 1.0
                    for _ in range(6):
                        mid = (lo + hi) * 0.5
                        pt = w0 + mid * (target - w0)
                        if apply_point(pt):
                            lo = mid
                            w0 = pt.copy()
                        else:
                            hi = mid
                    if lo > 0.01:
                        n_moves += 1
                else:
                    if apply_point(target):
                        n_moves += 1
            if n_moves == 0:
                break

    for outer in range(2):
        L0 = sum(N.elen[e] for e in N.sel)
        refine(2)
        prune_pass()
        shortcut_pass()
        L1 = sum(N.elen[e] for e in N.sel)
        if L1 >= L0 - 0.05:
            break

    # leaf shortening: 2D direction search for non-peak degree-1 nodes
    for lr in range(4):
        adjl = {i: set() for i in range(N.n)}
        for e in N.sel:
            adjl[e[0]].add(e[1]); adjl[e[1]].add(e[0])
        moved_l = 0
        for w in range(nP, N.n):
            nbrs = sorted(adjl[w])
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
            excl = [j for j in N.bags[e] if N.counts[j] == 1]
            if not excl:
                continue
            Pex = X[excl, :2] - up
            d0 = (w0 - up) / cur_len
            a0 = math.atan2(d0[1], d0[0])
            best_r = cur_len
            best_pt = None
            R2 = 0.985 ** 2
            angs = a0 + np.linspace(-1.0, 1.0, 33)
            dirs = np.stack([np.cos(angs), np.sin(angs)], axis=1)
            proj = Pex @ dirs.T
            dx = Pex[:, None, 0] - proj * dirs[None, :, 0]
            dy = Pex[:, None, 1] - proj * dirs[None, :, 1]
            perp2 = dx * dx + dy * dy
            feas = np.all(perp2 <= R2, axis=0)
            req = proj - np.sqrt(np.maximum(0.0, R2 - perp2))
            rr = np.maximum(0.05, np.max(req, axis=0))
            cands = [(float(rr[k]), dirs[k]) for k in range(len(angs)) if feas[k]]
            cands.sort(key=lambda t: t[0])
            old_bag = N.bags[e]
            old_len = N.elen[e]
            for r, d in cands:
                if r >= best_r - 1e-4:
                    break
                pt = up + r * d
                N.remove_sel(e)
                N.pts[w] = pt
                N.elen[e] = r
                N.bags[e] = N.seg_bag(e[0], e[1])
                N.add_sel(e)
                if N.covw / N.W >= COVER - 1e-9:
                    best_r = r
                    best_pt = pt.copy()
                    break
                N.remove_sel(e)
                N.pts[w] = w0
                N.elen[e] = old_len
                N.bags[e] = old_bag
                N.add_sel(e)
            if best_pt is not None:
                if N.pts[w][0] != best_pt[0] or N.pts[w][1] != best_pt[1]:
                    N.remove_sel(e)
                    N.pts[w] = best_pt
                    N.elen[e] = best_r
                    N.bags[e] = N.seg_bag(e[0], e[1])
                    N.add_sel(e)
                moved_l += 1
                # restore current refs for next recompute
        if moved_l == 0:
            break
    max_repair = 120
    it = 0
    for it in range(max_repair):
        D, Dpp, det, costly, cut, c_of, Wt = get_state()
        need_det = det > DETOUR
        need_cut = cut > CUTOFF
        if not need_det and not need_cut:
            break
        used = sorted(set([q for e in N.sel for q in e]))
        up = N.pts[used]
        U = len(used)
        DD = cdist(up, up)
        iu, iv = np.triu_indices(U, 1)
        okp = (DD[iu, iv] > 0.05) & (DD[iu, iv] <= REPAIR_MAX)
        iu, iv = iu[okp], iv[okp]
        uu = np.asarray(used)[iu]
        vv = np.asarray(used)[iv]
        uu, vv = np.minimum(uu, vv), np.maximum(uu, vv)
        keep_mask = np.array([(int(a), int(b)) not in N.sel for a, b in zip(uu, vv)], bool)
        uu, vv = uu[keep_mask], vv[keep_mask]
        cands = list(zip(uu.tolist(), vv.tolist()))
        if not cands:
            pass
            break
        m = len(cands)
        u = uu
        v = vv
        dlen = DD[iu[keep_mask], iv[keep_mask]]
        gain_det = np.zeros(m)
        mu = np.array([c_of.get(int(q), 0) for q in u])
        mv = np.array([c_of.get(int(q), 0) for q in v])
        if need_det:
            Aall = D[:, u].T
            Ball = D[:, v].T
            pu, pv = np.triu_indices(nP, 1)
            Dpp_f = Dpp[pu, pv]
            inv_f = invS[pu, pv]
            chunk = 500
            for s in range(0, m, chunk):
                t = min(m, s + chunk)
                Aj = Aall[s:t][:, pu]
                Ai = Aall[s:t][:, pv]
                Bj = Ball[s:t][:, pu]
                Bi = Ball[s:t][:, pv]
                d3 = dlen[s:t][:, None]
                new1 = Ai + d3 + Bj
                new2 = Bi + d3 + Aj
                new = np.minimum(Dpp_f[None], np.minimum(new1, new2))
                gain_det[s:t] = 2.0 * np.sum(np.maximum(Dpp_f[None] - new, 0.0) * inv_f[None], axis=1) / npairs
        gain_cut = np.zeros(m)
        if need_cut:
            gain_cut = Wt[mu, mv]
            gain_cut[mu == mv] = 0.0
        need_d = max(det - DETOUR, 1e-4) if need_det else 1.0
        need_c = max((cut - CUTOFF) * sum(N.elen[e] for e in N.sel), 1.0) if need_cut else 1.0
        prog = (gain_det / need_d if need_det else 0.0) + (gain_cut / need_c if need_cut else 0.0)
        score = prog / dlen
        best = int(np.argmax(score))
        if score[best] <= 1e-12:
            pass
            break
        e = N.add_cand(cands[best][0], cands[best][1])
        N.add_sel(e)
    D, Dpp, det, costly, cut, c_of, Wt = get_state()

    prune_pass()
    refine(2)
    prune_pass()
    shortcut_pass()
    prune_pass()


    # final local search: reattach non-peak leaves to the nearest point on another edge
    for rr in range(2):
        adjr = {i: set() for i in range(N.n)}
        for e in N.sel:
            adjr[e[0]].add(e[1]); adjr[e[1]].add(e[0])
        used_now = set([q for e in N.sel for q in e])
        free = [q for q in range(nP, N.n) if q not in used_now]
        moved_r = 0
        leaves = [w for w in range(nP, N.n) if len(adjr[w]) == 1]
        for w in leaves:
            if len(adjr[w]) != 1:
                continue
            u = next(iter(adjr[w]))
            e = (min(w, u), max(w, u))
            if e not in N.sel:
                continue
            wpt = N.pts[w].copy()
            cur_len = N.elen[e]
            if cur_len < 0.2:
                continue
            cand = []
            for f in list(N.sel):
                if f == e or f[0] == w or f[1] == w:
                    continue
                a, b = f
                pa, pb = N.pts[a], N.pts[b]
                vv = pb - pa
                L2 = float(vv @ vv)
                if L2 < 1e-12:
                    continue
                t = float((wpt - pa) @ vv) / L2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                sp = pa + t * vv
                d = float(math.dist(wpt, sp))
                if d < cur_len - 0.15:
                    cand.append((d, f, t, sp))
            if not cand or not free:
                continue
            cand.sort(key=lambda z: z[0])
            for d, f, t, sp in cand[:8]:
                a, b = f
                q = free[-1]
                N.remove_sel(e)
                N.remove_sel(f)
                new_edges = []
                q_old = N.pts[q].copy()
                if t < 0.02:
                    new_edges.append(N.add_cand(w, a))
                elif t > 0.98:
                    new_edges.append(N.add_cand(w, b))
                else:
                    N.pts[q] = sp.copy()
                    for aa, bb in ((a, q), (q, b), (w, q)):
                        new_edges.append(N.add_cand(aa, bb))
                old_sum = cur_len + N.elen.get(f, 0.0) if t >= 0.02 and t <= 0.98 else cur_len
                new_sum = sum(N.elen[ne] for ne in new_edges)
                for ne in new_edges:
                    N.add_sel(ne)
                ok = (N.covw / N.W >= COVER - 1e-9) and (new_sum < old_sum - 0.12)
                if ok:
                    Dt = N.dist_from_peaks(nP)
                    if Dt is not None and np.all(np.isfinite(Dt[:, :nP])):
                        det2, costly2, cut2, _, _, _ = analyze(N, nP, Dt[:, :nP], invS, npairs)
                        ok = det2 <= DETOUR + 1e-9 and cut2 <= CUTOFF + 1e-9
                    else:
                        ok = False
                if ok:
                    free.pop()
                    moved_r += 1
                    adjr[w] = set()
                    for ne in new_edges:
                        adjr[ne[0]].add(ne[1]); adjr[ne[1]].add(ne[0])
                    if t >= 0.02 and t <= 0.98:
                        adjr[a].discard(b); adjr[b].discard(a)
                    # optimize the moved leaf endpoint from its new parent
                    le = [ne for ne in new_edges if w in ne][0]
                    pn = le[0] if le[1] == w else le[1]
                    excl2 = [j for j in N.bags[le] if N.counts[j] == 1]
                    if excl2:
                        pp2 = N.pts[pn].copy()
                        wp2 = N.pts[w].copy()
                        cl2 = float(math.dist(wp2, pp2))
                        if cl2 > 0.1:
                            Pex2 = X[excl2, :2] - pp2
                            d02 = (wp2 - pp2) / cl2
                            a02 = math.atan2(d02[1], d02[0])
                            R22 = 0.985 ** 2
                            angs2 = a02 + np.linspace(-1.0, 1.0, 33)
                            dirs2 = np.stack([np.cos(angs2), np.sin(angs2)], axis=1)
                            proj2 = Pex2 @ dirs2.T
                            dx2 = Pex2[:, None, 0] - proj2 * dirs2[None, :, 0]
                            dy2 = Pex2[:, None, 1] - proj2 * dirs2[None, :, 1]
                            perp22 = dx2 * dx2 + dy2 * dy2
                            feas2 = np.all(perp22 <= R22, axis=0)
                            req2 = proj2 - np.sqrt(np.maximum(0.0, R22 - perp22))
                            rr2 = np.maximum(0.05, np.max(req2, axis=0))
                            cc2 = [(float(rr2[k]), dirs2[k]) for k in range(len(angs2)) if feas2[k]]
                            cc2.sort(key=lambda z: z[0])
                            if cc2 and cc2[0][0] < cl2 - 1e-3:
                                pt2 = pp2 + cc2[0][0] * cc2[0][1]
                                ob2 = N.bags[le]; ol2 = N.elen[le]
                                N.remove_sel(le)
                                N.pts[w] = pt2
                                N.elen[le] = float(math.dist(N.pts[le[0]], N.pts[le[1]]))
                                N.bags[le] = N.seg_bag(le[0], le[1])
                                N.add_sel(le)
                                ok2 = N.covw / N.W >= COVER - 1e-9
                                if ok2:
                                    Dt2 = N.dist_from_peaks(nP)
                                    if Dt2 is not None and np.all(np.isfinite(Dt2[:, :nP])):
                                        det3, costly3, cut3, _, _, _ = analyze(N, nP, Dt2[:, :nP], invS, npairs)
                                        ok2 = det3 <= DETOUR + 1e-9 and cut3 <= CUTOFF + 1e-9
                                if not ok2:
                                    N.remove_sel(le)
                                    N.pts[w] = wp2
                                    N.elen[le] = ol2
                                    N.bags[le] = ob2
                                    N.add_sel(le)
                    break
                for ne in new_edges:
                    N.remove_sel(ne)
                    N.elen.pop(ne, None)
                    N.bags.pop(ne, None)
                N.pts[q] = q_old
                N.add_sel(e)
                N.add_sel(f)
        if moved_r == 0:
            break

    D = N.dist_from_peaks(nP)
    Dpp = D[:, :nP]
    det, costly, cut, _, _, _ = analyze(N, nP, Dpp, invS, npairs)
    print("FINAL len %.1f det %.3f cut %.4f cov %.3f time %.1f" % (sum(N.elen[e] for e in N.sel), det, cut, N.covw / N.W, time.time() - t0))

    used = sorted(set(list(range(nP)) + [q for e in N.sel for q in e]))
    remap = {u: i for i, u in enumerate(used)}
    nodes = [pts[u].tolist() for u in used]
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
    city = json.load(open(sys.argv[1]))
    try:
        net = build(city["people"], city["peaks"])
        if not net["links"] or len(net["peaks"]) != len(city["peaks"]):
            raise ValueError("bad network")
    except Exception:
        net = fallback(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
