"""Continuous 'human-like' strokes: one pen-down per connected part of a word.

The skeleton of rendered cursive text is a graph (junctions/endpoints = nodes, pixel chains =
edges). For each connected component we find an Euler trail: odd-degree nodes are paired by
shortest graph distance and those paths are duplicated (the pen retraces a short bit instead of
lifting), leaving the leftmost and rightmost odd nodes as start and end. The trail is then
smoothed (Gaussian along the path) and simplified, so the printer can move fast and evenly.
"""
import heapq, itertools
import numpy as np, cv2
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize
import glyphs as G

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _graph(sk):
    ys, xs = np.nonzero(sk)
    S = set(zip(ys.tolist(), xs.tolist()))
    nb = lambda p: [(p[0] + a, p[1] + b) for a, b in N8 if (p[0] + a, p[1] + b) in S]
    deg = {p: len(nb(p)) for p in S}
    nodes = {p for p in S if deg[p] != 2}
    edges = []                                  # (u, v, chain)
    used = set()
    ek = lambda a, b: (a, b) if a < b else (b, a)
    for n in nodes:
        for q in nb(n):
            if ek(n, q) in used:
                continue
            chain = [n, q]; used.add(ek(n, q)); prev, cur = n, q
            while cur not in nodes:
                nxt = [r for r in nb(cur) if r != prev and ek(cur, r) not in used]
                if not nxt:
                    break
                used.add(ek(cur, nxt[0])); prev, cur = cur, nxt[0]; chain.append(cur)
            if cur in nodes:
                edges.append((n, cur, chain))
    seen = {p for _, _, c in edges for p in c}
    for p in S:                                 # isolated loops (no nodes): make p a node
        if p in seen:
            continue
        chain = [p]; seen.add(p); prev, cur = None, p
        while True:
            nxt = [r for r in nb(cur) if r != prev and r not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]; seen.add(cur); chain.append(cur)
        chain.append(p); nodes.add(p); edges.append((p, p, chain))
    return nodes, edges


def _prune(nodes, edges, min_len):
    """Remove short spurs (edge to a degree-1 end from a junction)."""
    changed = True
    while changed:
        changed = False
        deg = {}
        for u, v, _ in edges:
            deg[u] = deg.get(u, 0) + 1; deg[v] = deg.get(v, 0) + 1
        keep = []
        for u, v, c in edges:
            spur = (deg[u] == 1 and deg[v] >= 3) or (deg[v] == 1 and deg[u] >= 3)
            if spur and len(c) < min_len:
                changed = True; continue
            keep.append((u, v, c))
        edges = keep
    return edges


def _components(edges):
    parent = {}
    def f(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for u, v, _ in edges:
        parent[f(u)] = f(v)
    comp = {}
    for i, (u, v, c) in enumerate(edges):
        comp.setdefault(f(u), []).append(i)
    return list(comp.values())


def _euler(edge_ids, edges):
    E = [edges[i] for i in edge_ids]
    adj = {}
    for k, (u, v, c) in enumerate(E):
        adj.setdefault(u, []).append((v, k, len(c))); adj.setdefault(v, []).append((u, k, len(c)))
    odd = [n for n in adj if len(adj[n]) % 2 == 1]
    def dijkstra(src):
        dist = {src: 0}; prev = {}; h = [(0, src)]
        while h:
            d, a = heapq.heappop(h)
            if d > dist[a]:
                continue
            for b, k, w in adj[a]:
                if d + w < dist.get(b, 1e18):
                    dist[b] = d + w; prev[b] = (a, k); heapq.heappush(h, (d + w, b))
        return dist, prev
    extra = []
    if len(odd) > 2:
        start = min(odd, key=lambda p: p[1]); end = max(odd, key=lambda p: p[1])
        rest = [n for n in odd if n not in (start, end)]
        info = {n: dijkstra(n) for n in rest}
        pairs = sorted(((info[a][0].get(b, 1e18), a, b) for a, b in itertools.combinations(rest, 2)))
        done = set()
        for d, a, b in pairs:
            if a in done or b in done:
                continue
            done |= {a, b}
            prev = info[a][1]; cur = b
            while cur != a:
                p, k = prev[cur]; extra.append(k); cur = p
    # multigraph with duplicates
    E2 = list(range(len(E))) + extra
    adj2 = {}
    for idx, k in enumerate(E2):
        u, v, c = E[k]
        adj2.setdefault(u, []).append((v, idx)); adj2.setdefault(v, []).append((u, idx))
    odd2 = [n for n in adj2 if len(adj2[n]) % 2 == 1]
    start = min(odd2, key=lambda p: p[1]) if odd2 else min(adj2, key=lambda p: p[1])
    usedE = [False] * len(E2); ptr = {n: 0 for n in adj2}
    stack = [(start, None)]; trail = []
    while stack:
        n, via = stack[-1]
        lst = adj2[n]
        while ptr[n] < len(lst) and usedE[lst[ptr[n]][1]]:
            ptr[n] += 1
        if ptr[n] == len(lst):
            trail.append((n, via)); stack.pop()
        else:
            m, idx = lst[ptr[n]]; usedE[idx] = True; stack.append((m, idx))
    trail.reverse()
    pts = [trail[0][0]]
    for (a, _), (b, idx) in zip(trail, trail[1:]):
        u, v, c = E[E2[idx]]
        seq = c if c[0] == a else c[::-1]
        pts.extend(seq[1:])
    return pts, len(extra)


def _smooth(pts, sigma=2.0, eps=0.6):
    a = np.array([[x, y] for y, x in pts], np.float32)
    if len(a) > 5:
        closed = np.hypot(*(a[0] - a[-1])) < 1.5
        h = int(3 * sigma); x = np.arange(-h, h + 1); ker = np.exp(-x ** 2 / (2 * sigma ** 2)); ker /= ker.sum()
        mode = "wrap" if closed else "edge"
        a = np.stack([np.convolve(np.pad(a[:, i], h, mode=mode), ker, "valid") for i in (0, 1)], 1).astype(np.float32)
    return cv2.approxPolyDP(a.reshape(-1, 1, 2), eps, False).reshape(-1, 2)


def line_script_continuous(text, x_cells=1.0):
    """Like glyphs.line_script but with continuous strokes. Returns (paths in cell units, width, stats)."""
    PX = G.PX
    f = G._font_for_height(G.FONTS["script"], x_cells * PX, "х")
    W = int(len(text) * 1.6 * PX + 2 * PX); H = int(5 * PX); ox, oy = PX, int(3.5 * PX)
    m = G._render(lambda d: d.text((ox, oy), text, font=f, fill=255, anchor="ls"), W, H)
    sk = skeletonize(m)
    nodes, edges = _graph(sk)
    edges = _prune(nodes, edges, min_len=0.10 * PX)
    comps = _components(edges)
    out = []; retr = 0
    for ids in comps:
        pts, nx = _euler(ids, edges); retr += nx
        c = _smooth(pts)
        out.append([((x - ox) / PX, (oy - y) / PX) for x, y in c])
    # dots (components too small for a skeleton edge)
    covered = np.zeros(m.shape, bool)
    for _, _, c in edges:
        for y, x in c:
            covered[y, x] = True
    n, lab, stt, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    for i in range(1, n):
        if not covered[lab == i].any():
            cx, cy = cen[i]; r = max(2, int(stt[i, cv2.CC_STAT_HEIGHT] * 0.25))
            out.append([((cx - ox) / PX, (oy - cy + r) / PX), ((cx - ox) / PX, (oy - cy - r) / PX)])
    out.sort(key=lambda pl: min(u for u, v in pl))
    width = max(u for pl in out for u, v in pl)
    return out, width, {"strokes": len(out), "retraced_edges": retr}
