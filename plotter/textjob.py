import json, math, numpy as np
import glyphs as G

g = json.load(open("grid2.json"))
t0 = math.radians(g["f0"]["theta"]); p0 = g["f0"]["pitch"]; h0 = g["f0"]["phase"]
t1 = math.radians(g["f1"]["theta"]); p1 = g["f1"]["pitch"]; h1 = g["f1"]["phase"]
# a = X cos t0 + Y sin t0 ; b = -X sin t1 + Y cos t1
Mab = np.array([[math.cos(t0), math.sin(t0)], [-math.sin(t1), math.cos(t1)]]); Minv = np.linalg.inv(Mab)


def cell2pen(n, m):
    """n: grid index along text (+X), m: grid index up (+Y); fractional allowed."""
    X, Y = Minv @ np.array([h0 + n * p0, h1 + m * p1])
    return float(X), float(Y)


def n_for_X(X): return math.ceil((X * math.cos(t0) - h0) / p0)
def m_for_Y(Y): return round((Y * math.cos(t1) - h1) / p1)


def build():
    n0 = n_for_X(23.0)
    L1, _ = G.line_print("ПРИВЕТ, МИР!")
    L2, _ = G.line_print("Привет, мир!")
    L3, w3 = G.line_script("Пишу прописью.")
    lines = [(L1, n0, m_for_Y(195)), (L2, n0, m_for_Y(175)), (L3, n0, m_for_Y(150))]
    paths = []
    for L, n, m in lines:
        for pl in L:
            paths.append([cell2pen(n + u, m + v) for u, v in pl])
    return paths, lines, w3
