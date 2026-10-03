"""Map the biology table pages onto the detected grid of the current sheet (rotated page:
page right = +Y, page down = +X) and check magnets/reach."""
import json, math, numpy as np
import handjob as HJ, tablejob as TJ, biol_table as B

import os
g = json.load(open(os.environ.get("GRIDJSON", "grid13.json")))
t0 = math.radians(g["f0"]["theta"]); p0 = g["f0"]["pitch"]; h0 = g["f0"]["phase"]
t1 = math.radians(g["f1"]["theta"]); p1 = g["f1"]["pitch"]; h1 = g["f1"]["phase"]
Minv = np.linalg.inv(np.array([[math.cos(t0), math.sin(t0)], [-math.sin(t1), math.cos(t1)]]))
MAGNETS = [(-14, 207.5, 13), (171, 206, 13), (-12, 60, 13), (171, 59, 13)]
X_MIN, X_MAX, Y_MIN, Y_MAX = -11.0, 178.0, 72.0, 206.0
COLS, XH = [1, 6, 8, 8], 1.8


def n_of_X(X):
    return round((X - h0) / p0)


def m_of_Y(Y):
    return round((Y - h1) / p1)


def to_pen(paths, n0, m0, sign=1):
    """sign=+1: page down=+X, right=+Y; sign=-1: page down=-X, right=-Y (arrow to -X)."""
    out = []
    for p in paths:
        n = n0 + sign * p[:, 1] / TJ.CELL; m = m0 + sign * p[:, 0] / TJ.CELL
        A = np.stack([h0 + n * p0, h1 + m * p1])
        out.append((Minv @ A).T.astype(np.float32))
    return out


def check(paths):
    bad = []
    for p in paths:
        for x, y in p:
            if not (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX):
                bad.append(("range", round(float(x), 1), round(float(y), 1)))
            for a, b, r in MAGNETS:
                if (x - a) ** 2 + (y - b) ** 2 < r * r:
                    bad.append(("magnet", round(float(x), 1), round(float(y), 1)))
    return bad


def pages():
    p1, h1_, _ = TJ.table([B.HEADER] + B.ROWS[:2], COLS, xh=XH, title=B.TITLE)
    p2, h2_, _ = TJ.table([B.HEADER] + B.ROWS[2:], COLS, xh=XH)
    return [(p1, h1_), (p2, h2_)]
