"""Write text in the user's digital handwriting (handwriting/handwrite.py glyphs) on a ruled sheet
that lies rotated: rulings run along Y (ruled_y.json: X = x0 + k*pitch + slope*(Y-yc)),
reading direction = -Y (towards the red margin at the front), page 'up' = +X.
"""
import json, os, sys
import numpy as np

HW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "handwriting")
sys.path.insert(0, HW)
import handwrite as H

R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ruled_y.json")))
MAGNETS = [(-14, 207, 13), (176, 196, 13), (-10, 64, 13), (177, 63, 13)]
X_MIN, X_MAX, Y_MIN, Y_MAX = -11.0, 181.0, 76.0, 206.0


def ruling_x(k, Y):
    return R["x0"] + k * R["pitch"] + R["slope"] * (Y - R["yc"]) + R["kslope"] * k * (Y - R["yc"])


def build(text, k_top=20, y_start=202.0, y_end=79.0, xh=2.7, seed=3, messy=0.6, link=0.85, flip=False):
    """flip=False: reading -Y, page up +X (lines go to lower k).  flip=True: reading +Y, up -X."""
    G, meta = H.load()
    line_u = R["pitch"] / xh * 100.0
    width = abs(y_start - y_end) / xh * 100.0
    strokes, _ = H.layout(text, G, meta, width=width, messy=messy, seed=seed, line=line_u, link=link)
    k = xh / 100.0
    lines = {}
    for s in strokes:
        u = s[:, 0] * k; v = s[:, 1] * k                      # mm; v down the page
        j = int(round((s[:, 1].min() + s[:, 1].max()) / 2 / line_u + 0.2))   # line index from the stroke middle
        vj = v - j * R["pitch"]                               # relative to the line's baseline
        if flip:
            Y = y_start + u
            X = ruling_x(k_top + j, Y) + vj
        else:
            Y = y_start - u
            X = ruling_x(k_top - j, Y) - vj
        lines.setdefault(j, []).append(np.stack([X, Y], 1))
    return [lines[j] for j in sorted(lines)]


def check(lines):
    bad = []
    for L in lines:
        for p in L:
            for x, y in p:
                if not (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX):
                    bad.append(("range", round(x, 1), round(y, 1)))
                for a, b, r in MAGNETS:
                    if (x - a) ** 2 + (y - b) ** 2 < r * r:
                        bad.append(("magnet", round(x, 1), round(y, 1)))
    return bad
