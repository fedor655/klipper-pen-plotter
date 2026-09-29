"""Place mathjob.cubic_page() on the detected paper grid, page rotated 90 deg on a landscape sheet:
page 'up' = -X (page top at the left of the bed), page 'right' = +Y."""
import numpy as np
import mathjob as M
import textjob as TJ

MAGNETS = [(-16, 52.7, 13), (-12, 201.7, 13), (176, 52.3, 13), (174, 205, 13)]
X_MIN, X_MAX, Y_MIN, Y_MAX = -11.0, 178.0, 47.0, 206.0      # reach / sheet with margins


def build(X_top=-9.0, Y_left=70.0):
    P, info = M.cubic_page()
    n0 = TJ.n_for_X(X_top)                     # grid line index for page v=0
    m0 = TJ.m_for_Y(Y_left)                    # grid line index for page u=0
    pen = [[TJ.cell2pen(n0 - v, m0 + u) for u, v in pl] for pl in P]
    return pen, dict(n0=n0, m0=m0, **info)


def check(pen):
    bad = []
    for pl in pen:
        for x, y in pl:
            if not (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX):
                bad.append(("range", round(x, 1), round(y, 1)))
            for a, b, r in MAGNETS:
                if (x - a) ** 2 + (y - b) ** 2 < r * r:
                    bad.append(("magnet", round(x, 1), round(y, 1)))
    return bad


def by_lines(pen, groups):
    out, a = [], 0
    for b in groups:
        out.append(pen[a:b]); a = b
    return [g for g in out if g]
