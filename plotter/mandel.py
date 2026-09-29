"""Mandelbrot set as pen paths: iso-contours of the smooth escape-time + set boundary."""
import numpy as np, cv2
from skimage.measure import find_contours

RE = (-2.15, 0.65)
IM = (-1.12, 1.12)


def smooth_escape(nx, ny, maxit=200):
    re = np.linspace(*RE, nx); im = np.linspace(*IM, ny)
    c = re[None, :] + 1j * im[:, None]
    z = np.zeros_like(c); mu = np.full(c.shape, float(maxit)); alive = np.ones(c.shape, bool)
    for n in range(maxit):
        z[alive] = z[alive] ** 2 + c[alive]
        esc = alive & (np.abs(z) > 4.0)
        mu[esc] = n + 1 - np.log(np.log(np.abs(z[esc]))) / np.log(2)
        alive &= ~esc
    return mu


def paths(box, res=0.12, levels=(2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 28, 40),
          simplify=0.08, min_len=1.2):
    """box=(X0,X1,Y0,Y1) in pen mm. Real axis -> +X, imaginary -> +Y."""
    X0, X1, Y0, Y1 = box
    sx = (X1 - X0) / (RE[1] - RE[0]); sy = (Y1 - Y0) / (IM[1] - IM[0]); s = min(sx, sy)
    w = (RE[1] - RE[0]) * s; h = (IM[1] - IM[0]) * s
    ox = X0 + ((X1 - X0) - w) / 2; oy = Y0 + ((Y1 - Y0) - h) / 2
    nx, ny = int(w / res), int(h / res)
    mu = smooth_escape(nx, ny)
    out = []
    for lv in levels:
        for cnt in find_contours(mu, lv):
            pts = np.array([[ox + c[1] * res, oy + c[0] * res] for c in cnt], np.float32)
            pts = cv2.approxPolyDP(pts.reshape(-1, 1, 2), simplify, False).reshape(-1, 2)
            L = np.sum(np.hypot(*np.diff(pts, axis=0).T)) if len(pts) > 1 else 0
            if L >= min_len:
                out.append([tuple(map(float, p)) for p in pts])
    return order(out)


def order(ps):
    """Greedy nearest-neighbour ordering with reversal to cut travel."""
    rest = list(ps); res = []; cur = (0.0, 0.0)
    while rest:
        best = None
        for i, p in enumerate(rest):
            for rev in (False, True):
                a = p[-1] if rev else p[0]
                d = (a[0] - cur[0]) ** 2 + (a[1] - cur[1]) ** 2
                if best is None or d < best[0]:
                    best = (d, i, rev)
        _, i, rev = best
        p = rest.pop(i); p = p[::-1] if rev else p
        res.append(p); cur = p[-1]
    return res


def preview(ps, box, fn, k=8):
    X0, X1, Y0, Y1 = box
    im = np.full((int((Y1 - Y0) * k), int((X1 - X0) * k), 3), 255, np.uint8)
    for p in ps:
        pts = np.array([[(x - X0) * k, (Y1 - y) * k] for x, y in p], np.int32)
        cv2.polylines(im, [pts], False, (90, 40, 0), 1, cv2.LINE_AA)
    cv2.imwrite(fn, im)


def paths_vertical(box, keepout=(), res=0.1, levels=(2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 25, 32),
                   simplify=0.07, min_len=1.2):
    """Full-sheet variant: real axis along -Y (the c=-2 spike points to +Y), imaginary along X.
    keepout: list of (X, Y, R) circles (magnets) that paths are clipped around."""
    X0, X1, Y0, Y1 = box
    s = min((Y1 - Y0) / (RE[1] - RE[0]), (X1 - X0) / (IM[1] - IM[0]))
    h = (RE[1] - RE[0]) * s; w = (IM[1] - IM[0]) * s
    xc, yc = (X0 + X1) / 2, (Y0 + Y1) / 2
    nx, ny = int(h / res), int(w / res)          # grid cols follow the real axis
    mu = smooth_escape(nx, ny)
    re_c, im_c = (RE[0] + RE[1]) / 2, (IM[0] + IM[1]) / 2
    def to_pen(row, col):
        re = RE[0] + col / (nx - 1) * (RE[1] - RE[0]); im = IM[0] + row / (ny - 1) * (IM[1] - IM[0])
        return xc + (im - im_c) * s, yc - (re - re_c) * s
    def ok(p):
        return X0 <= p[0] <= X1 and Y0 <= p[1] <= Y1 and all((p[0] - a) ** 2 + (p[1] - b) ** 2 > r * r for a, b, r in keepout)
    out = []
    for lv in levels:
        for cnt in find_contours(mu, lv):
            pts = np.array([to_pen(r, c) for r, c in cnt], np.float32)
            pts = cv2.approxPolyDP(pts.reshape(-1, 1, 2), simplify, False).reshape(-1, 2)
            seg = []
            for p in pts:                       # split where the path leaves the safe region
                if ok(p):
                    seg.append(tuple(map(float, p)))
                else:
                    if len(seg) > 1: out.append(seg)
                    seg = []
            if len(seg) > 1: out.append(seg)
    out = [p for p in out if np.sum(np.hypot(*np.diff(np.array(p), axis=0).T)) >= min_len]
    return order(out)
