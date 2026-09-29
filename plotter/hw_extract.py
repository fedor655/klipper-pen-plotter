"""Digital handwriting from notebook photos, step 1: rectified text-line strips.

Photos are phone shots of ruled notebook pages (perspective, curvature). We find the ruled lines
piecewise (vertical slabs -> profile peaks -> tracked polylines -> quadratic fit), then resample
every text line between two neighbouring ruled lines into a straight strip where
  the upper ruled line -> y = TOP, the baseline ruled line -> y = TOP + P   (P px per ruling).
Ink (dark blue/violet ballpoint) is separated from the light ruling and the pink margin in HSV.
"""
import numpy as np, cv2
from scipy.signal import find_peaks

P = 64          # output pixels per ruling pitch (8 mm -> 8 px/mm)
ABOVE = 0.75    # strip extends this many pitches above the upper ruled line (capitals, ascenders)
BELOW = 0.85    # and below the baseline (descenders)


def load(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def ink_mask(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); h, s, v = [c.astype(np.int16) for c in cv2.split(hsv)]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = cv2.GaussianBlur(g, (0, 0), 15) - g                  # darker than local paper
    blue = (h >= 100) & (h <= 150) & (s >= 55)
    return ((dark > 28) & blue).astype(np.uint8)


def ink_score(im):
    """Soft ink probability 0..1 (darkness x blueness), resampled before thresholding so thin
    strokes survive rectification."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); h, s_, v = [c.astype(np.float32) for c in cv2.split(hsv)]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = np.clip((cv2.GaussianBlur(g, (0, 0), 15) - g - 12) / 30, 0, 1)
    blue = np.clip((s_ - 35) / 45, 0, 1) * ((h >= 95) & (h <= 155))
    return dark * blue


def ruling_map(im):
    """Enhanced horizontal thin lines (the ruling): light-blue lines are dark in the red channel.
    Ink is masked out (dilated), then a horizontal opening keeps only long horizontal structures."""
    r = im[:, :, 2].astype(np.float32)
    d = np.clip(cv2.GaussianBlur(r, (0, 0), 8) - r, 0, None)
    ink = cv2.dilate(ink_mask(im), np.ones((5, 5), np.uint8))
    d[ink > 0] = 0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    return cv2.morphologyEx(d, cv2.MORPH_OPEN, k)


def _detections(R, slab=40, min_pitch=18):
    H, W = R.shape; det = []
    for x in range(slab // 2, W - slab // 2, slab // 2):
        prof = np.convolve(R[:, x - slab // 2:x + slab // 2].mean(1), np.ones(3) / 3, "same")
        pk, pr = find_peaks(prof, distance=min_pitch * 0.7, prominence=1.0)
        det += [(x, float(y), float(p)) for y, p in zip(pk, pr["prominences"])]
    return np.array(det)


def _design(x, k):
    return np.stack([np.ones_like(x), x, x ** 2, k, k * x, k * x ** 2, k ** 2], 1)


def find_rulings(im, min_pitch=18, max_pitch=70):
    """Fit the whole family of ruled lines  y = a(x) + k*p(x) + c*k^2  (a, p quadratic in x):
    handles tilt, bending and perspective; lines hidden under text are interpolated."""
    R = ruling_map(im)
    H, W = R.shape
    det = _detections(R, min_pitch=min_pitch)
    xs_u = np.unique(det[:, 0])
    # reference column: most detections with regular spacing
    best = None
    for x in xs_u:
        ys = np.sort(det[det[:, 0] == x, 1])
        if len(ys) < 6: continue
        d = np.diff(ys); d = d[(d >= min_pitch) & (d <= max_pitch)]
        if len(d) < 5: continue
        p = np.median(d); reg = np.mean(np.abs(d - p) < 0.15 * p) * len(d)
        if best is None or reg > best[0]:
            best = (reg, x, p, ys)
    _, xr, p0, ys = best
    xn = lambda x: (x - xr) / W                        # normalised x for conditioning
    y0 = ys[0]
    coef = np.array([y0, 0, 0, p0, 0, 0, 0], float)
    use_w = 0.15
    for it in range(12):
        sel = np.abs(det[:, 0] - xr) <= use_w * W
        x = xn(det[sel, 0]); y = det[sel, 1]
        a = coef[0] + coef[1] * x + coef[2] * x ** 2
        p = coef[3] + coef[4] * x + coef[5] * x ** 2
        k = np.round((y - a) / p)                      # ignoring k^2 for assignment start
        for _ in range(2):
            pred = _design(x, k) @ coef
            k = np.round(k + (y - pred) / p)
        pred = _design(x, k) @ coef
        ok = np.abs(y - pred) < 0.2 * p
        if ok.sum() > 10:
            A = _design(x[ok], k[ok]); coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        use_w = min(1.2, use_w + 0.12)
    # final assignment on all detections
    x = xn(det[:, 0]); y = det[:, 1]
    p = coef[3] + coef[4] * x + coef[5] * x ** 2
    k = np.round((y - (coef[0] + coef[1] * x + coef[2] * x ** 2)) / p)
    k = np.round(k + (y - _design(x, k) @ coef) / p)
    res = y - _design(x, k) @ coef
    ok = np.abs(res) < 0.2 * p
    kmin, kmax = int(k[ok].min()), int(k[ok].max())
    lines = []
    for kk in range(kmin, kmax + 1):
        def f(xx, kk=kk):
            xx = xn(np.atleast_1d(np.asarray(xx, float))); return _design(xx, np.full_like(xx, kk)) @ coef
        n_det = int(np.sum(ok & (k == kk)))
        lines.append((float(f(W / 2)[0]), f, n_det, kk))
    pitch = float(np.median(np.diff([l[0] for l in lines]))) if len(lines) > 1 else p0
    return lines, pitch, float(np.sqrt(np.mean(res[ok] ** 2)))


def strip(im, mask, upper, lower, x0, x1):
    """Resample the band between two ruled-line polynomials into a straight strip."""
    xs = np.arange(int(x0), int(x1))
    yu = upper[1](xs); yl = lower[1](xs)
    pitch_loc = np.median(yl - yu)
    Wout = int(len(xs) * P / pitch_loc)
    Hout = int((ABOVE + 1 + BELOW) * P)
    xo = np.linspace(0, len(xs) - 1, Wout)
    t = (np.arange(Hout) / P) - ABOVE                           # 0 = upper ruling, 1 = baseline
    X = np.interp(xo, np.arange(len(xs)), xs)
    YU = np.interp(xo, np.arange(len(xs)), yu); YL = np.interp(xo, np.arange(len(xs)), yl)
    mapx = np.tile(X, (Hout, 1)).astype(np.float32)
    mapy = (YU[None, :] + t[:, None] * (YL - YU)[None, :]).astype(np.float32)
    s_im = cv2.remap(im, mapx, mapy, cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    sc = cv2.remap(mask.astype(np.float32), mapx, mapy, cv2.INTER_CUBIC)
    sc = cv2.GaussianBlur(sc, (0, 0), 0.8)
    m = (sc > 0.22).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return s_im, m


def text_strips(im, x_range=None, min_ink=0.01):
    """All strips that contain ink: returns list of (index, strip_img, strip_mask, upper_line)."""
    mask = ink_score(im)
    lines, pitch, _ = find_rulings(im)
    H, W = mask.shape
    x0, x1 = x_range or (0, W)
    res = []
    for i in range(len(lines) - 1):
        up, lo = lines[i], lines[i + 1]
        if lo[0] - up[0] > pitch * 1.6:
            continue
        si, sm = strip(im, mask, up, lo, x0, x1)
        body = sm[int(ABOVE * P):int((ABOVE + 1) * P)]
        if body.mean() > min_ink:
            res.append((i, si, sm, up))
    return res, lines, pitch


BASE = int((ABOVE + 1) * P)      # baseline row inside a strip
TOPL = int(ABOVE * P)            # upper ruled line row


def row_ink(sm):
    """Keep the connected components that belong to this row: median ink height within the
    core zone (descenders of р/у/д keep most ink near the baseline), plus small marks above the
    core (breve of й, dots) that sit right above it."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(sm, 8)
    keep = np.zeros_like(sm)
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 6:
            continue
        ys = np.nonzero(lab == i)[0]; my = np.median(ys)
        core = BASE - 0.62 * P <= my <= BASE + 0.30 * P
        mark = area < 80 and BASE - 0.95 * P <= my <= BASE - 0.3 * P
        if core or mark:
            keep[lab == i] = 1
    return keep


def words(mask, gap=0.33):
    """Split a row mask into words by horizontal gaps > gap*P. Returns list of (x0, x1)."""
    cols = mask.any(0)
    xs = np.nonzero(cols)[0]
    if len(xs) == 0:
        return []
    out = []; start = xs[0]; prev = xs[0]
    for x in xs[1:]:
        if x - prev > gap * P:
            out.append((start, prev + 1)); start = x
        prev = x
    out.append((start, prev + 1))
    return [(a, b) for a, b in out if b - a > 0.15 * P]


def words_n(mask, n, min_gap=3):
    """Split a row into exactly n words using the n-1 widest empty-column gaps."""
    cols = mask.any(0); xs = np.nonzero(cols)[0]
    if len(xs) == 0:
        return []
    gaps = []                                   # (width, start, end) of empty runs inside the ink span
    prev = xs[0]
    for x in xs[1:]:
        if x - prev > min_gap:
            gaps.append((x - prev, prev + 1, x))
        prev = x
    if len(gaps) < n - 1:
        return None
    chosen = sorted(sorted(gaps, reverse=True)[:n - 1], key=lambda g: g[1])
    edges = [xs[0]] + [v for g in chosen for v in (g[1], g[2])] + [xs[-1] + 1]
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]


def words_dp(mask, tokens, min_gap=3, beta=0.35):
    """Split a row into len(tokens) words: cuts only in empty-column gaps; DP balances expected
    token widths (sum of letter width priors) against gap width (wider gap = more likely a space)."""
    import hw_segment as SG
    cols = mask.any(0); xs = np.nonzero(cols)[0]
    n = len(tokens)
    if len(xs) == 0:
        return None
    gaps = []; prev = xs[0]
    for x in xs[1:]:
        if x - prev > min_gap:
            gaps.append((prev + 1, x))
        prev = x
    if len(gaps) < n - 1:
        return None
    x0, x1 = xs[0], xs[-1] + 1
    pri = np.array([sum(SG.wprior(c) for c in t) for t in tokens], float)
    ink_w = (x1 - x0) - sum(b - a for a, b in gaps) * 0.5
    exp = pri / pri.sum() * ink_w
    gw = np.array([b - a for a, b in gaps], float); gmax = gw.max()
    m = len(gaps); INF = 1e18
    # state: token j ends at gap i (i = m means end of line)
    D = np.full((n + 1, m + 1), INF); B = np.full((n + 1, m + 1), -1)
    starts = [x0] + [b for a, b in gaps]; ends = [a for a, b in gaps] + [x1]
    D[0, 0] = 0      # token 1 starts at starts[0]
    # index s = start boundary index (0..m), token covers starts[s] .. ends[e], e >= s
    D = {}
    D[(0, 0)] = (0.0, None)
    for j in range(n):
        nxt = {}
        for (jj, s), (c, bp) in D.items():
            if jj != j:
                continue
            for e in range(s, m + 1):
                if j < n - 1 and e == m:
                    break
                if j == n - 1 and e != m:
                    continue
                w = ends[e] - starts[s]
                cc = c + ((w - exp[j]) / exp[j]) ** 2
                if e < m:
                    cc -= beta * np.log1p(gw[e] / gmax * 5)
                key = (j + 1, e + 1)
                if key not in nxt or cc < nxt[key][0]:
                    nxt[key] = (cc, (jj, s, e))
        D.update(nxt)
    end = D.get((n, m + 1))
    if end is None:
        return None
    segs = []; key = (n, m + 1)
    while key != (0, 0):
        c, (jj, s, e) = D[key]
        segs.append((starts[s], ends[e])); key = (jj, s)
    return segs[::-1]
