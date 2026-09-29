"""Digital handwriting from full-resolution photos of GRID (squared) notebook pages.

The horizontal grid lines give the page geometry (fitted as one family y = F(x, k), k continuous).
The whole page is resampled into rectified coordinates (x', k*Q), text lines are found from the
ink profile, and every text line becomes a strip in the same geometry as hw_extract strips:
baseline at hw_extract.BASE and P = 64 px per TWO cells (so strips from ruled and grid pages
are interchangeable).
"""
import os, numpy as np, cv2
from PIL import Image, ImageOps
from scipy.signal import find_peaks
import hw_extract as HX

SRC_HR = r"C:\Users\semin\OneDrive\Рабочий стол\множество фото без сжатия"
SCALE = 0.5          # work at half resolution (1536x2040): cell ~45 px
Q = HX.P / 2         # rectified px per cell (32) -> P = 64 per two cells


def load_hr(idx):
    fs = sorted(os.listdir(SRC_HR))
    im = ImageOps.exif_transpose(Image.open(os.path.join(SRC_HR, fs[idx]))).convert("RGB")
    im = im.resize((int(im.width * SCALE), int(im.height * SCALE)), Image.LANCZOS)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), fs[idx]


def family(im):
    """Fit the horizontal-line family; returns F(x, k) -> y and the k range."""
    R = HX.ruling_map(im)
    det = HX._detections(R, min_pitch=25)
    lines, pitch, rms = HX.find_rulings(im, min_pitch=25, max_pitch=80)
    # recover coefficients by least squares on the per-line callables (sampled)
    xs = np.linspace(0, im.shape[1] - 1, 40)
    ks = np.array([l[3] for l in lines], float)
    Y = np.array([l[1](xs) for l in lines])
    W = im.shape[1]
    def F(x, k):
        x = np.asarray(x, float); k = np.asarray(k, float)
        # interpolate/extrapolate between fitted integer lines along k (linear in k per x)
        k0 = np.clip(np.floor(k), ks.min(), ks.max() - 1).astype(int)
        i0 = (k0 - ks.min()).astype(int)
        y0 = np.array([np.interp(xx, xs, Y[i]) for xx, i in zip(np.ravel(x), np.ravel(i0))]).reshape(np.shape(x))
        y1 = np.array([np.interp(xx, xs, Y[i + 1]) for xx, i in zip(np.ravel(x), np.ravel(i0))]).reshape(np.shape(x))
        return y0 + (k - k0) * (y1 - y0)
    return F, (ks.min(), ks.max()), pitch, rms, lines


def rectify(im):
    """Whole-page remap: output row r <-> k = kmin + r/Q, column c <-> x = c * pitch/Q."""
    F, (kmin, kmax), pitch, rms, lines = family(im)
    H, W = im.shape[:2]
    Wout = int(W * Q / pitch); Hout = int((kmax - kmin) * Q)
    xs_out = np.arange(Wout) * pitch / Q
    ks = kmin + np.arange(Hout) / Q
    # evaluate F on a coarse grid and interpolate (speed)
    xg = np.linspace(0, W - 1, 64); kg = np.linspace(kmin, kmax, max(8, int(kmax - kmin) + 1))
    Yg = np.array([[F(x, k) for x in xg] for k in kg])
    mapy = np.array([[0.0]])
    from scipy.interpolate import RectBivariateSpline
    sp = RectBivariateSpline(kg, xg, Yg, kx=1, ky=3)
    mapy = sp(ks, xs_out).astype(np.float32)
    mapx = np.tile(xs_out.astype(np.float32), (Hout, 1))
    rim = cv2.remap(im, mapx, mapy, cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    sc = cv2.remap(HX.ink_score(im), mapx, mapy, cv2.INTER_CUBIC)
    return rim, sc, dict(kmin=kmin, kmax=kmax, pitch=pitch, rms=rms, n_lines=len(lines))


def text_lines(sc, x_range=None, min_gap=1.25):
    """Text lines from the ink profile: centre = profile peak, baseline = first row below the
    peak where the (core) ink density drops under 35% of the peak (not snapped to the grid:
    the writer's line spacing is ~1.7 cells)."""
    ink = (cv2.GaussianBlur(sc, (0, 0), 1.0) > 0.25).astype(np.uint8)
    if x_range:
        ink[:, :x_range[0]] = 0; ink[:, x_range[1]:] = 0
    prof = ink.sum(1).astype(float)
    prof = np.convolve(prof, np.ones(int(Q // 3)) / (Q // 3), "same")
    pk, _ = find_peaks(prof, distance=int(min_gap * Q), prominence=prof.max() * 0.1)
    bases = []
    for p in pk:
        lim = min(len(prof) - 1, p + int(1.2 * Q))
        b = next((y for y in range(p, lim) if prof[y] < 0.35 * prof[p]), lim)
        bases.append(int(b))
    return bases, ink


def strips(sc, bases, x_range=None):
    """Cut strips with the hw_extract geometry: BASE row = baseline, height = (ABOVE+1+BELOW)*P."""
    out = []
    Hs = int((HX.ABOVE + 1 + HX.BELOW) * HX.P)
    for b in bases:
        top = b - HX.BASE
        s = np.zeros((Hs, sc.shape[1]), np.float32)
        y0, y1 = max(0, top), min(sc.shape[0], top + Hs)
        s[y0 - top:y1 - top] = sc[y0:y1]
        if x_range:
            s[:, :x_range[0]] = 0; s[:, x_range[1]:] = 0
        m = (cv2.GaussianBlur(s, (0, 0), 0.8) > 0.22).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        out.append(m)
    return out


def line_masks(sc, bases, x_range=None, xh=None):
    """Assign every ink component of the rectified page to a text line: by the amount of ink in
    each line's core zone [base - x-height, base]; components spanning two lines' cores (a
    descender touching the next line's ascender) are split at the emptiest row between them.
    Returns a list of page-size masks, one per line."""
    xh = xh or int(Q)
    m = (cv2.GaussianBlur(sc, (0, 0), 0.8) > 0.22).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if x_range:
        m[:, :x_range[0]] = 0; m[:, x_range[1]:] = 0
    n, lab = cv2.connectedComponents(m, connectivity=8)
    out = [np.zeros_like(m) for _ in bases]
    ys, xs = np.nonzero(lab)
    labs = lab[ys, xs]
    order = np.argsort(labs); ys, xs, labs = ys[order], xs[order], labs[order]
    splits = np.searchsorted(labs, np.arange(1, n + 1))
    for c in range(1, n):
        yy = ys[splits[c - 1]:splits[c]]; xx = xs[splits[c - 1]:splits[c]]
        if len(yy) < 4:
            continue
        core = np.array([np.sum((yy > b - xh) & (yy <= b)) for b in bases])
        if core.sum() == 0:
            # marks outside any core: nearest line whose core lies just below
            my = np.median(yy)
            d = [(b - xh) - my if (b - xh) >= my else 1e9 for b in bases]
            i = int(np.argmin(d))
            if d[i] < 1.2 * xh:
                out[i][yy, xx] = 1
            continue
        top2 = np.argsort(core)[::-1][:2]
        if len(top2) == 2 and core[top2[1]] > 0.25 * core[top2[0]] and abs(top2[0] - top2[1]) == 1:
            i, j = sorted(top2)
            lo, hi = bases[i], bases[j] - xh           # gap between line i baseline and line j core
            if hi > lo:
                rows = np.arange(lo, hi + 1)
                cnt = np.array([np.sum(yy == r) for r in rows])
                cut = rows[int(np.argmin(cnt))]
            else:
                cut = (bases[i] + bases[j] - xh) // 2
            up = yy <= cut
            out[i][yy[up], xx[up]] = 1; out[j][yy[~up], xx[~up]] = 1
        else:
            out[int(top2[0])][yy, xx] = 1
    return out


def strip_from_mask(pm, b):
    Hs = int((HX.ABOVE + 1 + HX.BELOW) * HX.P)
    top = b - HX.BASE
    s = np.zeros((Hs, pm.shape[1]), np.uint8)
    y0, y1 = max(0, top), min(pm.shape[0], top + Hs)
    s[y0 - top:y1 - top] = pm[y0:y1]
    return s
