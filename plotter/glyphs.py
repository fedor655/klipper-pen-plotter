"""Single-line text from TTF fonts via skeletonization. Units: cells (1 cell = grid square).
Output polylines in cell coords: u along text (right), v up; baseline v=0."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize

PX = 120  # pixels per cell for rendering
FONTS = {"print": "C:/Windows/Fonts/segoeuil.ttf", "script": "C:/Windows/Fonts/segoesc.ttf"}


def _font_for_height(path, target_px, probe):
    """Font size so that glyph `probe` (no overshoot-free) has height target_px."""
    lo, hi = 10, 2000
    for _ in range(30):
        mid = (lo + hi) / 2
        f = ImageFont.truetype(path, int(mid))
        b = f.getbbox(probe, anchor="ls")
        h = -b[1]
        if h < target_px:
            lo = mid
        else:
            hi = mid
    return ImageFont.truetype(path, int(lo))


def _render(draw_fn, W, H):
    im = Image.new("L", (W, H), 0)
    draw_fn(ImageDraw.Draw(im))
    return np.array(im) > 128


def _trace(sk, min_spur=0.08 * PX):
    ys, xs = np.nonzero(sk)
    S = set(zip(ys.tolist(), xs.tolist()))
    N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    nb = lambda p: [(p[0] + a, p[1] + b) for a, b in N8 if (p[0] + a, p[1] + b) in S]
    deg = {p: len(nb(p)) for p in S}
    nodes = {p for p in S if deg[p] != 2}
    used = set(); paths = []
    def ek(a, b): return (a, b) if a < b else (b, a)
    for n in nodes:
        for q in nb(n):
            if ek(n, q) in used:
                continue
            path = [n, q]; used.add(ek(n, q)); prev, cur = n, q
            while cur not in nodes:
                nxt = [r for r in nb(cur) if r != prev and ek(cur, r) not in used]
                if not nxt:
                    break
                used.add(ek(cur, nxt[0])); prev, cur = cur, nxt[0]; path.append(cur)
            paths.append(path)
    seen = {p for pa in paths for p in pa}
    for p in S:  # pure cycles
        if p in seen:
            continue
        path = [p]; seen.add(p); prev, cur = None, p
        while True:
            nxt = [r for r in nb(cur) if r != prev and r not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]; seen.add(cur); path.append(cur)
        path.append(p); paths.append(path)
    # prune short spurs (one end is a degree-1 endpoint)
    out = []
    for pa in paths:
        L = sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pa, pa[1:]))
        spur = deg.get(pa[0]) == 1 or deg.get(pa[-1]) == 1
        other_end_junction = deg.get(pa[0], 2) >= 3 or deg.get(pa[-1], 2) >= 3
        if spur and other_end_junction and L < min_spur:
            continue
        if L < 2:
            continue
        out.append(pa)
    return out


def _merge(paths, tol=3.0):
    """Greedily join polylines whose endpoints touch, to reduce pen lifts."""
    paths = [list(p) for p in paths]
    changed = True
    while changed:
        changed = False
        for i in range(len(paths)):
            for j in range(len(paths)):
                if i == j or not paths[i] or not paths[j]:
                    continue
                a, b = paths[i], paths[j]
                for ra in (False, True):
                    for rb in (False, True):
                        A = a[::-1] if ra else a; B = b[::-1] if rb else b
                        if np.hypot(A[-1][0] - B[0][0], A[-1][1] - B[0][1]) <= tol:
                            paths[i] = A + B[1:]; paths[j] = []; changed = True
                            break
                    if changed: break
                if changed: break
            if changed: break
        paths = [p for p in paths if p]
    return paths


def _add_dots(mask, paths):
    """Components too small to trace (dots) -> tiny vertical dash."""
    covered = np.zeros(mask.shape, bool)
    for pa in paths:
        for y, x in pa:
            covered[y, x] = True
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for i in range(1, n):
        if not covered[lab == i].any():
            cx, cy = cent[i]; r = max(2, int(stats[i, cv2.CC_STAT_HEIGHT] * 0.25))
            paths.append([(int(cy) - r, int(cx)), (int(cy) + r, int(cx))])
    return paths


def _to_cells(paths, ox, oy, eps=0.6):
    res = []
    for pa in paths:
        c = np.array([[x, y] for y, x in pa], np.float32).reshape(-1, 1, 2)
        c = cv2.approxPolyDP(c, eps, False).reshape(-1, 2)
        res.append([((x - ox) / PX, (oy - y) / PX) for x, y in c])
    return res


def glyph_cells(ch, style="print", cap_cells=2.0, x_cells=1.0, width_cells=None):
    """One character rendered alone; returns polylines in cell coords, centered at u=0.5."""
    path = FONTS[style]
    upper = ch.isupper() or not ch.isalpha()
    probe = "Н" if upper else "х"
    target = (cap_cells if upper else x_cells) * PX
    f = _font_for_height(path, target, probe)
    W, H = int(4 * PX), int(5 * PX); ox, oy = PX, int(3.5 * PX)
    m = _render(lambda d: d.text((ox, oy), ch, font=f, fill=255, anchor="ls"), W, H)
    sk = skeletonize(m)
    P = _to_cells(_add_dots(m, _merge(_trace(sk))), ox, oy)
    if not P:
        return []
    us = [u for pl in P for u, v in pl]; u0, u1 = min(us), max(us)
    w = u1 - u0
    sx = 1.0
    if width_cells and w > width_cells:
        sx = width_cells / w
    cu = (u0 + u1) / 2
    return [[(0.5 + (u - cu) * sx, v) for u, v in pl] for pl in P]


def line_print(text, cap_cells=2.0, x_cells=1.0, wmax=0.8):
    out = []; u = 0
    for ch in text:
        if ch != " ":
            wm = wmax if ch.isalpha() else 0.5
            for pl in glyph_cells(ch, "print", cap_cells, x_cells, wm):
                out.append([(u + a, b) for a, b in pl])
        u += 1
    return out, u


def line_script(text, x_cells=1.0):
    path = FONTS["script"]
    f = _font_for_height(path, x_cells * PX, "х")
    W = int(len(text) * 1.6 * PX + 2 * PX); H = int(5 * PX); ox, oy = PX, int(3.5 * PX)
    m = _render(lambda d: d.text((ox, oy), text, font=f, fill=255, anchor="ls"), W, H)
    P = _to_cells(_add_dots(m, _merge(_trace(skeletonize(m)))), ox, oy)
    us = [u for pl in P for u, v in pl]
    return P, max(us)


def preview(lines, fn, cells_w=26, cells_h=12):
    k = 30
    im = np.full((cells_h * k, cells_w * k, 3), 255, np.uint8)
    for i in range(cells_w + 1):
        cv2.line(im, (i * k, 0), (i * k, cells_h * k), (235, 200, 170), 1)
    for j in range(cells_h + 1):
        cv2.line(im, (0, j * k), (cells_w * k, j * k), (235, 200, 170), 1)
    for (paths, u0, v0) in lines:
        for pl in paths:
            pts = np.array([[(u0 + a) * k, (cells_h - (v0 + b)) * k] for a, b in pl], np.int32)
            cv2.polylines(im, [pts], False, (90, 40, 0), 2, cv2.LINE_AA)
    cv2.imwrite(fn, im)
