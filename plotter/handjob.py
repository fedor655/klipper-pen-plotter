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


# ---------- full-width lines with per-line limits and Russian hyphenation ----------
VOW = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


def hyph_points(w):
    """Allowed break positions i (w[:i] + '-' / w[i:]): each part has a vowel and >= 2 letters,
    й/ь/ъ stay with the previous letter, never before/after punctuation."""
    letters = [c.isalpha() for c in w]
    pts = []
    for i in range(2, len(w) - 1):
        a, b = w[:i], w[i:]
        if not (letters[i - 1] and letters[i]):
            continue
        if w[i] in "йьъЙЬЪ" or (i + 1 < len(w) and w[i + 1] in "ьъ") or sum(c.isalpha() for c in b) < 2:
            continue
        if not any(c in VOW for c in a) or not any(c in VOW for c in b):
            continue
        # break after a vowel, or between two identical consonants (рас-сказ)
        if w[i - 1] in VOW or (w[i - 1] == w[i] and w[i] not in VOW):
            pts.append(i)
    return pts


def render_line(text, seed, xh=2.7, messy=0.6, link=0.85):
    G, meta = H.load()
    line_u = R["pitch"] / xh * 100.0
    strokes, _ = H.layout(text, G, meta, width=None, messy=messy, seed=seed, line=line_u, link=link)
    k = xh / 100.0
    return [np.stack([s[:, 0] * k, s[:, 1] * k], 1) for s in strokes]


def width_mm(strokes):
    return float(max(p[:, 0].max() for p in strokes)) if strokes else 0.0


def place(strokes, kline, y0, flip=False):
    out = []
    for s in strokes:
        u, v = s[:, 0], s[:, 1]
        if flip:
            Y = y0 + u; X = ruling_x(kline, Y) + v
        else:
            Y = y0 - u; X = ruling_x(kline, Y) - v
        out.append(np.stack([X, Y], 1))
    return out


def start_limit(kline, y_hi, clear=13.5, up=6.5, down=3.5):
    """Largest start Y (<= y_hi) so the line's band [baseline-down, baseline+up] in X keeps clear of magnets."""
    for y in np.arange(y_hi, y_hi - 40, -0.5):
        xb = ruling_x(kline, y)
        ok = True
        for a, b, r in MAGNETS:
            if b < y - 40:          # magnets near the end of the line: handled by check()
                continue
            dx = 0.0 if xb - down <= a <= xb + up else min(abs(a - (xb - down)), abs(a - (xb + up)))
            # the whole line lies at Y <= y, so the nearest Y distance is max(0, b - y)
            dy = max(0.0, b - y)
            if dx * dx + dy * dy < clear * clear:
                ok = False; break
        if ok:
            return float(y)
    return y_hi - 40


def fill_lines(text, k_first, y_hi, y_end, max_lines, first_line_start=None, seed=11, indent_mm=10.0):
    """Greedy full-width line filling (flip=False: reading -Y, lines to lower k).
    Returns [(k, y_start, line_text, strokes_mm)]."""
    paras = [p for p in text.split("\n") if p.strip()]
    out = []; k = k_first; s = seed
    for pi, par in enumerate(paras):
        words = par.strip().split()
        first = par.startswith(" ")
        while words:
            if len(out) >= max_lines:
                return out, words, paras[pi + 1:]
            y0 = first_line_start if (first_line_start is not None and not out) else start_limit(k, y_hi)
            ind = indent_mm if first else 0.0
            avail = (y0 - ind) - y_end
            cur = []
            while words:
                trial = " ".join(cur + [words[0]])
                if width_mm(render_line(trial, s)) <= avail:
                    cur.append(words.pop(0)); continue
                w = words[0]; best = None
                for i in hyph_points(w):
                    t2 = " ".join(cur + [w[:i] + "-"])
                    if width_mm(render_line(t2, s)) <= avail:
                        best = i
                if best:
                    cur.append(w[:best] + "-"); words[0] = w[best:]
                break
            if not cur:            # a single word longer than the line: force it
                cur.append(words.pop(0))
            txt = " ".join(cur)
            strokes = render_line(txt, s)
            if ind:
                strokes = [p + np.float32([ind, 0]) for p in strokes]
            out.append((k, y0, txt, place(strokes, k, y0)))
            k -= 1; s += 1; first = False
    return out, [], []


def end_limit_flip(kline, y_hi, clear=13.5, up=6.5, down=3.5):
    """flip=True (reading +Y, page up = -X): largest line END Y keeping the band
    [baseline-up, baseline+down] clear of magnets near the end of the line."""
    for y in np.arange(y_hi, y_hi - 40, -0.5):
        xb = ruling_x(kline, y)
        ok = True
        for a, b, r in MAGNETS:
            if b < y - 40:
                continue
            dx = 0.0 if xb - up <= a <= xb + down else min(abs(a - (xb - up)), abs(a - (xb + down)))
            dy = max(0.0, b - y)
            if dx * dx + dy * dy < clear * clear:
                ok = False; break
        if ok:
            return float(y)
    return y_hi - 40


def fill_lines_flip(text, k_first, y_start, y_hi, max_lines, seed=11, indent_mm=10.0):
    """Full-width lines for flip=True pages: start at the margin (y_start), lines go to higher k."""
    paras = [p for p in text.split("\n") if p.strip()]
    out = []; k = k_first; s = seed
    for pi, par in enumerate(paras):
        words = par.strip().split()
        first = par.startswith(" ")
        while words:
            if len(out) >= max_lines:
                return out, words, paras[pi + 1:]
            ye = end_limit_flip(k, y_hi)
            ind = indent_mm if first else 0.0
            avail = ye - y_start - ind
            cur = []
            while words:
                trial = " ".join(cur + [words[0]])
                if width_mm(render_line(trial, s)) <= avail:
                    cur.append(words.pop(0)); continue
                w = words[0]; best = None
                for i in hyph_points(w):
                    if width_mm(render_line(" ".join(cur + [w[:i] + "-"]), s)) <= avail:
                        best = i
                if best:
                    cur.append(w[:best] + "-"); words[0] = w[best:]
                break
            if not cur:
                cur.append(words.pop(0))
            txt = " ".join(cur)
            st = render_line(txt, s)
            if ind:
                st = [p + np.float32([ind, 0]) for p in st]
            out.append((k, y_start, txt, place(st, k, y_start, flip=True)))
            k += 1; s += 1; first = False
    return out, [], []
