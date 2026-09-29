"""Handwritten math on a squared (grid) sheet: cubic equation solution + graph.

Everything is built in CELL units (u right, v up, 1 = one grid cell); textjob.cell2pen maps it
onto the detected paper grid (grid2.json) when the sheet is on the bed.
Text uses continuous cursive strokes (strokes.py); '^c' makes a superscript, '_c' a subscript.
"""
import re, math
import numpy as np
import glyphs as G
import strokes

XH = 0.7          # x-height of handwriting, cells (3.5 mm)
_font = None


def _adv(txt):
    global _font
    if _font is None:
        _font = G._font_for_height(G.FONTS["script"], G.PX, "х")
    return _font.getlength(txt) / G.PX       # advance in x-height units


def _chunk(txt, scale, du, dv):
    """Render a text chunk; returns (paths in x-height units shifted by du/dv, advance)."""
    if not txt.strip():
        return [], _adv(txt) * scale
    P, _, _ = strokes.line_script_continuous(txt)
    return [[(du + u * scale, dv + v * scale) for u, v in pl] for pl in P], _adv(txt) * scale


def math_line(s, xh=XH):
    """Returns (paths in cells, width in cells). Baseline at v=0."""
    out = []; u = 0.0
    for m in re.finditer(r"\^(\S)|_(\S)|([^\^_]+)", s):
        if m.group(1):
            P, a = _chunk(m.group(1), 0.62, u, 0.85)
        elif m.group(2):
            P, a = _chunk(m.group(2), 0.62, u, -0.35)
        else:
            P, a = _chunk(m.group(3), 1.0, u, 0.0)
        out += P; u += a
    return [[(a * xh, b * xh) for a, b in pl] for pl in out], u * xh


def small_text(s, u0, v0, h=0.5):
    """Short label (numbers, axis names) with x-height h cells; (u0,v0) = left baseline."""
    P, w = math_line(s, xh=h)
    return [[(u0 + a, v0 + b) for a, b in pl] for pl in P], w


def circle(cu, cv, r, n=16):
    return [(cu + r * math.cos(2 * math.pi * i / n), cv + r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]


def graph(o_u, o_v, f, xr=(-2, 4), yr=(-4, 4), unit=2.0, roots=(), label_x=(-1, 1, 2, 3), label_y=(-2, 2)):
    """Axes with arrows + ticks + labels + curve. (o_u, o_v) = origin in cells."""
    P = []
    X = lambda x: o_u + x * unit; Y = lambda y: o_v + y * unit
    x0, x1 = xr; y0, y1 = yr
    P.append([(X(x0) - 0.5, o_v), (X(x1) + 1.0, o_v)])                      # x axis
    P.append([(X(x1) + 0.6, o_v + 0.25), (X(x1) + 1.0, o_v), (X(x1) + 0.6, o_v - 0.25)])
    P.append([(o_u, Y(y0) - 0.5), (o_u, Y(y1) + 1.0)])                      # y axis
    P.append([(o_u - 0.25, Y(y1) + 0.6), (o_u, Y(y1) + 1.0), (o_u + 0.25, Y(y1) + 0.6)])
    for x in range(math.ceil(x0), math.floor(x1) + 1):
        if x:
            P.append([(X(x), o_v - 0.2), (X(x), o_v + 0.2)])
    for y in range(math.ceil(y0), math.floor(y1) + 1):
        if y:
            P.append([(o_u - 0.2, Y(y)), (o_u + 0.2, Y(y))])
    for x in label_x:
        t, w = small_text(str(x).replace("-", "–"), 0, 0)
        P += [[(a + X(x) - w / 2, b + o_v - 0.9) for a, b in pl] for pl in t]
    for y in label_y:
        t, w = small_text(str(y).replace("-", "–"), 0, 0)
        P += [[(a + o_u - w - 0.35, b + Y(y) - 0.2) for a, b in pl] for pl in t]
    t, _ = small_text("x", X(x1) + 0.6, o_v - 0.9); P += t
    t, _ = small_text("y", o_u + 0.4, Y(y1) + 0.6); P += t
    t, _ = small_text("0", o_u - 0.7, o_v - 0.9); P += t
    # curve, clipped to the y range (+-0.3 unit)
    seg = []
    for x in np.linspace(x0, x1, 400):
        y = f(x)
        if y0 - 0.3 <= y <= y1 + 0.3:
            seg.append((X(x), Y(y)))
        else:
            if len(seg) > 1: P.append(seg)
            seg = []
    if len(seg) > 1: P.append(seg)
    for r in roots:
        P.append(circle(X(r), o_v, 0.18))
    return P


def cubic_page():
    """Content in cells, top-left of the text block at (0, 0), v negative downwards."""
    f = lambda x: x ** 3 - 3 * x ** 2 - x + 3
    L = [
        "Решить уравнение:",
        "x^3 – 3x^2 – x + 3 = 0",
        "Группируем:",
        "x^2(x – 3) – (x – 3) = 0",
        "(x – 3)(x^2 – 1) = 0",
        "(x – 3)(x – 1)(x + 1) = 0",
        "x_1 = –1,  x_2 = 1,  x_3 = 3",
        "y' = 3x^2 – 6x – 1 = 0",
        "x_m_a_x ≈ –0,15;  x_m_i_n ≈ 2,15",
        "Ответ:  –1;  1;  3.",
    ]
    P = []; widths = []; groups = []
    v = -1.0
    for s in L:
        lp, w = math_line(s)
        P += [[(a, b + v) for a, b in pl] for pl in lp]; widths.append(w)
        groups.append(len(P))
        v -= 2.0
    # graph below the text: y from -4..4 with unit 2 cells -> 16 cells + arrows/labels
    top = v + 0.5
    cap, _ = math_line("График:  y = x^3 – 3x^2 – x + 3")
    P += [[(a, b + v) for a, b in pl] for pl in cap]
    groups.append(len(P))
    o_v = v - 1.5 - 3.3 * 2.0 - 1.0
    P += graph(o_u=6.0, o_v=o_v, f=f, yr=(-3.3, 3.3), roots=(-1, 1, 3))
    groups.append(len(P))
    return P, dict(widths=widths, bottom=o_v - 3.3 * 2.0 - 1.5, groups=groups)


def preview(P, fn, cells_w=34, cells_top=1, cells_bottom=-40, k=16):
    import cv2
    H = (cells_top - cells_bottom) * k; W = cells_w * k
    im = np.full((H, W, 3), 255, np.uint8)
    for i in range(cells_w + 1):
        cv2.line(im, (i * k, 0), (i * k, H), (235, 205, 170), 1)
    for j in range(cells_top - cells_bottom + 1):
        cv2.line(im, (0, j * k), (W, j * k), (235, 205, 170), 1)
    T = lambda u, v: (int(round((u + 1) * k)), int(round((cells_top - v) * k)))
    for pl in P:
        cv2.polylines(im, [np.array([T(u, v) for u, v in pl], np.int32)], False, (120, 40, 0), 1, cv2.LINE_AA)
    cv2.imwrite(fn, im)
