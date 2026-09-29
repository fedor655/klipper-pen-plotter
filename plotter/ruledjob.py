"""Cursive text on a ruled (lined) sheet, optionally upside-down.

Sheet frame (from ruled.json / sheet_frame.json):
    s = X cos(th) + Y sin(th)     along the ruled lines (physically to the right)
    t = -X sin(th) + Y cos(th)    across the lines (physically away from the viewer)
    ruled line k:  t = phase + k * pitch
Upside-down writing (UPSIDE=True): reading direction = -s, reading "up" = -t.
The line starts just past the margin line and word-wraps at the reach limit of the pen
(X >= X_MIN) and the sheet edge.
"""
import json, math
import numpy as np
import glyphs as G

R = json.load(open("ruled.json")); F = json.load(open("sheet_frame.json"))
TH = math.radians(R["theta"]); PITCH = R["pitch"]; PHASE = R["phase"]
X_MIN, Y_MAX = -10.0, 216.0          # pen reach (with safety)
MAGNETS = [(2, 50, 14), (148, 85, 14)]


def st2pen(s, t):
    return s * math.cos(TH) - t * math.sin(TH), s * math.sin(TH) + t * math.cos(TH)


def pen2st(X, Y):
    return X * math.cos(TH) + Y * math.sin(TH), -X * math.sin(TH) + Y * math.cos(TH)


def line_t(k):
    return PHASE + k * PITCH


def s_limit(t, s_edge):
    """smallest s usable on a line at t (reading end when upside-down)."""
    s_reach = (X_MIN + t * math.sin(TH)) / math.cos(TH)
    return max(s_reach, s_edge)


def ok(X, Y):
    return X >= X_MIN - 0.5 and Y <= Y_MAX + 0.5 and all((X - a) ** 2 + (Y - b) ** 2 > r * r for a, b, r in MAGNETS)


def layout(paragraphs, k0, xh=3.0, indent=10.0, gap_after_margin=4.0, s_edge=12.0, max_lines=14):
    """Returns (paths in pen coords, per-line info). Upside-down: text starts at the margin."""
    s0 = F["margin_s"] - gap_after_margin
    out, info = [], []
    k = k0
    cache = {}
    def width(txt):
        if txt not in cache:
            cache[txt] = G.line_script(txt)
        return cache[txt][1] * xh
    for par in paragraphs:
        words = par.split(); first = True
        while words:
            t = line_t(k)
            avail = s0 - s_limit(t, s_edge) - (indent if first else 0)
            n = 1
            while n < len(words) and width(" ".join(words[:n + 1])) <= avail:
                n += 1
            txt = " ".join(words[:n]); words = words[n:]
            P, w = cache.get(txt) or G.line_script(txt)
            u_off = indent if first else 0
            for pl in P:
                pts = [st2pen(s0 - (u_off + u * xh), t - v * xh) for u, v in pl]
                out.append(pts)
            info.append(dict(k=k, t=t, text=txt, width=w * xh, avail=avail))
            k += 1; first = False
            if len(info) >= max_lines:
                return out, info
    return out, info


def layout_upright(paragraphs, k_first, s_start, xh=2.7, indent=10.0, gap_before_margin=3.0,
                   max_lines=17, renderer=None, magnets=None):
    """Normal reading orientation: reading direction +s, 'up' +t. Starts at ruled line k_first
    (top of the reachable page) and goes down the page (k decreasing).
    renderer(text) -> (paths in x-height units, width); default = continuous strokes."""
    import strokes
    renderer = renderer or (lambda txt: strokes.line_script_continuous(txt)[:2])
    s_end = F["margin_s"] - gap_before_margin
    out, info, cache = [], [], {}
    def rend(txt):
        if txt not in cache:
            cache[txt] = renderer(txt)
        return cache[txt]
    k = k_first
    for par in paragraphs:
        words = par.split(); first = True
        while words:
            t = line_t(k)
            u0 = indent if first else 0.0
            avail = s_end - s_start - u0
            n = 1
            while n < len(words) and rend(" ".join(words[:n + 1]))[1] * xh <= avail:
                n += 1
            txt = " ".join(words[:n]); words = words[n:]
            P, w = rend(txt)
            line = [[st2pen(s_start + u0 + u * xh, t + v * xh) for u, v in pl] for pl in P]
            out.append(line)
            info.append(dict(k=k, t=t, text=txt, width=w * xh, avail=avail, strokes=len(P)))
            k -= 1; first = False
            if len(info) >= max_lines:
                return out, info
    return out, info
