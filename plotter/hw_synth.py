"""Digital handwriting prototype (stage 2-lite): compose new words from the user's own letter
samples cut out of notebook photos, joined by smooth ligatures.

Samples live in strip coordinates (baseline at hw_extract.BASE, P px per ruling), so vertical
alignment is shared. Joins: from the right-most ink point of the previous letter near the cut
to the left-most ink point of the next one (lower core zone), drawn as a smooth curve.
"""
import os, pickle, random
import numpy as np, cv2
from skimage.morphology import skeletonize
import hw_extract as HX, hw_segment as SG, hw_labels as HL, hw_words as HW, strokes as ST

P, BASE = HX.P, HX.BASE


def build_library(words):
    lib = {}
    for k, t in HL.LABELS.items():
        if k not in words:
            continue
        m = words[k]
        cuts = HL.CUTS.get(k) or SG.segment(m, t)[0]
        e = [0] + list(cuts) + [m.shape[1]]
        for i, ch in enumerate(t):
            seg = m[:, e[i]:e[i + 1]].copy()
            if seg.sum() < 20 or not ch.isalpha():
                continue
            lib.setdefault(ch, []).append(dict(src=k, mask=seg, first=i == 0, last=i == len(t) - 1))
    return lib


def _end_point(mask, side):
    """Ink point near the left/right edge in the lower core zone (where ligatures run)."""
    zone = mask[BASE - int(0.6 * P):BASE + int(0.15 * P)]
    ys, xs = np.nonzero(zone)
    if len(xs) == 0:
        ys, xs = np.nonzero(mask); off = 0
    else:
        off = BASE - int(0.6 * P)
    i = np.argmin(xs) if side == "L" else np.argmax(xs)
    return xs[i], ys[i] + off


def compose(text, lib, rng=None, gap=0.08, lig=True):
    rng = rng or random.Random()
    H = HX.strip.__defaults__ and None
    parts, x = [], 0
    height = int((HX.ABOVE + 1 + HX.BELOW) * P)
    canvas = np.zeros((height, 40 + int(len(text) * 1.6 * P)), np.uint8)
    prev_end = None
    for ch in text:
        if ch == " ":
            x += int(0.55 * P); prev_end = None; continue
        cands = lib.get(ch) or lib.get(ch.lower())
        if not cands:
            x += int(0.5 * P); prev_end = None; continue
        s = rng.choice(cands)["mask"]
        w = s.shape[1]
        if x + w + 5 > canvas.shape[1]:
            canvas = np.pad(canvas, ((0, 0), (0, w + 50)))
        canvas[:, x:x + w] |= s
        lx, ly = _end_point(s, "L")
        if lig and prev_end is not None:
            (px, py), (qx, qy) = prev_end, (x + lx, ly)
            # smooth ligature: quadratic curve dipping slightly toward the baseline
            mx, my = (px + qx) / 2, max(py, qy) + 0.08 * P
            pts = [((1 - t) ** 2 * px + 2 * (1 - t) * t * mx + t ** 2 * qx,
                    (1 - t) ** 2 * py + 2 * (1 - t) * t * my + t ** 2 * qy) for t in np.linspace(0, 1, 12)]
            cv2.polylines(canvas, [np.int32(pts)], False, 1, 3)
        rx, ry = _end_point(s, "R")
        prev_end = (x + rx, ry)
        x += w + int(gap * P)
    cols = np.nonzero(canvas.any(0))[0]
    return canvas[:, :cols.max() + 3] if len(cols) else canvas


def to_paths(canvas):
    """Canvas mask -> continuous strokes (px coords of the canvas)."""
    sk = skeletonize(cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0)
    nodes, edges = ST._graph(sk)
    edges = ST._prune(nodes, edges, min_len=0.06 * P)
    out = []
    for ids in ST._components(edges):
        pts, _ = ST._euler(ids, edges)
        c = ST._smooth(pts, sigma=1.5, eps=0.6)
        if len(c) > 1:
            out.append(c)
    out.sort(key=lambda p: p[:, 0].min())
    return out
