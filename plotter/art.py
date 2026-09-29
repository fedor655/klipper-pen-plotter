"""Artwork in pen coordinates. Text runs along +X, 'up' is +Y (read from printer front)."""
import math

H = 16.0
LET = {
    "П": [[(0, 0), (0, 16), (10, 16), (10, 0)]],
    "Р": [[(0, 0), (0, 16), (7, 16), (9.3, 15), (10, 12.5), (9.3, 9.5), (7, 8.2), (0, 8.2)]],
    "И": [[(0, 16), (0, 0), (10, 16), (10, 0)]],
    "В": [[(0, 8.5), (6, 8.5), (8.3, 9.5), (9, 12.3), (8.3, 15), (6, 16), (0, 16), (0, 0),
           (7, 0), (9.4, 1.1), (10, 4.2), (9.4, 7.3), (7, 8.5), (6, 8.5)]],
    "Е": [[(10, 16), (0, 16), (0, 0), (10, 0)], [(0, 8.2), (7.5, 8.2)]],
    "Т": [[(0, 16), (10, 16)], [(5, 16), (5, 0)]],
    "!": [[(2, 16), (2, 5)], [(2, 1.2), (2, 0)]],
}
WID = {"!": 4}


def text(s, x0, y0, scale=1.0, gap=4.0):
    paths = []
    x = x0
    for ch in s:
        for pl in LET[ch]:
            paths.append([(x + a * scale, y0 + b * scale) for a, b in pl])
        x += (WID.get(ch, 10) + gap) * scale
    return paths


def circle(cx, cy, r, n=48, a0=0.0, a1=360.0):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def small_caps_claude(x0, y0, h=8.0, w=5.5, gap=3.0):
    """C L A U D E as simple strokes."""
    P = []
    def S(pts, k):
        return [(x0 + k * (w + gap) + a * w, y0 + b * h) for a, b in pts]
    # C: arc opening to the right
    c = [(0.5 + 0.5 * math.cos(math.radians(t)), 0.5 + 0.5 * math.sin(math.radians(t)))
         for t in range(45, 316, 15)]
    P.append(S(c, 0))
    P.append(S([(0, 1), (0, 0), (1, 0)], 1))                       # L
    P.append(S([(0, 0), (0.5, 1), (1, 0)], 2)); P.append(S([(0.22, 0.42), (0.78, 0.42)], 2))  # A
    u = [(0, 1), (0, 0.35)] + [(0.5 + 0.5 * math.cos(math.radians(t)), 0.35 + 0.35 * math.sin(math.radians(t)))
                               for t in range(180, 361, 20)] + [(1, 1)]
    P.append(S(u, 3))                                              # U
    d = [(0, 0), (0, 1), (0.4, 1)] + [(0.4 + 0.6 * math.cos(math.radians(t)), 0.5 + 0.5 * math.sin(math.radians(t)))
                                      for t in range(90, -91, -20)] + [(0, 0)]
    P.append(S(d, 4))                                              # D
    P.append(S([(1, 1), (0, 1), (0, 0), (1, 0)], 5)); P.append(S([(0, 0.5), (0.75, 0.5)], 5))  # E
    return P


def artwork():
    P = []
    P += text("ПРИВЕТ!", 29.5, 188)
    # ground
    P.append([(24, 105), (122, 105)])
    # house
    P.append([(40, 105), (40, 140), (80, 140), (80, 105)])
    P.append([(36, 138), (60, 162), (84, 138)])
    P.append([(55, 105), (55, 123), (65, 123), (65, 105)])
    P.append([(44, 126), (52, 126), (52, 134), (44, 134), (44, 126)])
    P.append([(48, 126), (48, 134)]); P.append([(44, 130), (52, 130)])
    # chimney
    P.append([(70, 152), (70, 159), (75, 159), (75, 147)])
    # sun
    P.append(circle(106, 160, 8))
    for k in range(8):
        a = math.radians(22.5 + 45 * k)
        P.append([(106 + 11 * math.cos(a), 160 + 11 * math.sin(a)), (106 + 16 * math.cos(a), 160 + 16 * math.sin(a))])
    # signature
    P += small_caps_claude(72, 84)
    return P


def preview(paths, fn="art_preview.png"):
    import cv2, numpy as np
    k = 4
    im = np.full((int(140 * k), int(120 * k), 3), 255, np.uint8)
    def T(x, y):  # viewer from the front: x right, y up
        return int((x - 15) * k), int((215 - y) * k)
    cv2.rectangle(im, T(20, 210), T(128, 75), (200, 200, 255), 1)
    for pl in paths:
        for a, b in zip(pl, pl[1:]):
            cv2.line(im, T(*a), T(*b), (80, 40, 0), 2, cv2.LINE_AA)
    cv2.imwrite(fn, im)


if __name__ == "__main__":
    P = artwork()
    xs = [p[0] for pl in P for p in pl]; ys = [p[1] for pl in P for p in pl]
    print("X", min(xs), max(xs), "Y", min(ys), max(ys), "paths", len(P))
    preview(P)
