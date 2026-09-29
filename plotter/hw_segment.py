"""Digital handwriting, step 2: cut a transcribed cursive word into letters.

Cut candidates are columns where the skeleton is a single thin connection in the lower part of
the core zone (cursive ligatures run near the baseline) or empty. Dynamic programming picks
exactly len(text)-1 cuts so segment widths match per-letter width priors; the cut cost prefers
thin, low connections.
"""
import numpy as np, cv2
from skimage.morphology import skeletonize
import hw_extract as HX

P, BASE = HX.P, HX.BASE
# relative widths in his handwriting (o = 1.0); wide garland letters get more
WIDTH = {**{c: 1.0 for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"},
         "ш": 1.8, "щ": 1.9, "м": 1.5, "ж": 1.6, "ю": 1.5, "ы": 1.4, "т": 1.45, "и": 1.2, "й": 1.2,
         "л": 1.1, "н": 1.1, "п": 1.2, "ц": 1.25, "ф": 1.3, "е": 0.8, "ё": 0.8, "с": 0.8, "г": 0.85,
         "ь": 0.8, "о": 0.95, "з": 0.9, "э": 0.9, "р": 1.0,
         ",": 0.3, ".": 0.25, ":": 0.3, "(": 0.4, ")": 0.4, "-": 0.5, '"': 0.35, "?": 0.55, "!": 0.35, ";": 0.3}


def wprior(ch):
    if ch.isupper():
        return 1.35
    return WIDTH.get(ch, 1.0)


def cut_candidates(mask):
    sk = skeletonize(mask > 0)
    H, W = sk.shape
    core_top, core_bot = BASE - int(0.55 * P), BASE + int(0.12 * P)
    cost = np.full(W, np.inf)
    for x in range(W):
        ys = np.nonzero(sk[:, x])[0]
        if len(ys) == 0:
            cost[x] = 0.0
        elif len(ys) <= 2 and np.ptp(ys) <= 3:
            y = ys.mean()
            if core_top <= y <= core_bot:
                # lower = better (ligature near baseline)
                cost[x] = 0.3 + 1.2 * (BASE - y) / (0.55 * P)
    return sk, cost


def segment(mask, text, lam=0.6):
    """mask: word mask (strip rows, cropped columns). Returns cut x positions (len(text)-1)."""
    sk, cost = cut_candidates(mask)
    W = mask.shape[1]
    n = len(text)
    if n == 1:
        return [], sk
    pri = np.array([wprior(c) for c in text]); exp = pri / pri.sum() * W
    cand = [x for x in range(2, W - 2) if np.isfinite(cost[x])]
    # thin out consecutive candidates: keep local minima of cost within +-3 px
    cand = [x for x in cand if cost[x] <= min(cost[max(0, x - 3):x + 4])]
    cand = [0] + cand + [W]
    m = len(cand)
    INF = 1e18
    # D[j][i]: best cost having placed j segments ending at cand[i]
    D = np.full((n + 1, m), INF); B = np.zeros((n + 1, m), int)
    D[0][0] = 0
    for j in range(1, n + 1):
        for i in range(1, m):
            if j < n and i == m - 1:
                continue
            if j == n and i != m - 1:
                continue
            best = INF; bi = -1
            for k in range(i):
                if D[j - 1][k] >= INF:
                    continue
                w = cand[i] - cand[k]
                c = D[j - 1][k] + ((w - exp[j - 1]) / exp[j - 1]) ** 2
                if i != m - 1:
                    c += lam * cost[cand[i]]
                if c < best:
                    best, bi = c, k
            D[j][i] = best; B[j][i] = bi
    cuts = []; i = m - 1
    for j in range(n, 0, -1):
        i = B[j][i]
        if j > 1:
            cuts.append(cand[i])
    return sorted(cuts), sk


def preview(mask, cuts, text, scale=1.0):
    vis = np.full(mask.shape + (3,), 255, np.uint8)
    edges = [0] + list(cuts) + [mask.shape[1]]
    cols = [(160, 40, 0), (0, 120, 220)]
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        sub = mask[:, a:b] > 0
        vis[:, a:b][sub] = cols[i % 2]
    for x in cuts:
        cv2.line(vis, (x, 0), (x, vis.shape[0]), (0, 200, 0), 1)
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(vis); d = ImageDraw.Draw(im); f = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        if i < len(text):
            d.text(((a + b) / 2 - 5, 2), text[i], font=f, fill=(0, 0, 0))
    return np.array(im)
