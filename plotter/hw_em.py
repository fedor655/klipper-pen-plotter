"""Template-refined letter segmentation (hard EM).

E-step: re-cut every transcribed word with DP whose segment cost = appearance distance to the
current template of that letter + width prior + cut cost.  M-step: templates = mean descriptor of
all segments assigned to the letter.  Descriptor: the segment's ink in a fixed vertical window
around the baseline, resized to 12x20 and blurred (position-normalised, width-normalised).
"""
import numpy as np, cv2
import hw_segment as SG, hw_extract as HX

P, BASE = HX.P, HX.BASE
TOP, BOT = BASE - int(0.9 * P), BASE + int(0.45 * P)
DW, DH = 12, 20


def desc(mask, a, b):
    c = mask[TOP:BOT, a:b].astype(np.float32)
    if c.shape[1] < 2 or c.sum() == 0:
        return None
    d = cv2.resize(c, (DW, DH), interpolation=cv2.INTER_AREA)
    d = cv2.GaussianBlur(d, (0, 0), 0.8).ravel()
    n = np.linalg.norm(d)
    return d / n if n > 0 else None


def seg_dp(mask, text, T, lam=0.6, mu=1.5):
    sk, cost = SG.cut_candidates(mask)
    W = mask.shape[1]; n = len(text)
    if n == 1:
        return []
    pri = np.array([SG.wprior(c) for c in text]); exp = pri / pri.sum() * W
    cand = [x for x in range(2, W - 2) if np.isfinite(cost[x])]
    cand = [x for x in cand if cost[x] <= min(cost[max(0, x - 3):x + 4])]
    cand = [0] + cand + [W]; m = len(cand)
    cache = {}
    def app(j, k, i):
        ch = text[j]
        if ch not in T:
            return 0.0
        key = (k, i)
        if key not in cache:
            cache[key] = desc(mask, cand[k], cand[i])
        d = cache[key]
        return 1.0 if d is None else 1.0 - float(d @ T[ch])
    INF = 1e18
    D = np.full((n + 1, m), INF); B = np.zeros((n + 1, m), int); D[0][0] = 0
    for j in range(1, n + 1):
        for i in range(1, m):
            if (j < n and i == m - 1) or (j == n and i != m - 1):
                continue
            best, bi = INF, -1
            for k in range(i):
                if D[j - 1][k] >= INF:
                    continue
                w = cand[i] - cand[k]
                if w < 0.25 * exp[j - 1] or w > 3 * exp[j - 1]:
                    continue
                c = D[j - 1][k] + ((w - exp[j - 1]) / exp[j - 1]) ** 2 + mu * app(j - 1, k, i)
                if i != m - 1:
                    c += lam * cost[cand[i]]
                if c < best:
                    best, bi = c, k
            D[j][i] = best; B[j][i] = bi
    if D[n][m - 1] >= INF:
        return SG.segment(mask, text)[0]
    cuts = []; i = m - 1
    for j in range(n, 0, -1):
        i = B[j][i]
        if j > 1:
            cuts.append(cand[i])
    return sorted(cuts)


def fit(words, labels, iters=3, min_samples=3, log=print):
    T = {}
    cuts = {k: SG.segment(words[k], t)[0] for k, t in labels.items()}
    for it in range(iters + 1):
        acc = {}
        for k, t in labels.items():
            m = words[k]; e = [0] + list(cuts[k]) + [m.shape[1]]
            for i, ch in enumerate(t):
                if not ch.isalpha():
                    continue
                d = desc(m, e[i], e[i + 1])
                if d is not None:
                    acc.setdefault(ch, []).append(d)
        T = {}
        spread = []
        for ch, ds in acc.items():
            if len(ds) >= min_samples:
                mu_ = np.mean(ds, 0); T[ch] = mu_ / np.linalg.norm(mu_)
                spread.append(np.mean([1 - d @ T[ch] for d in ds]))
        log(f"iter {it}: templates {len(T)}, mean within-letter distance {np.mean(spread):.3f}")
        if it == iters:
            break
        cuts = {k: seg_dp(words[k], t, T) for k, t in labels.items()}
    return T, cuts
