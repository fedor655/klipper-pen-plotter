"""Word crops with ids (p<page>r<row>w<word>) for manual transcription + contact sheets."""
import os, pickle, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import hw_extract as HX

SRC = r"C:\Users\semin\OneDrive\Рабочий стол\множество фотографий моих тетрадей"
OUT = os.path.join(os.environ.get("TEMP", "."), "klipper-pen-plotter", "hw")
os.makedirs(OUT, exist_ok=True)


def page_words(page, x_range=None, rows=None):
    im = HX.load(os.path.join(SRC, f"photo_{page}_2026-09-29_22-31-49.jpg"))
    res, _, _ = HX.text_strips(im, x_range=x_range)
    out = {}
    r = 0
    for i, si, sm, up in res:
        m = HX.row_ink(sm); ws = HX.words(m)
        if not ws:
            continue
        if rows is None or r in rows:
            for w, (a, b) in enumerate(ws):
                out[f"p{page}r{r}w{w}"] = m[:, max(0, a - 3):b + 3].copy()
        r += 1
    return out


def sheet(words, fn, cols=4, scale=0.9):
    f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)
    tiles = []
    for k, m in words.items():
        c = m[HX.TOPL - 25:HX.BASE + 45]
        vis = np.full(c.shape + (3,), 255, np.uint8); vis[c > 0] = (120, 40, 0)
        cv2.line(vis, (0, HX.BASE - HX.TOPL + 25), (vis.shape[1], HX.BASE - HX.TOPL + 25), (210, 210, 255), 1)
        im = Image.fromarray(vis); ImageDraw.Draw(im).text((2, 0), k, font=f, fill=(220, 0, 0))
        tiles.append(np.array(im))
    w = 520
    tiles = [cv2.resize(t, (min(w, t.shape[1]), t.shape[0])) if t.shape[1] > w else
             cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    rows = []
    for i in range(0, len(tiles), cols):
        rr = tiles[i:i + cols]
        rr += [np.full_like(tiles[0], 255)] * (cols - len(rr))
        rows.append(np.hstack([cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(200, 200, 200)) for t in rr]))
    img = np.vstack(rows)
    cv2.imwrite(fn, cv2.resize(img, None, fx=scale, fy=scale))


def label_sheet(words, labels, keys, fn, cols=5):
    f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 20)
    tiles = []
    for k in keys:
        m = words[k]; c = m[HX.TOPL - 25:HX.BASE + 45]
        vis = np.full(c.shape + (3,), 255, np.uint8); vis[c > 0] = (120, 40, 0)
        im = Image.fromarray(vis); ImageDraw.Draw(im).text((2, 0), labels[k], font=f, fill=(220, 0, 0))
        t = np.array(im); w = 360
        t = t[:, :w] if t.shape[1] > w else cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(200, 200, 200)))
    rows = []
    for i in range(0, len(tiles), cols):
        rr = tiles[i:i + cols]; rr += [np.full_like(tiles[0], 255)] * (cols - len(rr)); rows.append(np.hstack(rr))
    cv2.imwrite(fn, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
