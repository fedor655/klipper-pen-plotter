"""Large word renders with a pixel ruler + current cuts, for manual cut correction."""
import os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import hw_extract as HX

F = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
FB = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)


def render(key, m, text, cuts, scale=2):
    c = m[HX.TOPL - 20:HX.BASE + 40]
    H, W = c.shape
    v = np.full((H, W, 3), 255, np.uint8); v[c > 0] = (140, 50, 0)
    v = cv2.resize(v, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
    im = Image.new("RGB", (W * scale + 10, H * scale + 44), "white"); im.paste(Image.fromarray(v), (5, 22))
    d = ImageDraw.Draw(im)
    for x in range(0, W + 1, 10):
        X = 5 + x * scale
        d.line([(X, 18), (X, 22 + (8 if x % 50 else 16))], fill=(120, 120, 120))
        if x % 50 == 0:
            d.text((X + 2, 2), str(x), font=F, fill=(90, 90, 90))
    yb = 22 + (HX.BASE - (HX.TOPL - 20)) * scale
    d.line([(5, yb), (5 + W * scale, yb)], fill=(180, 180, 255))
    e = [0] + list(cuts) + [W]
    for x in cuts:
        d.line([(5 + x * scale, 22), (5 + x * scale, 22 + H * scale)], fill=(0, 190, 0), width=2)
    for i, (a, b) in enumerate(zip(e, e[1:])):
        if i < len(text):
            d.text((5 + (a + b) / 2 * scale - 5, H * scale + 24), text[i], font=FB, fill=(200, 0, 0))
    d.text((W * scale - 60, 2), key, font=F, fill=(200, 0, 0))
    return np.array(im)


def stack(imgs, fn, width=1400):
    rows = []
    for a in imgs:
        if a.shape[1] > width:
            a = a[:, :width]
        rows.append(cv2.copyMakeBorder(a, 2, 2, 0, width - a.shape[1], cv2.BORDER_CONSTANT, value=(220, 220, 220)))
    cv2.imwrite(fn, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
