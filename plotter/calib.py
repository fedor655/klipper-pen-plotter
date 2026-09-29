"""Camera -> pen calibration from pen-drawn crosses.

Draw small crosses at known pen coords (marks.json), photograph each cross at several
image positions from survey height Z and fit an affine map
    pen - head = [u, v, 1] @ C        (C: 3x2, saved to calib.json)
Achieved: ~0.1-0.2 mm rms, 0.34 mm max (edge distortion of the 75 deg lens).
"""
import json, numpy as np, cv2
import pp, cam


def ink(im):
    """Darkness map of pen ink; the blue channel suppresses the light-blue paper grid."""
    b = im[:, :, 0].astype(np.float32)
    bg = cv2.GaussianBlur(b, (0, 0), 6)
    return cv2.GaussianBlur(np.clip(bg - b, 0, 255), (0, 0), 1.5)


def cross_tpl(s):
    L = int(round(3.5 * s)); n = 2 * L + 9
    t = np.zeros((n, n), np.float32); c = n // 2
    cv2.line(t, (c - L, c), (c + L, c), 1, 2); cv2.line(t, (c, c - L), (c, c + L), 1, 2)
    return cv2.GaussianBlur(t, (0, 0), 1.2)


def detect(d, u, v, tpl, R=45):
    """Template-match the cross near predicted pixel (u,v); sub-pixel peak."""
    h = tpl.shape[0] // 2
    u0, v0 = int(round(u)) - R - h, int(round(v)) - R - h
    win = d[v0:v0 + 2 * (R + h) + 1, u0:u0 + 2 * (R + h) + 1]
    r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (i, j) = cv2.minMaxLoc(r)
    def sub(a, b, c): return 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    di = sub(r[j, i - 1], r[j, i], r[j, i + 1]) if 0 < i < r.shape[1] - 1 else 0
    dj = sub(r[j - 1, i], r[j, i], r[j + 1, i]) if 0 < j < r.shape[0] - 1 else 0
    return u0 + i + di + h, v0 + j + dj + h, mx


def run(Z=110, targets=((320, 240), (200, 150), (440, 150), (200, 330), (380, 330), (320, 110))):
    marks = json.load(open("marks.json")); tpl = cross_tpl(cam.scale(Z))
    pp.g(f"G1 Z{Z} F900\nM400")
    rows, rhs = [], []
    for mx, my in marks:
        for tu, tv in targets:
            s = cam.scale(Z); pu, pv = cam.penpix(Z)
            x = mx + (tv - pv) / s; y = my + (tu - pu) / s
            if not (-13 <= x <= 218 and -16 <= y <= 220):
                continue
            pp.g(f"G1 X{x:.2f} Y{y:.2f} F5000\nM400\nG4 P600")
            d = ink(cv2.imread(pp.snap("c2.jpg")))
            u, v = cam.pen2pix(mx, my, x, y, Z)
            U, V, qual = detect(d, u, v, tpl)
            print(f"mark {mx},{my} target ({tu},{tv}) found ({U:.1f},{V:.1f}) q={qual:.2f}", flush=True)
            if qual > 0.35:
                rows.append([U, V, 1.0]); rhs.append([mx - x, my - y])
    A = np.array(rows); Bm = np.array(rhs)
    C, *_ = np.linalg.lstsq(A, Bm, rcond=None)
    res = A @ C - Bm
    print("n", len(A), "rms mm", np.sqrt((res ** 2).mean(0)).round(3), "max", np.abs(res).max().round(3))
    json.dump({"Z": Z, "C": C.tolist()}, open("calib.json", "w"))
    return C


if __name__ == "__main__":
    run()
