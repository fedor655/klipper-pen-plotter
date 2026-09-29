"""Full-sheet survey with the calibrated camera (calib.json).

mosaic(): stitched top view of an area in pen coordinates (k px/mm), central crops only.
find_sheet(): bright paper region -> rotated rectangle (centre, size, angle) in pen coords.
overlay(): draw planned polylines on the mosaic (plan) or compare plan vs photo (after).
"""
import json, numpy as np, cv2
import pp

cal = json.load(open("calib.json")); ZS = cal["Z"]; C = np.array(cal["C"])
L = C[:2].T; T = C[2]; Linv = np.linalg.inv(L)
UC, VC = 315.0, 247.0
HEAD_MIN, HEAD_MAX = (-13, -16), (218, 220)


def cam_offset():
    """pen point seen at the image centre = head + cam_offset()."""
    return L @ np.array([UC, VC]) + T


class Canvas:
    def __init__(self, area, k=4.0):
        self.X0, self.X1, self.Y0, self.Y1 = area; self.k = k
        self.W = int((self.X1 - self.X0) * k); self.H = int((self.Y1 - self.Y0) * k)

    # image orientation = as seen from the printer front: +Y up the page, +X to the right
    def to_px(self, X, Y):
        return (X - self.X0) * self.k, (self.Y1 - Y) * self.k

    def to_pen(self, cx, cy):
        return self.X0 + cx / self.k, self.Y1 - cy / self.k


def mosaic(area, k=4.0, step=45.0, crop=150, Z=None):
    Z = Z or ZS
    cv = Canvas(area, k)
    W, H = int((cv.X1 - cv.X0) * k), int((cv.Y1 - cv.Y0) * k)     # cols ~ X, rows ~ -Y
    acc = np.zeros((H, W, 3), np.float32); ws = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:480, 0:640]
    wimg = np.clip(1 - np.maximum(abs(xx - UC) / crop, abs(yy - VC) / (crop * 0.8)), 0, 1).astype(np.float32) ** 1.5
    off = cam_offset()
    pp.g(f"G1 Z{Z} F900\nM400")
    xs = np.arange(cv.X0 + step / 2, cv.X1 + 1e-6, step); ys = np.arange(cv.Y0 + step / 2, cv.Y1 + 1e-6, step)
    for ix, PX in enumerate(xs):
        for PY in (ys if ix % 2 == 0 else ys[::-1]):          # serpentine: no long diagonal returns
            x = float(np.clip(PX - off[0], HEAD_MIN[0], HEAD_MAX[0])); y = float(np.clip(PY - off[1], HEAD_MIN[1], HEAD_MAX[1]))
            pp.g(f"G1 X{x:.2f} Y{y:.2f} F6000\nM400\nG4 P500")
            im = cv2.imread(pp.snap("sv.jpg")).astype(np.float32)
            # canvas (col,row) -> pen (X = X0 + col/k, Y = Y1 - row/k) -> pixel = Linv (pen - head - T)
            A = np.zeros((2, 3))
            A[:, 0] = Linv @ np.array([1 / k, 0]); A[:, 1] = Linv @ np.array([0, -1 / k])
            A[:, 2] = Linv @ (np.array([cv.X0, cv.Y1]) - np.array([x, y]) - T)
            M = A.astype(np.float32)
            acc += cv2.warpAffine(im * wimg[..., None], M, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            ws += cv2.warpAffine(wimg, M, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    img = (acc / np.maximum(ws, 1e-3)[..., None]).clip(0, 255).astype(np.uint8)
    img[ws < 0.02] = 0
    return img, cv


def find_sheet(img, cv):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(cv2.GaussianBlur(g, (0, 0), 3), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    poly = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    return [cv.to_pen(*p) for p in poly], (lab == i)


def draw_paths(img, cv, paths, color=(0, 0, 255), th=1):
    o = img.copy()
    for pl in paths:
        pts = np.array([cv.to_px(*p) for p in pl], np.float32)
        cv2.polylines(o, [np.round(pts).astype(np.int32)], False, color, th, cv2.LINE_AA)
    return o


def check_offset(paths, around, Z=None):
    """Photograph drawn `paths` (pen coords) with the camera centred on `around` and measure
    how far the real ink is from the plan. Returns (dX, dY) mm to ADD to the plan, and the
    correlation response."""
    Z = Z or ZS
    off = cam_offset(); x, y = around[0] - off[0], around[1] - off[1]
    pp.g(f"G1 Z{Z} F900\nM400"); pp.g(f"G1 X{x:.2f} Y{y:.2f} F6000\nM400\nG4 P700")
    im = cv2.imread(pp.snap("chk.jpg"))
    b = im[:, :, 0].astype(np.float32)
    ink = cv2.GaussianBlur(np.clip(cv2.GaussianBlur(b, (0, 0), 6) - b, 0, None), (0, 0), 1.5)
    tpl = np.zeros((480, 640), np.float32)
    for pl in paths:
        pts = np.array([Linv @ (np.array(p) - np.array([x, y]) - T) for p in pl], np.float32)
        cv2.polylines(tpl, [np.round(pts).astype(np.int32)], False, 255, 2, cv2.LINE_AA)
    tpl = cv2.GaussianBlur(tpl, (0, 0), 1.5)
    # local search (+-R px) of the plan template inside the ink map around the text only;
    # a global phase correlation locks onto sheet edges instead
    R = 30
    ys_, xs_ = np.nonzero(tpl > 20)
    y0, y1, x0, x1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
    y0, x0 = max(y0, R), max(x0, R); y1, x1 = min(y1, 480 - R), min(x1, 640 - R)
    t = tpl[y0:y1, x0:x1]; area = ink[y0 - R:y1 + R, x0 - R:x1 + R]
    r = cv2.matchTemplate(area, t, cv2.TM_CCORR_NORMED)
    _, resp, _, (i, j) = cv2.minMaxLoc(r)
    du, dv = i - R, j - R
    d = L @ np.array([du, dv])
    return (float(d[0]), float(d[1])), float(resp), im
