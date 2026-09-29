"""Camera model: head (x,y,Z) + pixel (u,v) <-> pen coordinates on paper."""
import cv2, numpy as np
import pp

ZC = 16.03          # Z of pen contact with paper (label frame)
H0 = 66.0           # camera height above paper at contact
K = 545.0           # px/mm = K / (Z - ZC + H0)
C = np.array([320.0, 240.0])
TIP = np.array([462.0, 358.0])   # pen contact pixel at Z=ZC


def scale(Z):
    return K / (Z - ZC + H0)


def penpix(Z):
    return C + (TIP - C) * H0 / (H0 + Z - ZC)


def pix2pen(u, v, x, y, Z):
    s = scale(Z); pu, pv = penpix(Z)
    return x - (v - pv) / s, y - (u - pu) / s


def pen2pix(Px, Py, x, y, Z):
    s = scale(Z); pu, pv = penpix(Z)
    return pu + s * (y - Py), pv + s * (x - Px)


XMIN, XMAX, YMIN, YMAX, KC = -30, 250, -30, 250, 2.0   # canvas, px/mm


def canvas_affine(x, y, Z):
    s = scale(Z); pu, pv = penpix(Z); k = KC / s
    # col = (YMAX - Py)*KC, row = (XMAX - Px)*KC
    return np.float32([[k, 0, (YMAX - y) * KC - pu * k],
                       [0, k, (XMAX - x) * KC - pv * k]])


def to_canvas(Px, Py):
    return (YMAX - Py) * KC, (XMAX - Px) * KC


def mosaic(positions, Z=110, name="mosaic", crop=0.62):
    W = int((YMAX - YMIN) * KC); Hh = int((XMAX - XMIN) * KC)
    acc = np.zeros((Hh, W, 3), np.float32); wsum = np.zeros((Hh, W), np.float32)
    yy, xx = np.mgrid[0:480, 0:640]
    wimg = np.clip(1 - np.maximum(abs(xx - 320) / (320 * crop), abs(yy - 240) / (240 * crop)), 0, 1).astype(np.float32) ** 2
    pp.g(f"G1 Z{Z} F900\nM400")
    for x, y in positions:
        pp.g(f"G1 X{x} Y{y} F6000\nM400\nG4 P500")
        im = cv2.imread(pp.snap(f"{name}_{x}_{y}.jpg")).astype(np.float32)
        M = canvas_affine(x, y, Z)
        acc += cv2.warpAffine(im * wimg[..., None], M, (W, Hh))
        wsum += cv2.warpAffine(wimg, M, (W, Hh))
    out = (acc / np.maximum(wsum, 1e-3)[..., None]).clip(0, 255).astype(np.uint8)
    cv2.imwrite(name + ".png", out)
    return out
