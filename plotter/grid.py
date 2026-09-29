"""Find the printed paper grid (cells) in pen coordinates.

Uses calib.json (pixel -> pen affine at survey height). For a set of head positions the
central crop of each photo is mapped to pen coords; for each line family we maximise the
Fourier magnitude over (angle, pitch) and read the phase:
    family 0 (lines across the text direction): a =  X cos t0 + Y sin t0 = phase0 + n*pitch0
    family 1 (baselines):                       b = -X sin t1 + Y cos t1 = phase1 + m*pitch1
Result -> grid2.json. Per-image phase residuals are printed as a quality check
(last run: family0 +-0.35 mm, family1 +-0.15 mm).
"""
import json, numpy as np, cv2
import pp

cal = json.load(open("calib.json")); ZS = cal["Z"]; C = np.array(cal["C"])
L = C[:2].T; T = C[2]; Linv = np.linalg.inv(L)
UC, VC = 315.0, 247.0   # pixel used as "image centre" for placement


def head_for_center(Px, Py):
    """Head position that puts pen point (Px,Py) at pixel (UC,VC) at survey height."""
    off = L @ np.array([UC, VC]) + T
    return Px - off[0], Py - off[1]


def collect(xs, ys, R=100):
    data = []
    pp.g(f"G1 Z{ZS} F900\nM400")
    for PX in xs:
        for PY in ys:
            x, y = head_for_center(PX, PY)
            pp.g(f"G1 X{x:.2f} Y{y:.2f} F5000\nM400\nG4 P700")
            im = cv2.imread(pp.snap("gs.jpg"))
            r = im[:, :, 2].astype(np.float32)          # red channel: blue grid lines are dark
            d = np.clip(cv2.GaussianBlur(r, (0, 0), 6) - r, 0, None)
            sub = d[int(VC) - R:int(VC) + R, int(UC) - R:int(UC) + R]
            vv, uu = np.mgrid[-R:R, -R:R]; u = (uu + UC).ravel(); v = (vv + VC).ravel()
            X = x + C[0, 0] * u + C[1, 0] * v + C[2, 0]; Y = y + C[0, 1] * u + C[1, 1] * v + C[2, 1]
            w = sub.ravel(); data.append((PX, PY, X, Y, w / w.sum()))
    return data


def fit(data):
    X = np.concatenate([d[2] for d in data]); Y = np.concatenate([d[3] for d in data])
    W = np.concatenate([d[4] for d in data])
    g = {}
    for fam in (0, 1):
        def comp(th, p, Xs=X, Ys=Y, Ws=W):
            t = np.radians(th)
            a = Xs * np.cos(t) + Ys * np.sin(t) if fam == 0 else -Xs * np.sin(t) + Ys * np.cos(t)
            return np.sum(Ws * np.exp(-2j * np.pi * a / p))
        th = max(np.arange(-6, 6.001, 0.05), key=lambda t: abs(comp(t, 5.0)))
        th, p = max([(t, p) for t in np.arange(th - 0.2, th + 0.201, 0.01) for p in np.arange(4.95, 5.05, 0.002)],
                    key=lambda c: abs(comp(*c)))
        ph = (np.angle(comp(th, p)) / (2 * np.pi)) * p % p
        per = [((np.angle(comp(th, p, d[2], d[3], d[4])) / (2 * np.pi)) * p - ph + p / 2) % p - p / 2 for d in data]
        print("family", fam, "theta", round(th, 3), "pitch", round(p, 4), "phase", round(ph, 3),
              "per-image residual mm", np.round(per, 2).tolist())
        g[f"f{fam}"] = dict(theta=float(th), pitch=float(p), phase=float(ph))
    json.dump(g, open("grid2.json", "w"))
    return g


if __name__ == "__main__":
    fit(collect([30, 60, 90, 120], [140, 170, 200]))
