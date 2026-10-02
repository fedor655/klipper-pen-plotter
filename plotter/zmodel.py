"""Paper-surface height model: Z (label frame) of first pen contact (~15 g) at pen (X, Y).

    z(X, Y) = C + mesh(X + dx, Y + dy) + residual(X, Y)

mesh     : Klipper bed_mesh 'default' profile (3DTouch), read live from Moonraker
dx,dy,C  : fitted to the load-cell touches in zmap2.json (pen -> nozzle offset came out ~(28,-32))
residual : bilinear over the zmap2 grid, clamped at its edges, so it extrapolates gently
Why: near the back edge of the bed (Y > ~190) the load cell sees only a fraction of the
force, so touches there are unreliable; the mesh keeps the model sane over the whole sheet.
"""
import json, numpy as np
from scipy.interpolate import RectBivariateSpline
import pp


def _mesh():
    st = pp.q("bed_mesh")["bed_mesh"]
    prof = st["profiles"]["default"]; mp = prof["mesh_params"]
    M = np.array(prof["points"])
    xs = np.linspace(mp["min_x"], mp["max_x"], mp["x_count"])
    ys = np.linspace(mp["min_y"], mp["max_y"], mp["y_count"])
    return RectBivariateSpline(ys, xs, M, kx=3, ky=3)


class ZModel:
    def __init__(self, path="zmap2.json", fit_ymax=177):
        self.sp = _mesh()
        d = {tuple(map(float, k.split(","))): v for k, v in json.load(open(path)).items()}
        good = {k: v for k, v in d.items() if k[1] <= fit_ymax}
        best = None
        z = np.array(list(good.values()))
        for dx in range(-60, 61, 2):
            for dy in range(-60, 61, 2):
                m = np.array([self._m(x + dx, y + dy) for x, y in good])
                C = np.mean(z - m); rms = np.sqrt(np.mean((z - m - C) ** 2))
                if best is None or rms < best[0]:
                    best = (rms, dx, dy, C)
        self.rms, self.dx, self.dy, self.C = best
        self.xs = sorted({k[0] for k in good}); self.ys = sorted({k[1] for k in good})
        self.res = np.array([[good[(x, y)] - self.C - self._m(x + self.dx, y + self.dy) for y in self.ys]
                             for x in self.xs])

    def _m(self, x, y):
        return float(self.sp(np.clip(y, 0, 230), np.clip(x, 0, 230))[0, 0])

    def _res(self, x, y):
        xs, ys, r = self.xs, self.ys, self.res
        x = min(max(x, xs[0]), xs[-1]); y = min(max(y, ys[0]), ys[-1])
        i = min(max(np.searchsorted(xs, x) - 1, 0), len(xs) - 2)
        j = min(max(np.searchsorted(ys, y) - 1, 0), len(ys) - 2)
        tx = (x - xs[i]) / (xs[i + 1] - xs[i]); ty = (y - ys[j]) / (ys[j + 1] - ys[j])
        return ((1 - tx) * (1 - ty) * r[i, j] + tx * (1 - ty) * r[i + 1, j]
                + (1 - tx) * ty * r[i, j + 1] + tx * ty * r[i + 1, j + 1])

    def __call__(self, x, y):
        z = self.C + self._m(x + self.dx, y + self.dy) + float(self._res(x, y))
        return z + self.plane(x, y)

    def plane(self, x, y):
        """Correction after the bed levelling screws were turned (zplane.json: a + b*x + c*y),
        measured with pen touches in the reliable load-cell zone."""
        import os
        if not hasattr(self, "_pl"):
            fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zplane.json")
            self._pl = json.load(open(fn)) if os.path.exists(fn) else None
        if not self._pl:
            return 0.0
        return self._pl["a"] + self._pl["b"] * x + self._pl["c"] * y
