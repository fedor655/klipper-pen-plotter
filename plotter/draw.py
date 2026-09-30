"""Rigid-pen drawing: G-code with Z following the paper surface + load-cell watchdog.

press = how far below the ~15 g contact height the pen is driven (0.25-0.28 mm gave
~100-200 g in the bed centre). The watchdog polls the load cell (~15 Hz) against a
Y-dependent baseline (fbase.json) and calls Klipper emergency_stop above F_MAX grams.
Pass zm=zmodel.ZModel() to draw beyond the measured zmap2 grid.
"""
import json, math, threading, time
import numpy as np
import pp

PRESS = 0.12   # mm below 15 g trigger height (~80-100 g)
LIFT = 1.0
SEG = 1.5
F_MAX = 350.0  # g -> emergency stop


class Grid:
    def __init__(self, path="zmap2.json"):
        d = {tuple(map(float, k.split(","))): v for k, v in json.load(open(path)).items()}
        self.xs = sorted({k[0] for k in d}); self.ys = sorted({k[1] for k in d})
        self.z = np.array([[d[(x, y)] for y in self.ys] for x in self.xs])

    def __call__(self, x, y):
        xs, ys = self.xs, self.ys
        x = min(max(x, xs[0]), xs[-1]); y = min(max(y, ys[0]), ys[-1])
        i = min(max(np.searchsorted(xs, x) - 1, 0), len(xs) - 2)
        j = min(max(np.searchsorted(ys, y) - 1, 0), len(ys) - 2)
        tx = (x - xs[i]) / (xs[i + 1] - xs[i]); ty = (y - ys[j]) / (ys[j + 1] - ys[j])
        z = self.z
        return float((1 - tx) * (1 - ty) * z[i, j] + tx * (1 - ty) * z[i + 1, j]
                     + (1 - tx) * ty * z[i, j + 1] + tx * ty * z[i + 1, j + 1])


TRAVEL_F = 3000       # travel feed (mm/min): slower -> less ringing when the pen lands
SETTLE_MS = 150      # pause above the stroke start before lowering the pen
TRAVEL_FAR = 20.0   # travel longer than this (mm) is done higher
TRAVEL_LIFT = 4.0


def gcode(paths, zm, F, press, start=None):
    """start = current (x, y, z). Travel never descends before arriving over the stroke start:
    if the head is higher (first approach from a safe height) it stays there during the XY move
    and only then goes down - so a thicker notebook can't be clipped on the way in."""
    out = []
    cx, cy, cz = start if start is not None else (None, None, None)
    for pl in paths:
        if len(pl) < 2:
            continue
        x0, y0 = pl[0]
        far = cx is None or math.hypot(x0 - cx, y0 - cy) > TRAVEL_FAR
        zt = max(zm(x0, y0), zm(cx, cy) if cx is not None else 0) + (TRAVEL_LIFT if far else LIFT)
        if cz is None or cz < zt:
            out.append(f"G1 Z{zt:.3f} F900"); cz = zt
        out.append(f"G1 X{x0:.3f} Y{y0:.3f} F{TRAVEL_F}")
        if SETTLE_MS:
            out.append(f"G4 P{SETTLE_MS}")
        out.append(f"G1 Z{zm(x0, y0) + LIFT:.3f} F600")
        out.append(f"G1 Z{zm(x0, y0) - press:.3f} F240")
        for (xa, ya), (xb, yb) in zip(pl, pl[1:]):
            n = max(1, int(math.ceil(math.hypot(xb - xa, yb - ya) / SEG)))
            for i in range(1, n + 1):
                x = xa + (xb - xa) * i / n; y = ya + (yb - ya) * i / n
                out.append(f"G1 X{x:.3f} Y{y:.3f} Z{zm(x, y) - press:.3f} F{F}")
        xl, yl = pl[-1]
        out.append(f"G1 Z{zm(xl, yl) + LIFT:.3f} F900")
        cx, cy, cz = xl, yl, zm(xl, yl) + LIFT
    return out


def run(paths, F=900, press=PRESS, chunk=40, zm=None):
    zm = zm or Grid()
    pp.g("G90\nM400")
    lines = gcode(paths, zm, F, press, start=tuple(pp.pos()[:3]))
    fb = {float(k): v for k, v in json.load(open("fbase.json")).items()}
    ky = sorted(fb)
    off = pp.force(7) - np.interp(pp.pos()[1], ky, [fb[k] for k in ky])
    base = lambda y: np.interp(y, ky, [fb[k] for k in ky]) + off
    stats = {"max": 0.0, "n": 0, "sum": 0.0, "stop": False, "estop": False}

    def watch():
        while not stats["stop"]:
            try:
                st = pp.q("load_cell=force_g&motion_report=live_position")
                d = abs(st["load_cell"]["force_g"] - base(st["motion_report"]["live_position"][1]))
            except Exception:
                continue
            stats.setdefault("log", []).append(round(d))
            stats["max"] = max(stats["max"], d); stats["n"] += 1; stats["sum"] += d
            if d > F_MAX:
                pp.S.post(pp.B + "/printer/emergency_stop")
                stats["estop"] = True; stats["stop"] = True
            time.sleep(0.05)

    t = threading.Thread(target=watch, daemon=True); t.start()
    try:
        for i in range(0, len(lines), chunk):
            if stats["estop"]:
                break
            pp.g("\n".join(lines[i:i + chunk]))
        if not stats["estop"]:
            pp.g("M400")
    finally:
        stats["stop"] = True; t.join()
    return stats
