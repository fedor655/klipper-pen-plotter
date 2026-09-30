"""Calibrate the depth for ~TARGET g at two points across the page, then write the page with
Z = bed model + linear-in-X correction (press already included)."""
import os, sys, time, pickle
import numpy as np
import pp, draw, zmodel
TARGET = 20.0      # |g|: contact onset (the load cell reads negative at the far X edge)
DEPTH = float(os.environ.get("DEPTH", "0.22"))   # press beyond the onset, mm
lines, page = pickle.load(open(os.path.join(pp.DIR, sys.argv[1]), "rb"))
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
Z = zmodel.ZModel(); t0 = time.time()
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG90\nG1 Z26 F900\nM400")

def z_for(x, y):
    z0 = Z(x, y) - 0.06
    pp.g(f"G1 Z26 F900\nG1 X{x:.2f} Y{y:.2f} F5000\nM400\nG1 Z{z0 + 0.4:.3f} F300\nM400\nG4 P300")
    base = pp.force(5); prev = (z0 + 0.4, 0.0)
    for i in range(1, 50):
        z = z0 + 0.4 - 0.03 * i
        pp.g(f"G1 Z{z:.3f} F60\nM400\nG4 P100"); f = abs(pp.force(3) - base)
        if f >= TARGET:
            zp, fp = prev; zt = zp + (z - zp) * (TARGET - fp) / (f - fp)
            pp.g("G1 Z26 F600\nM400"); return zt
        prev = (z, f)
    pp.g("G1 Z26 F600\nM400"); sys.exit(f"no {TARGET} g at {x},{y}")

L0 = np.concatenate(page[start]); Ln = np.concatenate(page[-1])
def near(L, y):                     # load cell is blind near the back of the bed (Y > ~175)
    return tuple(L[np.argmin(np.abs(L[:, 1] - y))])
pts = [near(L0, 165), near(L0, 90), near(Ln, 130)]
if os.environ.get("PTS"):             # reliable load-cell zone only, e.g. "100,165;100,90;0,130"
    pts = [tuple(map(float, p.split(","))) for p in os.environ["PTS"].split(";")]
zs = [z_for(x, y) for x, y in pts]
d = np.array([z - Z(x, y) for (x, y), z in zip(pts, zs)])
A = np.array([[1, x, y] for x, y in pts]); a, b, c = np.linalg.solve(A, d - DEPTH)
c = float(np.clip(c, -0.003, 0.003)); b = float(np.clip(b, -0.003, 0.003))   # never a steep plane
a = float(np.mean(d - DEPTH - b * A[:, 1] - c * A[:, 2]))
print(f"plane a {a:+.3f} b {b:+.4f}/mm c {c:+.4f}/mm", flush=True)
print(f"[{time.time() - t0:3.0f}s] depth for {TARGET:.0f} g vs bed model: " +
      ", ".join(f"({x:.0f},{y:.0f}) {v:+.2f}" for (x, y), v in zip(pts, d)), flush=True)
class M:
    z = np.array([20.0])
    def __call__(self, x, y): return Z(x, y) + a + b * x + c * y
zm = M(); draw.F_MAX = 450
pp.g("SET_VELOCITY_LIMIT ACCEL=4000 SQUARE_CORNER_VELOCITY=10")
ONLY = [int(v) for v in os.environ["ONLY"].split(",")] if os.environ.get("ONLY") else range(start, len(page))
for i in ONLY:
    t1 = time.time()
    st = draw.run(page[i], F=1800, press=0.0, zm=zm, chunk=150)
    Lg = np.array(st.get("log", [0]))
    print(f"[{time.time() - t0:4.0f}s] line {i}: max {st['max']:.0f} g, median "
          f"{np.median(Lg[Lg > 30]) if (Lg > 30).any() else 0:.0f} g, {time.time() - t1:.1f} s, estop {st['estop']}", flush=True)
    if st["estop"]:
        print("EMERGENCY STOP - resume from line", i); break
pp.g("G1 Z40 F900\nG1 X200 Y200 F5000\nM400")
print("done in", round(time.time() - t0), "s")
