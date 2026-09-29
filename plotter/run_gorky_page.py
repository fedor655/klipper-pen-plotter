"""Height map of the notebook page (continuous load-cell descent) + write one page of lines."""
import json, os, sys, time, pickle
import numpy as np
import pp, draw

plan = sys.argv[1]; which = sys.argv[2]           # pickle with (lines, page) ; 'page'
xs = [float(v) for v in sys.argv[3].split(",")]; ys = [float(v) for v in sys.argv[4].split(",")]
zfn = sys.argv[5]
lines, page = pickle.load(open(os.path.join(pp.DIR, plan), "rb"))
t0 = time.time()
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG90\nG1 Z24 F900\nM400")
res = {}; last = 19.0
for i, x in enumerate(xs):
    for y in (ys if i % 2 == 0 else ys[::-1]):
        pp.g(f"G1 Z{max(23, last + 4):.1f} F900\nG1 X{x} Y{y} F5000\nM400")
        z = pp.descend(last + 3.0, last - 3.5)
        if z is None:
            sys.exit(f"no contact at {x},{y}")
        res[f"{x:g},{y:g}"] = z; last = z
        print(f"[{time.time() - t0:4.0f}s] z({x:g},{y:g}) = {z:.3f}", flush=True)
json.dump(res, open(zfn, "w"))
zm = draw.Grid(zfn)
draw.F_MAX = 450
pp.g(f"G1 Z{max(res.values()) + 5:.2f} F900\nM400")
pp.g("SET_VELOCITY_LIMIT ACCEL=4000 SQUARE_CORNER_VELOCITY=10")
for i, L in enumerate(page):
    t1 = time.time()
    st = draw.run(L, F=1800, press=0.27, zm=zm, chunk=150)
    Lg = np.array(st.get("log", [0]))
    print(f"[{time.time() - t0:4.0f}s] line {i}: max {st['max']:.0f} g, median "
          f"{np.median(Lg[Lg > 30]) if (Lg > 30).any() else 0:.0f} g, {time.time() - t1:.1f} s, estop {st['estop']}", flush=True)
    if st["estop"]:
        print("EMERGENCY STOP"); break
pp.g(f"G1 Z{max(res.values()) + 20:.2f} F900\nG1 X200 Y200 F5000\nM400")
print("done in", round(time.time() - t0), "s")
