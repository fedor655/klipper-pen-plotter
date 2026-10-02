"""Write the lines of a planned page using an existing height map (draw.Grid)."""
import os, sys, time, pickle
import numpy as np
import pp, draw
import atexit, tempfile
LOCK = os.path.join(tempfile.gettempdir(), "klipper-pen-plotter", "writer.lock")
if os.path.exists(LOCK):
    try:
        pid = int(open(LOCK).read().strip())
        import subprocess
        alive = str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    except Exception:
        alive = True
    if alive:
        sys.exit(f"another writer is running (pid {pid}) - refusing to start")
open(LOCK, "w").write(str(os.getpid())); atexit.register(lambda: os.path.exists(LOCK) and os.remove(LOCK))
lines, page = pickle.load(open(os.path.join(pp.DIR, sys.argv[1]), "rb"))
# pen tip vs camera correction (measured by photographing written ink); set NO_PEN_OFFSET=1 for plans
# that already include it
_po = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pen_offset.json")
if os.path.exists(_po) and not os.environ.get("NO_PEN_OFFSET"):
    import json as _j
    _d = _j.load(open(_po)); _s = np.float32([_d["pen_offset_x"], _d["pen_offset_y"]])
    page = [[p + _s for p in L] for L in page]
    print("pen offset applied", _s, flush=True)
if sys.argv[2].startswith("zmodel"):             # flat sheet on the bed: bed model + offset
    import zmodel
    _Z = zmodel.ZModel(); _off = float(sys.argv[2].split(":")[1])
    class _M:
        z = np.array([20.0])
        def __call__(self, x, y): return _Z(x, y) + _off
    zm = _M()
else:
    zm = draw.Grid(sys.argv[2])
if os.environ.get("PLANE"):                      # smooth tilted plane through the measured heights
    import json
    d = {tuple(map(float, k.split(","))): v for k, v in json.load(open(sys.argv[2])).items()}
    A = np.array([[1, x, y] for x, y in d]); c, *_ = np.linalg.lstsq(A, np.array(list(d.values())), rcond=None)
    class _P:
        z = np.array(list(d.values()))
        def __call__(self, x, y): return float(c[0] + c[1] * x + c[2] * y)
    zm = _P(); print("plane", np.round(c, 4), flush=True)
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
zmax = float(zm.z.max())
draw.F_MAX = 450; t0 = time.time()
pp.g(f"SET_IDLE_TIMEOUT TIMEOUT=7200\nG90\nG1 Z{zmax + 5:.2f} F900\nM400")
pp.g("SET_VELOCITY_LIMIT ACCEL=3000 SQUARE_CORNER_VELOCITY=5")
# per-line speed ramp, e.g. SPEEDS="2100,2700,3300" (last value repeats); WACC/TACC/TF = accels and travel feed
SPEEDS = [float(v) for v in os.environ.get("SPEEDS", os.environ.get("F", "1500")).split(",")]
draw.WRITE_ACCEL = int(os.environ.get("WACC", draw.WRITE_ACCEL))
draw.TRAVEL_ACCEL = int(os.environ.get("TACC", draw.TRAVEL_ACCEL))
draw.TRAVEL_F = int(os.environ.get("TF", draw.TRAVEL_F))
draw.SETTLE_MS = int(os.environ.get("SETTLE", draw.SETTLE_MS))
if os.environ.get("PRIME"):              # zigzag "X,Y;X,Y;..." to start the ink
    pr = [tuple(map(float, p.split(","))) for p in os.environ["PRIME"].split(";")]
    draw.run([pr], F=1200, press=float(os.environ.get("PRESS", "0.27")), zm=zm, chunk=150)
    print("primed", flush=True)
for i in range(start, len(page)):
    t1 = time.time()
    st = draw.run(page[i], F=SPEEDS[min(i - start, len(SPEEDS) - 1)], press=float(os.environ.get("PRESS", "0.27")), zm=zm, chunk=150)
    Lg = np.array(st.get("log", [0]))
    print(f"[{time.time() - t0:4.0f}s] line {i}: max {st['max']:.0f} g, median "
          f"{np.median(Lg[Lg > 30]) if (Lg > 30).any() else 0:.0f} g, {time.time() - t1:.1f} s @F{SPEEDS[min(i - start, len(SPEEDS) - 1)]:.0f}, estop {st['estop']}", flush=True)
    if st["estop"]:
        print("EMERGENCY STOP - resume from line", i); break
pp.g(f"G1 Z{zmax + 20:.2f} F900\nG1 X200 Y200 F5000\nM400")
print("done in", round(time.time() - t0), "s")
