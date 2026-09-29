"""Write the essay (plan from ruledjob.layout, split by lines) with closed-loop offset checks.

Usage: python scripts/run_essay.py --from 1 --offset -0.08
Every CHECK lines the last line is photographed and compared with the plan; if the ink is
off by more than 0.6 mm the remaining lines are shifted by the measured amount.
"""
import os, sys, time, pickle, argparse
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plotter")
sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np
import pp, draw, zmodel, survey, ruledjob as RJ

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="start", type=int, default=0)
ap.add_argument("--offset", type=float, default=-0.08, help="measured sheet height vs model, mm")
ap.add_argument("--check", type=int, default=5)
ap.add_argument("--plan", default="essay_bylines.pkl", help="pickle in snap dir: list of lines, or (lines, info)")
ap.add_argument("--F", type=float, default=420)
ap.add_argument("--press", type=float, default=0.25)
ap.add_argument("--fast", action="store_true", help="ACCEL 4000, square corner velocity 10")
a = ap.parse_args()

by = pickle.load(open(os.path.join(pp.DIR, a.plan), "rb"))
if isinstance(by, tuple):
    by = by[0]
Z = zmodel.ZModel(); zm = lambda x, y: Z(x, y) + a.offset
draw.F_MAX = 450
corr = np.zeros(2)
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG90\nG1 Z40 F900\nM400")
if a.fast:
    pp.g("SET_VELOCITY_LIMIT ACCEL=4000 SQUARE_CORNER_VELOCITY=10")
t0 = time.time()
for i in range(a.start, len(by)):
    paths = [[(x + corr[0], y + corr[1]) for x, y in pl] for pl in by[i]]
    t1 = time.time()
    st = draw.run(paths, F=a.F, press=a.press, zm=zm, chunk=150)
    L = np.array(st.get("log", [0]))
    print(f"[{time.time() - t0:5.0f}s] line {i}: max {st['max']:.0f} g, median "
          f"{np.median(L[L > 30]) if (L > 30).any() else 0:.0f} g, estop {st['estop']}, {time.time() - t1:.1f} s", flush=True)
    if st["estop"]:
        print("EMERGENCY STOP - resume with --from", i); break
    if (i - a.start + 1) % a.check == 0 and i < len(by) - 1:
        c = np.mean([p for pl in paths for p in pl], axis=0)
        (dX, dY), resp, _ = survey.check_offset(paths, c)
        ds, dt = RJ.pen2st(dX, dY)
        print(f"   check line {i}: ink-plan dX {dX:+.2f} dY {dY:+.2f} (along {ds:+.2f}, across {dt:+.2f}) resp {resp:.2f}", flush=True)
        if resp > 0.4 and np.hypot(dX, dY) > 0.6:
            corr -= np.array([dX, dY]); print("   -> correcting next lines by", corr.round(2), flush=True)
        pp.g("G1 Z40 F900\nM400")
pp.g("G1 Z40 F900\nM400")
print("done in", round(time.time() - t0), "s")
