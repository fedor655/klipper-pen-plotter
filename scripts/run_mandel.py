"""Draw the Mandelbrot set over the whole sheet (paths from mandel.paths_vertical).

Usage (from repo root):  python scripts/run_mandel.py [--start N]
Box/keep-out below were measured for the sheet position on 2026-09-29; re-measure for a new sheet.
"""
import os, sys, time, pickle, argparse
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plotter")
sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np
import pp, draw, zmodel, mandel

ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, default=0); a = ap.parse_args()
BOX = (18, 140, 70, 218)            # pen coords: X0, X1, Y0, Y1
KEEPOUT = [(140, 72, 13)]           # magnet
if os.path.exists("mandel_full.pkl"):
    P = pickle.load(open("mandel_full.pkl", "rb"))
else:
    P = mandel.paths_vertical(BOX, KEEPOUT)
zm = zmodel.ZModel()
draw.F_MAX = 450
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG90\nG1 Z20 F900\nM400")
t0 = time.time()
for i in range(a.start, len(P), 6):
    st = draw.run(P[i:i + 6], F=720, press=0.25, zm=zm)
    L = np.array(st.get("log", [0]))
    print(f"[{time.time() - t0:6.0f}s] paths {i}-{min(i + 5, len(P) - 1)}/{len(P)}: max {st['max']:.0f} g, "
          f"median {np.median(L[L > 30]) if (L > 30).any() else 0:.0f} g, estop {st['estop']}", flush=True)
    if st["estop"]:
        print("EMERGENCY STOP - resume with --start", i); break
pp.g("G1 Z40 F900\nM400")
print("done in", round(time.time() - t0), "s")
