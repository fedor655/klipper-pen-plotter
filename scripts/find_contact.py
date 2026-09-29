"""Find the paper with the pen from an UNKNOWN height, safely (rigid pen, no probe).

1. Z is not homed with the probe (the pen would hit the paper first). Instead the current
   height is labelled:  SET_KINEMATIC_POSITION Z=<label>
2. Home X/Y only (G28 X Y; safe_z_home lifts first if needed).
3. Step down 0.1 mm at a time watching the load cell (stop at +15 g), then refine with 0.02 mm.

Usage: python scripts/find_contact.py --label 50 --x 110 --y 110 --stop 5
Contact on 2026-09-29 was at Z~16.03 in this label frame.
"""
import argparse
import _setup  # noqa: F401
import pp

ap = argparse.ArgumentParser()
ap.add_argument("--label", type=float, help="label the current Z as this value (skip if already homed)")
ap.add_argument("--x", type=float, default=110); ap.add_argument("--y", type=float, default=110)
ap.add_argument("--start", type=float, help="start height (default: current Z)")
ap.add_argument("--stop", type=float, default=5)
a = ap.parse_args()

pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200")
if a.label is not None:
    pp.g(f"SET_KINEMATIC_POSITION Z={a.label}\nG91\nG1 Z10 F300\nG90\nM400")
    pp.g("G28 X Y")
pp.g(f"G1 X{a.x} Y{a.y} F4000\nM400")
start = a.start if a.start is not None else pp.pos()[2]
z1, d1 = pp.seek(start, a.stop, 0.1, thresh=15)
print("coarse contact:", z1, d1)
if z1 is not None:
    z2, d2 = pp.seek(z1 + 0.25, z1 - 0.1, 0.02, thresh=10, verbose=True)
    print("fine contact:", z2, d2)
    pp.g(f"G1 Z{z1 + 2} F300\nM400")
