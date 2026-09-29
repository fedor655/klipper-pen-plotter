"""Load-cell baseline vs bed Y position (pen up) -> plotter/fbase.json.
The bed slides on Y, so the un-loaded reading drifts by ~+-8 g; the draw watchdog subtracts it."""
import json
import _setup  # noqa: F401
import pp

pp.g("G1 Z17.5 F600\nG1 X70 Y70 F5000\nM400")
cal = {}
for y in range(70, 221, 10):
    pp.g(f"G1 Y{y} F3000\nM400\nG4 P400"); cal[y] = pp.force(9)
print(cal)
json.dump(cal, open("fbase.json", "w"))
