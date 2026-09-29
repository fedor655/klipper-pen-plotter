"""Probe a height map of the paper with the pen + load cell -> plotter/zmap2.json.

Each point: approach from (previous z + 0.6) in 0.03 mm steps, record the height where the
force first exceeds 15 g, keep pressing to ~100 g (leaves a dot), lift.
Note: at Y >~ 190 the load cell sees only part of the force (bed support geometry), so those
values are unreliable - zmodel.ZModel fits the Klipper bed mesh to rows with Y <= 177 instead.
"""
import json
import _setup  # noqa: F401
import pp

XS = [20, 45, 70, 95, 120]
YS = [80, 112, 145, 177, 210]
res = {}; last = 16.03
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG1 Z18 F600\nM400")
for ix, x in enumerate(XS):
    for y in (YS if ix % 2 == 0 else YS[::-1]):
        pp.g(f"G1 Z{last + 1.2:.2f} F600\nG1 X{x} Y{y} F5000\nM400")
        zt, d = pp.probe_dot(last + 0.6)
        if zt is None:
            raise SystemExit(f"no contact at {x},{y}")
        res[f"{x},{y}"] = zt; last = zt
        print(x, y, zt, round(d), flush=True)
json.dump(res, open("zmap2.json", "w"))
pp.g(f"G1 Z{last + 3} F600\nM400")
