"""Write text into the paper grid cells (needs calib.json + grid2.json for the current sheet).

Pipeline for a new sheet:
  1. draw three calibration crosses (marks.json) outside the text area   -> see calib.py
  2. python -c "import calib; calib.run()"                                 -> calib.json
  3. python plotter/grid.py                                                -> grid2.json
  4. python scripts/run_text.py
"""
import time
import numpy as np
import _setup  # noqa: F401
import pp, draw, textjob

draw.F_MAX = 450
paths, _, _ = textjob.build()
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG1 Z18 F900\nM400")
t = time.time()
for i in range(0, len(paths), 8):
    st = draw.run(paths[i:i + 8], F=480, press=0.25)
    L = np.array(st.get("log", [0]))
    print(f"paths {i}-{i + 7}: max {st['max']:.0f} med {np.median(L[L > 30]) if (L > 30).any() else 0:.0f} estop {st['estop']}")
    if st["estop"]:
        break
print("time", round(time.time() - t))
pp.g("G1 Z40 F900\nM400")
