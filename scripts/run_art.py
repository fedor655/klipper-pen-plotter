"""Draw the first picture: 'ПРИВЕТ!', a house, the sun and a 'CLAUDE' signature (art.py)."""
import time
import numpy as np
import _setup  # noqa: F401
import pp, draw, art

draw.F_MAX = 450
P = art.artwork()
pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nG1 Z18 F900\nM400")
t = time.time()
for i in range(0, len(P), 5):
    st = draw.run(P[i:i + 5], F=600, press=0.28)
    L = np.array(st.get("log", [0]))
    print(f"paths {i}-{i + 4}: max {st['max']:.0f} med {np.median(L[L > 30]) if (L > 30).any() else 0:.0f} estop {st['estop']}")
    if st["estop"]:
        break
print("time", round(time.time() - t))
pp.g("G1 Z40 F900\nM400")
