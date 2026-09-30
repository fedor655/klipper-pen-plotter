"""After power loss / MCU shutdown: firmware restart, home X/Y, find the paper at the bed centre with
the pen (camera estimate + load-cell descent) and relabel Z so contact = bed model - 0.06."""
import time, json, requests, numpy as np, cv2
import pp, cam, zmodel

def restart():
    requests.post(pp.B + "/printer/firmware_restart", timeout=10)
    for _ in range(40):
        try:
            if requests.get(pp.B + "/printer/info", timeout=5).json()["result"]["state"] == "ready":
                return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("printer not ready")

def paper_distance(pitch=7.96):
    im = cv2.imread(pp.snap("rehome.jpg")); r = im[:, :, 2].astype(np.float32)
    d = np.clip(cv2.GaussianBlur(r, (0, 0), 5) - r, 0, None)
    best = None
    for prof in (d[:, 160:480].mean(1), d[120:360, :].mean(0)):
        p = prof - np.convolve(prof, np.ones(41) / 41, "same"); p = p[20:-20] * np.hanning(len(p) - 40)
        F = np.abs(np.fft.rfft(p, 8192)); fr = np.fft.rfftfreq(8192); m = (fr > 1 / 120) & (fr < 1 / 8)
        j = np.argmax(F * m); s = F[j] / F[m].mean()
        if best is None or s > best[0]:
            best = (s, cam.K / ((1 / fr[j]) / pitch) - cam.H0)
    return best[1]

if __name__ == "__main__":
    t0 = time.time()
    st = requests.get(pp.B + "/printer/info", timeout=5).json()["result"]["state"]
    if st != "ready":
        restart()
    pp.g("SET_IDLE_TIMEOUT TIMEOUT=7200\nSET_KINEMATIC_POSITION Z=150\nG91\nG1 Z5 F300\nG90\nM400")
    pp.g("G28 X Y"); pp.g("G1 X80 Y130 F5000\nM400\nG4 P800")
    est = paper_distance(); print(f"camera: paper ~{est:.0f} mm below", flush=True)
    H = 155.0; paper = H - est                    # camera estimate is good to ~3 mm
    pp.g(f"G1 Z{paper + 12:.2f} F900\nM400")       # fast to 12 mm above the estimated paper
    z1, _ = pp._descend(paper + 12, paper - 10, 1.0, 20.0)
    zc = pp.descend(z1 + 2.5, z1 - 3) if z1 else None
    if zc is None:
        raise SystemExit("no contact")
    target = zmodel.ZModel()(80, 130) - 0.06
    cur = pp.pos()[2]
    pp.g(f"SET_KINEMATIC_POSITION Z={cur + (target - zc):.3f}\nG1 Z30 F600\nM400")
    print(f"ok in {time.time() - t0:.0f}s, contact relabelled to {target:.3f}", flush=True)
