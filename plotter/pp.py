"""Moonraker/Klipper client + load-cell touch helpers.

Host comes from env PLOTTER_HOST (default 192.168.0.115). Moonraker must be reachable
without auth on the LAN (port 7125); webcam snapshots via mjpg-streamer on port 8080.
"""
import sys, time, json, os, tempfile, requests

HOST = os.environ.get("PLOTTER_HOST", "192.168.0.115")
B = f"http://{HOST}:7125"
CAM = f"http://{HOST}:8080/?action=snapshot"
# temp dir by default: cv2.imread cannot open non-ASCII paths on Windows (e.g. "Рабочий стол")
DIR = os.environ.get("PLOTTER_SNAPDIR", os.path.join(tempfile.gettempdir(), "klipper-pen-plotter"))
os.makedirs(DIR, exist_ok=True)
S = requests.Session()   # keep-alive: one TCP connection (avoids Windows ephemeral-port exhaustion)


def g(script, timeout=600):
    """Run G-code; returns when Klipper has accepted (not necessarily executed) it. Use M400 to wait."""
    r = S.post(B + "/printer/gcode/script", json={"script": script}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(r.text)
    return r.json()


def q(objs="toolhead=homed_axes,position&load_cell=force_g"):
    return S.get(B + "/printer/objects/query?" + objs, timeout=10).json()["result"]["status"]


def force(n=5):
    """Median of n load-cell readings (grams, un-tared)."""
    vals = []
    for _ in range(n):
        vals.append(q("load_cell=force_g")["load_cell"]["force_g"])
        time.sleep(0.05)
    vals.sort()
    return vals[len(vals) // 2]


def fastforce(n=3):
    v = []
    for _ in range(n):
        v.append(q("load_cell=force_g")["load_cell"]["force_g"])
        time.sleep(0.02)
    v.sort()
    return v[len(v) // 2]


def pos():
    return q("toolhead=position")["toolhead"]["position"]


def snap(name="snap.jpg"):
    p = os.path.join(DIR, name)
    open(p, "wb").write(S.get(CAM, timeout=10).content)
    return p


def seek(z_start, z_stop, step, thresh=15.0, verbose=False):
    """Step Z down from z_start until |force - base| > thresh grams.
    Returns (z_hit, d) or (None, None). Backs off 0.3 mm on hit.
    Rigid pen: ~600 g/mm in the bed centre, so use step <= 0.1 (coarse) / 0.02-0.03 (fine)."""
    g(f"G90\nG1 Z{z_start:.3f} F300\nM400\nG4 P300")
    base = force(9)
    z = z_start; hit = None
    while z - step >= z_stop - 1e-9:
        z = round(z - step, 3)
        g(f"G1 Z{z:.3f} F60\nM400\nG4 P60")
        d = fastforce() - base
        if verbose:
            print(f"z={z:.3f} d={d:+.1f}", flush=True)
        if abs(d) > thresh:
            # two consecutive readings: the load cell drifts ~8 g and a single noisy sample
            # once triggered 1.7 mm above the paper
            if hit is not None:
                g(f"G1 Z{z + 0.3:.3f} F120\nM400")
                return hit, d
            hit = z
        else:
            hit = None
    return None, None


def probe_dot(z_start, step=0.03, t_touch=15.0, t_dot=100.0, z_min=None):
    """Touch for the height map: returns z where force first exceeded t_touch.
    Keeps pressing to t_dot (leaves a visible dot for camera checks), then lifts 1 mm."""
    g(f"G90\nG1 Z{z_start:.3f} F300\nM400\nG4 P250")
    base = force(7)
    z = z_start; zt = None; d = 0.0
    z_min = z_start - 2.0 if z_min is None else z_min
    while z > z_min:
        z = round(z - step, 3)
        g(f"G1 Z{z:.3f} F60\nM400\nG4 P50")
        d = fastforce() - base
        if zt is None and abs(d) > t_touch:
            zt = z
        if abs(d) > t_dot or (zt is not None and zt - z > 0.3):
            break
    g(f"G1 Z{z + 1.0:.3f} F300\nM400")
    return zt, d


def find_surface(z_from, z_to, coarse=0.4, fine=0.03, thresh=15.0, back=0.35):
    """Blind but quick surface search from a safe height (no camera guesses).
    Coarse 0.3 mm steps with minimal dwell until two consecutive readings exceed `thresh`
    (rigid pen: overshoot <= ~0.4 mm ~ 240 g, below the 450 g limit), back off 0.35 mm,
    then 0.03 mm steps. Returns the fine contact height or None."""
    g(f"G90\nG1 Z{z_from:.3f} F600\nM400\nG4 P200")
    base = force(5); z = z_from; hit = None
    while z - coarse >= z_to - 1e-9:
        z = round(z - coarse, 3)
        g(f"G1 Z{z:.3f} F300\nM400")
        if abs(fastforce(2) - base) > thresh:
            if hit is not None:
                break
            hit = z
        else:
            hit = None
    else:
        g(f"G1 Z{z_from:.3f} F600\nM400")
        return None
    top = hit + back
    g(f"G1 Z{top:.3f} F300\nM400\nG4 P150")
    base = force(5); z = top; prev = False
    while z > hit - 0.5:
        z = round(z - fine, 3)
        g(f"G1 Z{z:.3f} F60\nM400")
        over = abs(fastforce(2) - base) > thresh
        if over and prev:
            g(f"G1 Z{z + 1.0:.3f} F300\nM400")
            return round(z + fine, 3)
        prev = over
    g(f"G1 Z{top:.3f} F300\nM400")
    return None


def _descend(z_start, z_stop, speed, thresh, ahead=0.2, chunk=0.05):
    """Continuous descent at `speed` mm/s: tiny moves are queued at most `ahead` mm below the live
    position; the load cell is polled in between. Returns (z at first of two over-threshold
    readings, max force) or (None, ...)."""
    g(f"G90\nG1 Z{z_start:.3f} F600\nM400\nG4 P300")
    base = force(5)
    chunk = max(chunk, speed * 0.35); ahead = max(ahead, 2 * chunk)   # Moonraker answers in ~0.25 s
    cmd = z_start; hit = None; fmax = 0.0; F = speed * 60
    while True:
        st = q("load_cell=force_g&motion_report=live_position")
        zl = st["motion_report"]["live_position"][2]; d = abs(st["load_cell"]["force_g"] - base)
        fmax = max(fmax, d)
        if d > thresh:
            if hit is not None:
                break
            hit = zl
        else:
            hit = None
        if cmd > z_stop and cmd > zl - ahead:
            cmd = round(max(z_stop, cmd - chunk), 3)
            g(f"G1 Z{cmd:.3f} F{F:.0f}")
        elif cmd <= z_stop and zl <= z_stop + 1e-3:
            return None, fmax
    g("M400")
    return hit, fmax


def descend(z_start, z_stop, thresh=15.0):
    """Fast safe surface search: 0.5 mm/s pass, back off 0.4 mm, relax, 0.1 mm/s pass.
    Lift 1 mm at the end. Returns contact z (second pass) or None."""
    z1, f1 = _descend(z_start, z_stop, 0.5, thresh)
    if z1 is None:
        g(f"G1 Z{z_start:.3f} F600\nM400"); return None
    g(f"G1 Z{z1 + 0.4:.3f} F300\nM400\nG4 P400")
    z2, f2 = _descend(z1 + 0.4, z1 - 0.4, 0.1, thresh, ahead=0.06, chunk=0.02)
    g(f"G1 Z{(z2 or z1) + 1.0:.3f} F300\nM400")
    return z2


def seek_quick(z_start, z_stop, thresh=15.0, coarse=0.1, fine=0.02, relax_ms=400):
    """~4x faster classic: coarse steps without dwell (2 readings), on hit back off 0.5 mm and let
    the refill relax, then fine steps. Returns fine contact z or None."""
    g(f"G90\nG1 Z{z_start:.3f} F600\nM400\nG4 P200")
    base = force(5); z = z_start; hit = None
    while z - coarse >= z_stop - 1e-9:
        z = round(z - coarse, 3)
        g(f"G1 Z{z:.3f} F120\nM400")
        if abs(fastforce(2) - base) > thresh:
            if hit is not None:
                break
            hit = z
        else:
            hit = None
    else:
        g(f"G1 Z{z_start:.3f} F600\nM400"); return None
    top = hit + 0.5
    g(f"G1 Z{top:.3f} F300\nM400\nG4 P{relax_ms}")
    base = force(5); z = top; prev = False
    while z > hit - 0.4:
        z = round(z - fine, 3)
        g(f"G1 Z{z:.3f} F60\nM400")
        over = abs(fastforce(2) - base) > thresh
        if over and prev:
            g(f"G1 Z{z + 1.0:.3f} F300\nM400")
            return round(z + fine, 3)
        prev = over
    g(f"G1 Z{top:.3f} F300\nM400")
    return None


def touch_near(z_model, above=0.6, step=0.03, thresh=15.0, depth=1.0):
    """Fast height check when the surface is roughly known: quick move to z_model+above,
    then a short fine descent. ~5-10 s instead of ~60 s for a blind 3 mm search.
    Caller must already be above the point at a safe height (never travel low)."""
    g(f"G90\nG1 Z{z_model + above:.3f} F600\nM400\nG4 P200")
    base = force(5); z = z_model + above
    while z > z_model - depth:
        z = round(z - step, 3)
        g(f"G1 Z{z:.3f} F60\nM400\nG4 P30")
        if abs(fastforce(2) - base) > thresh:
            g(f"G1 Z{z + 0.5:.3f} F300\nM400")
            return z
    g(f"G1 Z{z_model + above:.3f} F300\nM400")
    return None


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "g":
        print(g(" ".join(sys.argv[2:])))
    elif cmd == "q":
        print(json.dumps(q(sys.argv[2] if len(sys.argv) > 2 else "toolhead=homed_axes,position&load_cell=force_g")))
    elif cmd == "snap":
        print(snap(sys.argv[2] if len(sys.argv) > 2 else "snap.jpg"))
    elif cmd == "force":
        print(force(10))
