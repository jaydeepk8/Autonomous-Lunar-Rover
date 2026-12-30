import sys
sys.path.insert(0, "src/hazards")

import argparse
import math
import numpy as np

import ground as gr
import trip as tr
from loads import p as load_p
from sight import Sight
from trip import Trip, easy_start, pick_target

RESULTS = []


def verdict(name, ok):
    RESULTS.append((name, bool(ok)))
    return "PASS" if ok else "FAIL"


def events(t):
    return [e["event"] for e in t.log]


def in_order(t, *names):
    ev = iter(events(t))
    return all(any(e == n for e in ev) for n in names)


def line(name, t, out, ok):
    print(f"  {name:<34s}{out['result']:<24s}{out['driven']:6d} m{out['hours']:7.1f} h{out['battery_min']:7d} Wh   "
          f"{verdict(name, ok)}")


def energy(t):
    # shadow only: idle, lights and rolling, written out again
    a = np.array(t.track)
    g, m, mu, eta = (load_p(k) for k in ("g_moon", "m_rover", "mu_roll", "eta_drive"))
    want = got = 0.0
    for p0, p1 in zip(a[:-1], a[1:]):
        d = math.hypot(p1[1] - p0[1], p1[2] - p0[2])
        if p1[4] or p0[4] or not 0.0 < d < 0.4 or not 0.0 < p1[0] - p0[0] < d / 0.1 / 3600:
            continue
        r, c = divmod(t.square(p1[1], p1[2]), t.w.shape[1])
        rise = math.atan((t.slope[0][r, c] * (p1[1] - p0[1]) + t.slope[1][r, c] * (p1[2] - p0[2])) / d)
        hours = p1[0] - p0[0]
        want += (load_p("P_avionics") + load_p("P_heater_shadow") + load_p("P_light") * p1[5]) * hours
        want += max(m * g * (math.sin(rise) + mu * math.cos(rise)), 0.0) * d / eta / 3600.0
        got += p0[3] - p1[3]
    return got, want


def charging_places(W, planner, make, n=60):
    rng, good, nearest, seen = np.random.default_rng(3), 0, 0, 0
    t = make()
    while seen < n:
        hour = float(rng.integers(0, 640))
        home = planner.view_at(hour)["home"].ravel()
        cells = np.flatnonzero(np.isfinite(home) & (home < 300.0))
        if cells.size == 0:
            continue
        cell, battery = int(rng.choice(cells)), 0.5 * W.cap
        target = int(rng.choice(np.flatnonzero(np.isfinite(home) & (home < 200.0))))
        t.st.t = hour
        ends = []
        for fill in (t.fill, None):
            r = t.router.plan(cell, target, hour, battery, W.cap, t.reserve, fill)
            if r["action"] != "charge":
                break
            t.st.t, t.st.soc, t.where = hour, battery, t.centre(r["path"][-1])
            while W.charging(r["path"][-1], t.st.t) and t.st.soc < tr.p("charge_to") * W.cap:
                t.rest(0.25, False)
            ends.append(t.st.soc >= tr.p("charge_to") * W.cap)
            t.st.t = hour
        if len(ends) == 2:
            seen += 1
            good += ends[0]
            nearest += ends[1]
    ok = good >= 0.9 * n and good > nearest
    print(f"  battery full before the shadow comes: {good} of {n} chosen places, {nearest} of {n} without looking ahead   "
          f"{verdict('charging places', ok)}")


def main(world=None, planner=None, base_fn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", type=float, default=360.0)
    a = ap.parse_args()
    if world is None:
        world, planner, base_fn = tr.inputs()
    sight, W, hour = Sight(), world, a.hour
    start, target = pick_target(planner, hour)
    seed = easy_start(W, start, 1, 0.3)
    keep_drive, keep_areas = tr.PARAMS["can_drive"]["value"], gr.rocky_areas

    def trip(**kw):
        ground = kw.pop("ground", "patchy")
        return Trip(W, planner, ground, 0.3, seed, base_fn, sight, faults=False, record=True, **kw)

    print(f"\nTRIPS, t = {hour:.0f} h")
    print(f"  {'':<34s}{'result':<24s}{'driven':>8s}{'time':>9s}{'lowest battery':>15s}")

    t = trip(ground="typical")
    out = t.fly(target, start, hour)
    line("easy ground", t, out, out["result"] == "done" and out["battery_min"] >= t.floor)
    got, want = energy(t)

    t = trip()
    out = t.fly(target, start, hour)
    line("rocky areas on the way", t, out, out["result"] == "done" and out["battery_min"] >= t.floor
         or out["reason"] is not None and out["result"] != "lost")

    ro = t.router
    stops = sum(e["event"] in tr.GROUND for e in t.log)
    ro.mark(np.flatnonzero(ro.closed), tr.EASY)
    print(f"  {'squares stay closed after a stop':<34s}{stops} stops, {int(ro.closed.sum())} closed squares, "
          f"{int((ro.level[ro.closed] != tr.BAD).sum())} opened again   "
          f"{verdict('squares stay closed', ro.closed.sum() == stops and (ro.level[ro.closed] == tr.BAD).all())}")

    t = trip(battery=0.72 * W.cap)
    out = t.fly(target, start, hour)
    line("starts with a low battery", t, out, in_order(t, "charging", "charged", "goes on") and out["result"] != "lost"
         and all(e["battery"] >= 0.97 * W.cap for e in t.log if e["event"] == "charged"))

    tr.PARAMS["can_drive"]["value"] = 0.0
    spare = trip().router.plan(start, target, hour, W.cap, W.cap, 0.2 * W.cap)["spare"]
    t = trip(ground="typical", battery=W.cap - spare + 80.0)
    t.fault_at = [0.6 * 40.0 * len(t.router.plan(start, target, hour, W.cap, W.cap, 0.2 * W.cap)["path"])]
    out = t.fly(target, start, hour)
    line("battery gets low on the way", t, out,
         in_order(t, "goes on", "fault, waits here", "goes to charge", "charging", "charged", "goes on", "target")
         and out["result"] == "done")

    # something takes battery while driving
    t = trip(ground="typical")
    drove, left = t.drove, [spare + 500.0]

    def leak(*k):
        drove(*k)
        if left and t.driven > 300.0:
            t.st.soc -= left.pop()
    t.drove = leak
    out = t.fly(target, start, hour)
    line("battery drops while driving", t, out, in_order(t, "goes on", "battery low", "goes to charge", "charged", "target")
         and out["result"] == "done")

    tr.PARAMS["can_drive"]["value"] = 1.0
    t = trip(ground="typical")
    t.fault_at = [250.0]
    out = t.fly(target, start, hour)
    line("fault, wheels still work", t, out, in_order(t, "fault, drives to sunlight", "in sunlight", "goes on")
         and out["result"] == "done")
    tr.PARAMS["can_drive"]["value"] = keep_drive

    t = trip(ground="typical")
    out = t.fly(target, start, hour, fail_lamps_at=250.0)
    line("headlights fail in the dark", t, out, in_order(t, "headlights failed", "drives back on its own track", "in sunlight")
         and out["result"] == "home without the target")

    gx, gy = t.centre(target)
    gr.rocky_areas = lambda *k: np.array([[gx, gy, 90.0, 1.0]])
    t = trip()
    out = t.fly(target, start, hour)
    gr.rocky_areas = keep_areas
    line("target inside a very rocky area", t, out, not out["reached"] and out["result"] == "home without the target")

    look = trip()
    look.st.t = hour
    cells = np.flatnonzero(planner.terr["passable"])
    P = look.power_ahead(cells, np.arange(0.0, 60.0, 0.5)) >= tr.charge_power()
    first = np.where(P.any(axis=0), P.argmax(axis=0) * 0.5, np.inf)
    away = np.where(np.isfinite(planner.view_at(hour)["home"].ravel()[cells]), planner.view_at(hour)["home"].ravel()[cells], 0.0)

    soon = cells[(first > 3.0) & (first < 24.0) & (away > 60.0)]
    if soon.size:
        cell = int(soon[soon.size // 2])
        t = trip(ground="typical", lamps=False)
        out = t.fly(cell, cell, hour)
        line("no headlights, Sun comes later", t, out, in_order(t, "sleeps until the Sun comes", "done") and out["driven"] < 1)

    late = cells[np.isinf(first) & (away > 20.0) & (away < 90.0)]
    if late.size:
        cell = int(late[late.size // 2])
        t = trip(ground="typical", lamps=False)
        t.sun_comes = lambda idx: None
        out = t.fly(cell, cell, hour)
        line("no headlights, Sun never comes", t, out, in_order(t, "creeps to sunlight in the dark", "in sunlight", "done"))

    cell = int(cells[(away > 60.0) & (away < 200.0) & (first > 6.0)][0])
    t = trip(ground="typical")
    r, c = divmod(cell, W.shape[1])
    t.router.level[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = tr.BAD
    t.router.level[r, c] = 0
    t.sun_comes = lambda idx: None
    out = t.fly(cell, cell, hour)
    line("closed in by rocky ground", t, out, in_order(t, "creeps to sunlight over rocky ground", "in sunlight")
         and out["result"] == "home without the target")

    t = trip(ground="typical")
    x, y = t.centre(start)
    g = gr.build(np.array([[x, y], [x + 40.0, y]]), "typical", 1.0, seed, base_fn, 0.3)
    r, c = np.array(np.nonzero(gr.blocked_for_rover(g["hazard"], g["res"]) & (g["dist"] < 12.0)))[:, 0]
    keep = t.centre
    t.centre = lambda idx: (g["x0"] + c * g["res"], g["y0"] - r * g["res"]) if t.driven == 0 and idx == start else keep(idx)
    out = t.fly(target, start, hour)
    line("planned start is on a rock", t, out, out["reached"] and "stuck" not in events(t))

    print(f"\n  energy in shadow: battery {got:.1f} Wh, formula {want:.1f} Wh   "
          f"{verdict('energy', want > 50 and abs(got / want - 1) < 0.02)}")
    charging_places(W, planner, trip)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n  {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + "".join(f"\n  FAIL  {n}" for n in bad) + "\n")


if __name__ == "__main__":
    main()
