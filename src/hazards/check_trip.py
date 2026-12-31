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

RESULTS, FLOWN = [], []


def verdict(name, ok):
    RESULTS.append((name, bool(ok)))
    return "PASS" if ok else "FAIL"


def events(t):
    return [e["event"] for e in t.log]


def in_order(t, *names):
    ev = iter(events(t))
    return all(any(e == n for e in ev) for n in names)


def line(name, t, out, ok):
    FLOWN.append(t)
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


def way_back(trip, target, start, hour, spare, W):
    keep = tr.PARAMS["old_path"]["value"]
    tr.PARAMS["old_path"]["value"] = 99.0
    t = trip()
    out = t.fly(target, start, hour)
    turn = np.argmax([e["event"] == "target" for e in t.log])
    n = sum(row[0] <= t.log[turn]["t"] for row in t.track)
    xy = np.array(t.track)[:, 1:3]
    far = np.array([np.hypot(*(xy[:n] - v).T).min() for v in xy[n:]])
    line("home on its own wheel marks", t, out, in_order(t, "target", "goes home on the old path", "in sunlight", "done")
         and np.median(far) < 0.5 and out["hits_back"] <= out["hits"] - out["hits_back"])
    print(f"  {'':<34s}half of the way back is within {np.median(far):.2f} m of the way there")

    t = trip(ground="typical")
    turn_back = t.turn_back

    def cut():
        turn_back()
        t.old = t.old[:len(t.old) // 2]
    t.turn_back = cut
    out = t.fly(target, start, hour)
    line("old path does not reach the Sun", t, out, in_order(t, "target", "goes home on a new path", "in sunlight", "done"))
    tr.PARAMS["old_path"]["value"] = keep

    weight = tr.rt.PARAMS["through"]["value"]
    tr.rt.PARAMS["through"]["value"] = 1.0
    t = trip(ground="typical")
    turned = t.turn_back

    def wall():
        turned()
        t.old = None
        r, c = divmod(t.square(*t.where), W.shape[1])
        t.router.level[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] = tr.BAD
        t.router.level[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = tr.EASY
        t.router.level[r - 2, c - 2] = tr.EASY
    t.turn_back = wall
    out = t.fly(target, start, hour)
    line("the way around is too long", t, out,
         in_order(t, "target", "crosses rocky ground, the way around is too long", "in sunlight", "done"))
    tr.rt.PARAMS["through"]["value"] = weight

    t = trip(ground="typical")
    drove, left = t.drove, [1]

    def leak(*k):
        drove(*k)
        if left and t.turned and t.driven > t.turned[0] + 60.0:
            left.pop()
            t.st.soc = t.reserve + 0.5 * t.left[t.path.index(t.square(*t.trail[-1]))]
    t.drove = leak
    t.sun_comes = lambda idx: None
    out = t.fly(target, start, hour)
    line("battery drops on the way home", t, out, in_order(t, "target", "battery low", "in sunlight", "done"))

    t = trip(ground="typical", battery=W.cap - spare + 150.0)
    long_way, turn_cost, said = [1], t.turn_cost, []

    def watch(leg, path):
        if long_way and t.driven > 60.0:
            long_way.pop()
            path = np.vstack([path, path[::-1]] * 5)
            said.append(turn_cost(leg, path))
            return said[0]
        return turn_cost(leg, path)
    t.turn_cost = watch
    out = t.fly(target, start, hour)
    line("a turn needs too much battery", t, out, said == ["battery low"] and in_order(t, "goes on", "battery low")
         and out["result"] != "lost")


def rules():
    pick, twice = [], 0
    for t in FLOWN:
        pick += [(e["event"].endswith("old path"), e["old"], e["new"]) for e in t.log if "old" in e and "new" in e]
        rocks = [(x, y) for x, y, _ in t.felt]
        twice += len(rocks) - len(set(rocks))
    limit = tr.PARAMS["old_path"]["value"]
    wrong = sum(use != (old <= limit * new + 1.0) and abs(old - limit * new) > 2.0 for use, old, new in pick)
    forced = sum(use and old > limit * new + 2.0 for use, old, new in pick)
    print(f"  old or new path home: {len(pick)} choices, {sum(u for u, _, _ in pick)} old, {wrong - forced} against the rule   "
          f"{verdict('old or new path', len(pick) > 3 and wrong == forced)}")
    print(f"  rocks hit a second time: {twice} of {sum(len(t.felt) for t in FLOWN)}   {verdict('rocks hit twice', twice == 0)}")


def homes(W, planner, make, n=60):
    rng, good, nearest, seen = np.random.default_rng(6), 0, 0, 0
    while seen < n:
        hour = float(rng.integers(0, 640))
        home = planner.view_at(hour)["home"].ravel()
        cells = np.flatnonzero(np.isfinite(home) & (home > 150.0) & (home < 900.0))
        if cells.size == 0:
            continue
        t = make()
        t.st.t, cell, lit = hour, int(rng.choice(cells)), []
        for router in (t.router, tr.rt.Router(planner)):
            path = router.way_home(cell, t.hour(), W.cap, t.reserve)["path"]
            if path is None:
                break
            metres = sum(math.dist(t.centre(a), t.centre(b)) for a, b in zip(path[:-1], path[1:]))
            arrive = hour + 1.15 * metres / load_p("v_drive") / 3600.0
            lit.append(W.charging(path[-1], arrive) and W.charging(path[-1], arrive + 2.0))
        if len(lit) == 2:
            seen += 1
            good += lit[0]
            nearest += lit[1]
    print(f"  sunlight still there on arrival: {good} of {n} chosen homes, {nearest} of {n} without looking ahead   "
          f"{verdict('sunlight on arrival', good >= 0.9 * n and good > nearest)}")


def sleeping(W, planner, make, n=40):
    rng, cells, seen, low, empty = np.random.default_rng(9), np.flatnonzero(planner.terr["passable"]), 0, W.cap, 0
    for _ in range(4000):
        if seen >= n:
            break
        t = make(ground="typical", battery=float(rng.uniform(0.5, 1.0)) * W.cap)
        t.st.t = float(rng.uniform(0.0, 600.0))
        lit = cells[t.power_ahead(cells, [0.0])[0] >= tr.charge_power()]
        if not lit.size:
            continue
        for cell in rng.choice(lit, 10):
            if not t.stays_lit(int(cell)) and t.safe_here(int(cell)):
                t.where, dark = t.centre(int(cell)), False
                for k in range(200):
                    t.rest(1.0, True)
                    if k > 24 and not dark:
                        break
                    sun = W.charging(int(cell), t.st.t)
                    if dark and sun:
                        break
                    dark = dark or not sun
                seen, low = seen + 1, min(low, t.st.min_soc)
                empty += t.st.min_soc <= t.reserve
                break
    print(f"  sleeps until the Sun is back: {seen} places, lowest battery {low:.0f} Wh, {empty} ran out   "
          f"{verdict('sleeping until the Sun is back', seen > 0 and empty == 0)}")


def always_ends(W, planner, make, n=25):
    rng, cells, seen, stuck = np.random.default_rng(7), np.flatnonzero(planner.terr["passable"]), 0, 0
    while seen < n:
        hour = float(rng.uniform(0.0, 640.0))
        t = make(ground="typical")
        t.st.t = hour
        P = t.power_ahead(cells, np.arange(0.0, 7.0)) >= tr.charge_power()
        edge = cells[P[0] & ~P.all(axis=0)]
        if not edge.size:
            continue
        cell, seen = int(rng.choice(edge)), seen + 1
        say = t.say

        def count(event, **more):
            say(event, **more)
            same = [e for e in t.log[-40:] if e["t"] == t.st.t and e["driven"] == t.log[-1]["driven"]]
            if len(same) >= 40:
                raise RuntimeError("no time passes")
        t.say = count
        t.reached = True
        try:
            t.fly(cell, cell, hour)
        except RuntimeError:
            stuck += 1
    print(f"  sunlight about to end: {seen} trips, {stuck} never end   {verdict('trips always end', stuck == 0)}")


def giving_up(W, planner, make, n=40):
    rng, wrong, seen, charged, full = np.random.default_rng(5), 0, 0, 0, W.cap
    floor = tr.rt.floor_Wh(full)
    ok = np.flatnonzero(planner.terr["passable"])
    for _ in range(50 * n):
        if seen >= n:
            break
        t = make()
        ro, hour = t.router, float(rng.integers(0, 640))
        ro.mark(rng.choice(ok, ok.size // 10), tr.rt.CAREFUL)
        home = planner.view_at(hour)["home"].ravel()
        near = np.flatnonzero(np.isfinite(home) & (home > 20.0) & (home < 900.0))
        if near.size < 2:
            continue
        start = int(rng.choice(near))
        r, c = np.divmod(near, W.shape[1])
        close = near[np.hypot(r - start // W.shape[1], c - start % W.shape[1]) < 40]
        target = int(close[np.argsort(home[close])[int(rng.uniform(0.6, 1.0) * close.size)]])
        battery = float(rng.uniform(0.6, 0.85)) * full
        plan = ro.plan(start, target, hour, battery, full, t.reserve)
        if plan["action"] == "go":
            continue
        seen += 1
        charged += plan["action"] == "charge"
        if plan["action"] == "charge":
            continue
        lit = np.flatnonzero(ro.costs(hour)[4] & (ro.level != tr.BAD))
        far = ro.reach(start, hour)[lit]
        for v in lit[np.argsort(far)[:15]]:
            if far[lit == v][0] <= battery - t.reserve and ro.new_route(v, target, hour, full, floor)["action"] == "go":
                wrong += 1
                break
    print(f"  short of battery: {seen} cases, {charged} charge first, {seen - charged} give up, {wrong} wrong   "
          f"{verdict('gives up only when charging cannot help', seen >= n and charged and wrong == 0)}")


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

    way_back(trip, target, start, hour, spare, W)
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

    t = trip(ground="typical", battery=0.2 * W.cap + 0.6 * planner.view_at(hour)["home"].flat[cell])
    r, c = divmod(cell, W.shape[1])
    t.router.level[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = tr.BAD
    t.router.level[r, c] = 0
    t.sun_comes = t.sun_near = lambda idx: None
    out = t.fly(cell, cell, hour)
    line("closed in, battery nearly empty", t, out,
         in_order(t, "tries for sunlight with the last battery over rocky ground", "in sunlight"))

    # a ring of rocks with no gap around the rover
    t = trip(ground="typical")
    r, c = divmod(cell, W.shape[1])
    t.router.level[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = tr.BAD
    t.router.level[r, c] = 0
    t.sun_comes = t.sun_near = lambda idx: None
    x, y = t.centre(cell)
    t.felt = [(x + 4.0 * math.cos(a), y + 4.0 * math.sin(a), 0.5) for a in np.linspace(0.0, 2.0 * math.pi, 60)]
    out = t.fly(cell, cell, hour)
    line("ring of rocks without a gap", t, out, in_order(t, "stuck", "in sunlight") and out["result"] != "lost")
    FLOWN.pop()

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
    rules()
    sleeping(W, planner, trip)
    always_ends(W, planner, trip)
    homes(W, planner, trip)
    giving_up(W, planner, trip)
    charging_places(W, planner, trip)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n  {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + "".join(f"\n  FAIL  {n}" for n in bad) + "\n")


if __name__ == "__main__":
    main()