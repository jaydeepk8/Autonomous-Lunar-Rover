import sys
sys.path.insert(0, "src/hazards")

import argparse
import json
import math
import os
import time
import numpy as np

import test_drives as td
import trip as tr
from export import OUT, SAME, middle
from live import Planner
from mdp_trip import MdpTrip

DONE = "results/compare_test.jsonl"


def ride(planner, i, hours=0.0):
    hour, start, target, _ = td.pick(planner.world, planner.planner, i)
    planner.begin(target, start, hour, td.SHARES[i % len(td.SHARES)], i + 1)
    return watch(planner, hours)


def watch(planner, hours=0.0):
    t, rows, tiles, waits, n, t0, first = planner.trip, [], [], None, 0, time.time(), None
    t.hours = hours
    while True:
        while t.parts.empty():
            if t.error:
                sys.exit(f"  the trip stopped: {t.error}")
            time.sleep(0.02)
        part, pack = t.parts.get()
        first = first or time.time() - t0
        n += 1
        got = {}
        for (name, a), raw in zip(pack.list.items(), pack.parts):
            size = math.prod(a["shape"])
            got[name] = np.frombuffer(raw, "<" + a["type"], size).reshape(a["shape"])
        rows.append(got["track"])
        tiles += map(tuple, got["tile_at"][:, :2].tolist())
        if "waiting" in part:
            waits = part["waiting"]["stays"]
            t.go.set()
        if part["done"]:
            return part["out"], np.concatenate(rows), tiles, waits, n, first, time.time() - t0


def alone(planner, i):
    # the same trip flown without the page
    if os.path.exists(DONE):
        with open(DONE) as f:
            for r in map(json.loads, f):
                if (r["i"], r["rover"]) == (i, "mdp") and "out" in r:
                    return r["out"]
    w, pl, share = planner.world, planner.planner, td.SHARES[i % len(td.SHARES)]
    hour, start, target, _ = td.pick(w, pl, i)
    return MdpTrip(w, pl, "patchy", share, tr.easy_start(w, start, i + 1, share), planner.base, planner.sight).fly(target, start, hour)


def chosen(planner):
    # places at several hours: does the trip start in sunlight that lasts, how long does the choice take
    rng, good, took, says = np.random.default_rng(5), True, [], []
    for hour in (100.0, 300.0, 514.0, 620.0):
        cells = np.flatnonzero(planner.places(hour))
        for cell in rng.choice(cells, min(3, len(cells)), replace=False):
            t0 = time.time()
            found = planner.check(int(cell), hour)
            took.append(time.time() - t0)
            says.append(found["ok"])
            if found["ok"]:
                t = tr.Trip(planner.world, planner.planner, faults=False)
                t.st.t = hour
                good &= t.safe_here(found["start"])
    print(f"\n  places      {len(says)} chosen, the rover would go to {sum(says)}, every start has lasting sunlight: "
          f"{'yes' if good else 'NO'}, one answer took {np.median(took):.1f} s, at most {max(took):.1f} s", flush=True)
    return good


def onward(planner, events=False):
    # a second target from the place where the first trip ended
    old = planner.trip
    old.name, stood, had, rocks = "old", old.where, old.st.soc, set(old.tiles)
    r = planner.stay()
    battery, need, ok, _ = planner.onward(r["hour"])
    cells = np.flatnonzero(ok)
    far = np.array([math.dist(old.centre(c), stood) for c in cells])
    order = need[cells] if events else np.where(far > 250.0, far, np.inf)
    for cell in cells[np.argsort(order)][::max(len(cells) // 40, 1) if events else 1]:
        found = planner.check_onward(int(cell), r["hour"])
        if found["ok"] and found["metres"] > 300.0:
            break
    else:
        return print("  next target  nothing in reach from there") or True
    print(f"  next target  {math.dist(old.centre(cell), stood):.0f} m away, the way there is {found['metres']:.0f} m", flush=True)
    planner.begin(int(cell), found["start"], r["hour"], luck=1, onward=True)
    t = planner.trip
    out, rows, tiles, *_ = watch(planner)
    mx, my = middle(planner.world)
    jump = math.hypot(rows[0, 1] + mx - stood[0], rows[0, 2] + my - stood[1])
    good = jump < 0.01 and abs(rows[0, 3] - battery) < 0.01 and (t.seed, t.share) == (old.seed, old.share)
    print(f"  next target  charged {had:.0f} to {battery:.0f} Wh in {r['hour'] - r['begin']:.1f} h, then {out['result']}, {out['driven']} m, "
          f"{out['hits']} hits, starts {jump:.2f} m from where it stood, {len(rocks & set(map(tuple, t.tiles)))} ground tiles seen before"
          + ("" if good else "   WRONG"), flush=True)
    if events:
        tr.show(t, out)
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--next", type=int, default=None, help="only the next target after this trip, with all its events")
    a = ap.parse_args()
    trips, good = a.trips, True
    if trips is None:
        with open(os.path.join(a.out, "trips.json")) as f:
            trips = [c["trip"] for c in json.load(f)][:3]
    planner = Planner()
    saves, planner.planner.starts = planner.planner.starts, None
    if a.next is not None:
        ride(planner, a.next, 1.0)
        planner.planner.starts = saves
        onward(planner, True)
        planner.end()
        return
    stay = None
    for i in trips:
        saved = alone(planner, i)
        out, rows, tiles, waits, n, first, took = ride(planner, i)
        diff = [f"{k} {out[k]}, was {saved[k]}" for k in SAME if out[k] != saved[k]]
        whole = len(set(tiles)) == len(tiles) and (np.diff(rows[:, 0]) >= -1e-4).all() and abs(rows[-1, 3] - out["battery_end"]) <= 1.0
        good &= not diff and whole
        print(f"  trip {i:2d}  {out['result']}, {out['driven']} m in {n} parts, first after {first:.1f} s, all after {took:.0f} s, "
              + ("same as without the page" if not diff else "DIFFERENT: " + ", ".join(diff)) + ("" if whole else ", parts do NOT fit"), flush=True)
        safe = [w for w in waits or [] if w["safe"] and w["hours"] > 0]
        if stay is None and safe:
            stay = i, safe[0], saved
    if stay:
        i, w, saved = stay
        out, *_ = ride(planner, i, float(w["hours"]))
        left = next(e["battery"] for e in planner.trip.log if e["event"] == "leaves the target")
        ok = out["reached"] and abs(left - w["battery"]) <= 1.0
        good &= ok
        print(f"  trip {i:2d}  with {w['hours']} h at the target: {out['result']}, battery after the stay {left} Wh, "
              f"said {w['battery']:.0f} Wh, at the end {out['battery_end']}, was {saved['battery_end']}" + ("" if ok else "   WRONG"))
    planner.planner.starts = saves
    planner.planner.departs.clear()
    good &= onward(planner)
    good &= chosen(planner)
    planner.end()
    print("\n  ALL GOOD" if good else "\n  SOMETHING IS WRONG, see above")


if __name__ == "__main__":
    main()
