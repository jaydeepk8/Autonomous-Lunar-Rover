import sys
sys.path.insert(0, "src/hazards")
sys.path.insert(0, "src/mdp")

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
import numpy as np

import trip as tr
from practice import FIRST, LEG, blocks, practice
from sight import Sight
from test_drives import SHARES, text
from trip import GROUND

RAW, TABLE = "results/practice_trips.jsonl", "results/chances.json"
SPREAD = (10, 25, 50, 75, 90)
_W = {}


def init_worker():
    world, planner, base = tr.inputs()
    _W["all"] = world, planner, base, Sight()


def one(i):
    t0 = time.time()
    try:
        row = practice(*_W["all"], i)
    except Exception:
        row = dict(i=i, error=traceback.format_exc()[-900:])
    row["seconds"] = round(time.time() - t0, 1)
    return row


def load():
    rows = {}
    if os.path.exists(RAW):
        with open(RAW) as f:
            for s in f:
                try:
                    r = json.loads(s)
                except ValueError:
                    continue
                if "error" not in r:
                    rows[r["i"]] = r
    return rows


def rate(top, bottom, per=1.0, times=2000):
    # a ratio of sums over trips, with its 95% range over trips
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    pick = np.random.default_rng(3).integers(0, len(top), (times, len(top)))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = per * top[pick].sum(axis=1) / bottom[pick].sum(axis=1)
        value = per * top.sum() / bottom.sum()
    v = v[np.isfinite(v)]
    return dict(value=float(value), ci95=[float(x) for x in np.percentile(v, (2.5, 97.5))] if len(v) else [np.nan, np.nan])


def measure(rows):
    legs = [[dict(zip(LEG, v)) for v in r["legs"]] for r in rows]
    normal = [[v for v in t if v["careful"]] for t in legs]
    there = [[v for v in t if v["aim"] == "target"] for t in normal]
    back = [[v for v in t if v["aim"] == "home"] for t in normal]
    creep = [[v for v in t if not v["careful"]] for t in legs]

    def total(trips, key, where=lambda v: True):
        return [sum(v[key] for v in t if where(v)) for t in trips]

    def count(trips, where):
        return [sum(where(v) for v in t) for t in trips]

    def ground(v):
        return v["end"] in GROUND
    stops = [blocks(r) for r in rows]
    flat = [b for t in stops for b in t]
    go = [b for b in flat if b["next"] == "go"]
    out = dict(trips=len(rows), first=FIRST, km=sum(map(sum, (total(legs, "driven"),))) / 1000.0, blocks=len(flat))
    out["blocked_per_km"] = dict(
        there=rate(count(there, ground), total(there, "done_m"), 1000.0),
        home=rate(count(back, ground), total(back, "done_m"), 1000.0))
    out["blocked_by_share"] = {}
    for share in SHARES:
        part = [k for k, r in enumerate(rows) if r["share"] == share]
        if part:
            out["blocked_by_share"][str(share)] = rate([count(there, ground)[k] for k in part],
                                                       [total(there, "done_m")[k] for k in part], 1000.0)
    n = [len(t) for t in stops]
    out["after_block"] = {
        "go": rate([sum(b["next"] == "go" for b in t) for t in stops], n),
        "charge": rate([sum(b["next"] == "charge" for b in t) for t in stops], n),
        "too rocky": rate([sum(b["reason"] == "target is too rocky" for b in t) for t in stops], n),
        "no way": rate([sum(str(b["reason"]).startswith("no way") and b["next"] not in ("go", "charge") for b in t) for t in stops], n),
        "battery": rate([sum(b["reason"] == "not enough battery" and b["next"] not in ("go", "charge") for b in t) for t in stops], n)}
    out["longer"] = dict(percent=SPREAD, metres=np.percentile([b["more_m"] for b in go], SPREAD).round(1).tolist() if go else None,
                         Wh=np.percentile([b["more_Wh"] for b in go], SPREAD).round(1).tolist() if go else None,
                         mean_m=float(np.mean([b["more_m"] for b in go])) if go else None,
                         mean_Wh=float(np.mean([b["more_Wh"] for b in go])) if go else None)
    moving = [[v for v in t if v["done_m"] > 0] for t in normal]
    out["driven_per_planned"] = rate(total(normal, "driven"), total(normal, "done_m"))
    out["driven_per_planned_free"] = rate(total(moving, "driven", lambda v: not ground(v)),
                                          total(moving, "done_m", lambda v: not ground(v)))
    out["battery_per_planned"] = rate(total(normal, "used_Wh"), total(normal, "plan_Wh"))
    out["ways"] = {name: dict(use=rate(total(w, "used_Wh"), total(w, "plan_Wh")), driven=rate(total(w, "driven"), total(w, "done_m")),
                              metres_per_hour=rate(total(w, "done_m"), total(w, "hours"))) for name, w in (("there", there), ("home", back))}
    out["speed"] = rate(total(normal, "driven"), total(normal, "hours"), 1.0 / 3600.0)
    out["slow_share"] = rate(total(normal, "slow_m"), total(normal, "driven"), 100.0)
    out["hits_per_km"] = dict(normal=rate(total(normal, "hits"), total(normal, "driven"), 1000.0),
                              creeping=rate(total(creep, "hits"), total(creep, "driven"), 1000.0) if sum(total(creep, "driven")) else None)
    out["faults"] = dict(seen=int(sum(r["out"]["faults"] for r in rows)), expected=float(sum(map(sum, (total(legs, "risk"),)))))
    ends = [r["out"] for r in rows]
    out["results"] = dict(reached=rate([o["reached"] for o in ends], np.ones(len(rows)), 100.0),
                          lost=int(sum(o["result"] == "lost" for o in ends)), reasons={})
    for o in ends:
        why = "reached" if o["reached"] else o["result"] if o["result"] == "lost" else o["reason"] or o["result"]
        out["results"]["reasons"][why] = out["results"]["reasons"].get(why, 0) + 1
    return out


def show(o):
    print(f"\nCHANCES FROM {o['trips']} PRACTICE TRIPS, {o['km']:.0f} km, none of them is a test drive\n")

    def line(name, m, digits=1, unit=""):
        print(f"  {name:<46s}{text(m, digits, unit) if m else '-':>24s}")
    line("ground stops the rover, per planned km, going", o["blocked_per_km"]["there"])
    line("ground stops the rover, per planned km, home", o["blocked_per_km"]["home"])
    for s, m in o["blocked_by_share"].items():
        line(f"  going, {float(s):.0%} of the ground rocky", m)
    print(f"\n  after such a stop ({o['blocks']} cases)")
    for name, key in (("a new way to the target", "go"), ("charges first", "charge"), ("target itself is too rocky", "too rocky"),
                      ("no way left", "no way"), ("battery is not enough any more", "battery")):
        m = o["after_block"][key]
        line("  " + name + ", %", dict(value=100 * m["value"], ci95=[100 * v for v in m["ci95"]]), 0)
    if o["longer"]["metres"]:
        print("\n  how much longer the new way is        " + "".join(f"{v:>8d}%" for v in o["longer"]["percent"]) + "    mean")
        print("    metres                              " + "".join(f"{v:9.0f}" for v in o["longer"]["metres"]) + f"{o['longer']['mean_m']:8.0f}")
        print("    battery there and back, Wh          " + "".join(f"{v:9.0f}" for v in o["longer"]["Wh"]) + f"{o['longer']['mean_Wh']:8.0f}")
    print()
    line("metres driven per planned metre", o["driven_per_planned"], 2)
    line("  same, drives that were not stopped", o["driven_per_planned_free"], 2)
    line("battery used per planned Wh, without faults", o["battery_per_planned"], 2)
    for name, key in (("going", "there"), ("home", "home")):
        line(f"  same, {name}", o["ways"][key]["use"], 2)
        line(f"planned metres made per hour, {name}", o["ways"][key]["metres_per_hour"], 0)
    line("speed while driving, m/s", o["speed"], 3)
    line("slow careful driving, %", o["slow_share"], 0)
    line("tall rocks hit per km, normal", o["hits_per_km"]["normal"])
    line("tall rocks hit per km, creeping", o["hits_per_km"]["creeping"], 0)
    print(f"\n  faults: {o['faults']['seen']} seen, {o['faults']['expected']:.0f} expected from the fault model")
    print(f"  target reached {text(o['results']['reached'], 0, '%')}, lost {o['results']['lost']}")
    for why, n in sorted(o["results"]["reasons"].items(), key=lambda v: -v[1]):
        print(f"    {why:<32s}{n:4d}")
    print("\n  [ ] = 95% range over trips\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, default=120)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--report", action="store_true", help="only print the numbers")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    rows, want = load(), range(FIRST, FIRST + a.trips)
    todo = [] if a.report else [i for i in want if i not in rows]
    failed = 0
    if todo:
        workers = min(a.workers or max(1, min(6, (os.cpu_count() or 2) - 1)), len(todo))
        print(f"\n  {len(todo)} practice trips to fly, {len(rows)} done before, {workers} at a time", flush=True)
        t0 = time.time()
        with mp.Pool(workers, initializer=init_worker) as pool, open(RAW, "a") as f:
            for n, r in enumerate(pool.imap_unordered(one, todo), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if "error" in r:
                    failed += 1
                    print(f"  trip {r['i']} FAILED\n{r['error']}", flush=True)
                    continue
                rows[r["i"]] = r
                left = (time.time() - t0) / n * (len(todo) - n) / 60.0
                print(f"  {n:3d}/{len(todo)}  trip {r['i']}  {r['out']['result']:<24s}{r['out']['driven']:6d} m{r['seconds']:6.0f} s"
                      f"   about {left:.0f} min left", flush=True)
    use = [rows[i] for i in sorted(rows) if i in want]
    if not use:
        sys.exit("no practice trips flown yet")
    out = measure(use)
    show(out)
    if failed:
        print(f"  {failed} trips FAILED, run it again to retry them\n")
    with open(TABLE, "w") as f:
        json.dump(out, f, indent=1)
    print(f"  wrote {TABLE}\n")


if __name__ == "__main__":
    main()
