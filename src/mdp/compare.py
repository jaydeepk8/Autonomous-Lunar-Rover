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

import hard
import test_drives as td
import trip as tr
from mdp_trip import FreeRules, MdpTrip
from practice import FIRST
from sight import Sight
from solver import p as solver_p

OLD = dict(practice=("results/practice_trips.jsonl", "out"), test=("results/test_drives.jsonl", "sees"))
# first trip, number of trips, rovers, the first one is what the others are compared with
SETS = dict(practice=(FIRST, 40, ("rules", "mdp", "rules80")), test=(0, 99, ("rules", "mdp", "rules80")),
            hard=(3000, 40, ("rules50", "mdp", "rules80")), hardtest=(2000, 99, ("rules50", "mdp", "rules80")))
TITLE = dict(practice="PRACTICE TRIPS", test="TEST TRIPS", hard="HARD PRACTICE TRIPS", hardtest="HARD TEST TRIPS")
RAW, TABLE = "results/compare_{}.jsonl", "results/compare_{}.json"
ROVERS = dict(rules=(tr.Trip, {}), mdp=(MdpTrip, {}), rules50=(FreeRules, dict(budget=0.5)), rules80=(FreeRules, dict(budget=0.8)))
NAMES = dict(rules="Rules", mdp="MDP", rules50="Rules, 50% battery", rules80="Rules, 80% battery")
_W = {}


def init_worker():
    _W["world"], _W["planner"], _W["base"] = tr.inputs()
    _W["sight"] = Sight()


def one(job):
    which, i, name = job
    t0, row = time.time(), dict(i=i, rover=name)
    try:
        kind, more = ROVERS[name]
        world, planner, share = _W["world"], _W["planner"], td.SHARES[i % len(td.SHARES)]
        hour, start, target, _ = (hard if which.startswith("hard") else td).pick(world, planner, i)
        t = kind(world, planner, "patchy", share, tr.easy_start(world, start, i + 1, share), _W["base"], _W["sight"], **more)
        row["out"] = t.fly(target, start, hour)
        if name == "mdp":
            row["choices"] = t.choices
    except Exception:
        row["error"] = traceback.format_exc()[-900:]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def read(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for s in f:
                try:
                    rows.append(json.loads(s))
                except ValueError:
                    continue
    return [r for r in rows if "error" not in r]


def load(which):
    path, key = OLD.get(which, ("", ""))
    got = {(r["i"], "rules"): r[key] for r in read(path) if key in r}
    got.update({(r["i"], r["rover"]): r["out"] for r in read(RAW.format(which))})
    return got


def summary(got, trips, rovers):
    n, out = len(trips), dict(trips=len(trips))
    for name in rovers:
        o = [got[i, name] for i in trips]
        v = {k: np.array([float(r[k]) for r in o]) for k in ("reached", "driven", "hits", "used", "hours", "battery_min", "new_routes")}
        lost = np.array([r["result"] == "lost" for r in o], float)
        ends = {}
        for r in o:
            why = "reached" if r["reached"] and r["result"] != "lost" else r["result"] if r["result"] == "lost" else r["reason"] or r["result"]
            ends[why] = ends.get(why, 0) + 1
        out[name] = dict(
            reached=td.measure(lambda i, v=v: 100.0 * v["reached"][i].mean(), n), lost=int(lost.sum()),
            score=td.measure(lambda i, v=v, x=lost: 100.0 * (v["reached"][i] - solver_p("loss") * x[i]).mean(), n),
            hits_per_km=td.measure(lambda i, v=v: 1000.0 * v["hits"][i].sum() / v["driven"][i].sum(), n),
            hits=int(v["hits"].sum()), km=float(v["driven"].sum() / 1000.0), used=td.measure(lambda i, v=v: v["used"][i].mean(), n),
            hours=td.measure(lambda i, v=v: v["hours"][i].mean(), n), battery_min=float(v["battery_min"].min()),
            deep=int((v["battery_min"] < 0.7 * 5420).sum()), ends=ends)
        if name != rovers[0]:
            base = np.array([float(got[i, rovers[0]]["reached"]) for i in trips])
            d = v["reached"] - base
            out[name]["more_reached"] = td.measure(lambda i, d=d: 100.0 * d[i].mean(), n)
            out[name]["won"], out[name]["missed"] = int((d > 0).sum()), int((d < 0).sum())
    return out


def show(o, which, rovers):
    print(f"\n{TITLE[which]}, {o['trips']} trips, each flown by every rover\n")
    print(f"  {'':<32s}" + "".join(f"{NAMES[k]:>22s}" for k in rovers))

    def line(name, f):
        print(f"  {name:<32s}" + "".join(f"{f(o[k]):>22s}" for k in rovers))
    line("target reached, %", lambda v: td.text(v["reached"], 0))
    line(f"against {NAMES[rovers[0]]}, %", lambda v: td.text(v["more_reached"], 0) if "more_reached" in v else "-")
    line("  reached, the first did not", lambda v: str(v["won"]) if "won" in v else "-")
    line("  not reached, the first did", lambda v: str(v["missed"]) if "missed" in v else "-")
    line("rovers lost", lambda v: str(v["lost"]))
    line(f"score, a loss is -{solver_p('loss'):.0f} targets", lambda v: td.text(v["score"], 0))
    line("tall rocks hit per km", lambda v: td.text(v["hits_per_km"]))
    line("driven, km", lambda v: f"{v['km']:.1f}")
    line("battery used per trip, Wh", lambda v: td.text(v["used"], 0))
    line("hours per trip", lambda v: td.text(v["hours"], 0))
    line("lowest battery, Wh", lambda v: f"{v['battery_min']:.0f}")
    line("trips below 70% battery", lambda v: str(v["deep"]))
    print("\n  how the trips ended")
    whys = sorted({w for k in rovers for w in o[k]["ends"]}, key=lambda w: -sum(o[k]["ends"].get(w, 0) for k in rovers))
    for w in whys:
        line("  " + w, lambda v, w=w: str(v["ends"].get(w, 0)))
    print("\n  [ ] = 95% range over trips\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="practice")
    ap.add_argument("--trips", type=int, default=None)
    ap.add_argument("--rovers", nargs="*", default=None, choices=list(ROVERS))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="forget the trips of these rovers flown before")
    ap.add_argument("--report", action="store_true", help="only print the numbers")
    a = ap.parse_args()
    which, raw = a.set, RAW.format(a.set)
    first, many, usual = SETS[which]
    trips = list(range(first, first + (a.trips or many)))
    rovers = [usual[0]] + [r for r in ROVERS if r in (a.rovers or usual) and r != usual[0]]
    os.makedirs("results", exist_ok=True)
    if a.fresh and os.path.exists(raw):
        keep = [r for r in read(raw) if r["rover"] not in (a.rovers or usual)]
        with open(raw, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in keep)
    got = load(which)
    todo = [] if a.report else [(which, i, k) for i in trips for k in rovers if (i, k) not in got]
    failed = 0
    if todo:
        workers = min(a.workers or max(1, min(6, (os.cpu_count() or 2) - 1)), len(todo))
        print(f"\n  {len(todo)} flights to do, {workers} at a time", flush=True)
        t0 = time.time()
        with mp.Pool(workers, initializer=init_worker) as pool, open(raw, "a") as f:
            for n, r in enumerate(pool.imap_unordered(one, todo), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if "error" in r:
                    failed += 1
                    print(f"  trip {r['i']} {NAMES[r['rover']]} FAILED\n{r['error']}", flush=True)
                    continue
                got[r["i"], r["rover"]] = o = r["out"]
                left = (time.time() - t0) / n * (len(todo) - n) / 60.0
                end = "reached" if o["reached"] else o["reason"] or o["result"]
                print(f"  {n:3d}/{len(todo)}  trip {r['i']:4d}  {NAMES[r['rover']]:<20s}{'LOST ' if o['result'] == 'lost' else ''}{end:<24s}"
                      f"{r['seconds']:6.0f} s   about {left:.0f} min left", flush=True)
    use = [i for i in trips if all((i, k) in got for k in rovers)]
    if not use:
        sys.exit("no trip was flown by all rovers yet")
    out = summary(got, use, rovers)
    show(out, which, rovers)
    if failed:
        print(f"  {failed} flights FAILED, run it again to retry them\n")
    with open(TABLE.format(which), "w") as f:
        json.dump(out, f, indent=1)
    print(f"  wrote {TABLE.format(which)}\n")


if __name__ == "__main__":
    main()
