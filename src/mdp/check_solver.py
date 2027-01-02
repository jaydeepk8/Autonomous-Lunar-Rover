import sys
sys.path.insert(0, "src/hazards")
sys.path.insert(0, "src/mdp")

import argparse
import json
import os
import time
import numpy as np

import solver as so
import test_drives as td
import trip as tr
from chances import RAW
from solver import GO, HOME, NAMES, STAY, Solver, best, p

RUNS = 4000
good = []


def verdict(name, ok, more=""):
    good.append(bool(ok))
    print(f"  {name:<52s}{more:<46s}{'PASS' if ok else 'FAIL'}", flush=True)


def stops(d, way, h, a):
    # cells on the next drive, written again on purpose
    M, nxt, most = d[way][2][h], d[way][4][h], d["fast"][way == "sun"] * p("chunk")
    line = [a]
    while nxt[line[-1]] >= 0 and (M[a] - M[nxt[line[-1]]] <= most + 1e-3 or len(line) == 1):
        line.append(int(nxt[line[-1]]))
    length = min(M[a], most)
    where = [next((b for b in line[1:] if M[a] - M[b] >= u * length), line[-1]) for u in so.AT]
    near = []
    for u in so.AT:
        k = next((k for k in range(1, len(line)) if M[a] - M[line[k]] >= u * length), None)
        if k is None:
            near.append(line[-1])
            continue
        x, y = (abs(M[a] - M[line[v]] - u * length) for v in (k - 1, k))
        near.append(line[k - 1] if nxt[line[k]] < 0 or x < y else line[k])
    return where + [line[-1]] + near


def play(s, battery, rng, first=None):
    # one trip through the same world, step by step with real dice
    d, ch, H = s.last, s.ch, s.H
    h, a, aim, reached = 0, d["start"], True, False
    top, x = d["top"], (battery - s.trip.reserve) / s.dx

    def dice(v):
        return int(v) + (rng.random() < v - int(v))
    k = dice(x)
    while True:
        if k <= 0:
            return reached, True
        if h >= H:
            return reached, not d["home"][H, a] and rng.random() < p("late")
        if not aim and d["home"][h, a]:
            return reached, False
        i = d["ids"][a]
        act, first = (first, None) if first is not None else (int((d["best"] if aim else d["best_home"])[h, i, k]), None)
        if act == HOME:
            aim = False
            continue
        if act == STAY:
            h, k = h + 1, dice(min(k + d["gain"][h, a], top))
            continue
        way = "go" if act == GO else "sun"
        speed = d["fast"][way == "sun"]
        E, M, R, nxt = (v[h] for v in d[way][1:5])
        where = stops(d, way, h, a)
        end, block = where[3], d["block"] if act == GO else d["block_sun"]
        some = R[a] - R[end] + block * (M[a] - M[end])
        if rng.random() < np.exp(-some):
            x = k - (E[a] - E[end]) * d["c"][0]
            if act == GO and nxt[end] < 0:
                reached, aim = True, False
            h, a, k = h + dice((M[a] - M[end]) / speed), end, dice(max(min(x, top), 0.0))
            continue
        broken = rng.random() < (R[a] - R[end]) / some
        third = np.exp(-some / 3) ** np.arange(3)
        b = where[rng.choice(3, p=third / third.sum()) + 4 * broken]
        x, f = k - (E[a] - E[b]) * d["c"][0], (M[a] - M[b]) / speed
        if broken:
            if x <= 0:
                return reached, True
            root, need = d["sun"][5][h, b], d["sun"][1][h, b] * d["c"][0]
            if root >= 0 and root != b and d["sun"][6][h, b] * d["c"][0] < d["c"][2] and rng.random() < d["c"][1]:
                if rng.random() < np.exp(-d["sun"][3][h, b]):
                    b, x = root, x - need
                else:
                    x -= 0.5 * need
                if x <= 0:
                    return reached, True
            x, f = min(x + d["rest_gain"][h, b], top), f + s.rest
        else:
            x -= d["c"][3]
            if act == GO and rng.random() < ch["lost_target"]:
                aim = False
        h, a, k = h + dice(f), b, dice(max(min(x, top), 0.0))


def road(E, M, risk, F, battery, block, extra, wait, rng):
    # lost on a straight way home of M metres, shares nothing with the table
    lost = 0
    for _ in range(RUNS):
        x, left = battery, 1.0
        while True:
            go = min(rng.exponential() / (risk + block * M), left)
            x, left = x - E * go, left - go
            if x <= 0 or left <= 1e-9:
                break
            if rng.random() < block * M / (risk + block * M):
                x -= extra
            elif left * F < wait and rng.random() < tr.p("can_drive"):
                part = min(rng.exponential() / risk, left)
                x, left = x - E * part, left - part
                if left <= 1e-9:
                    break
                x -= wait
            else:
                x -= wait
            if x <= 0:
                break
        lost += x <= 0
    return lost / RUNS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, default=30, help="practice trips to compare with")
    a = ap.parse_args()
    world, planner, _ = tr.inputs()
    rng = np.random.default_rng(1)

    def ready(i):
        hour, start, target, _ = td.pick(world, planner, i)
        t = tr.Trip(world, planner, faults=False)
        t.kappa, t.st.t = 1.0, hour
        return hour, start, target, t
    far = max((ready(i) for i in range(1000, 1012)), key=lambda v: np.hypot(*np.subtract(v[3].centre(v[1]), v[3].centre(v[2]))))
    hour, start, target, t = far
    s = Solver(t)
    print("\nTHE TABLE AGAINST REAL DICE, 1 trip played", RUNS, "times\n")
    for battery in (world.cap, 2600.0, 1700.0):
        o = s.solve(start, target, hour, battery)
        for act in {best(o), GO} & set(o):
            got = np.array([play(s, battery, rng, act) for _ in range(RUNS)], float).mean(axis=0)
            want = np.array(o[act][1:])
            limit = 4.0 * np.sqrt(np.maximum(want * (1 - want), 1e-3) / RUNS)
            verdict(f"battery {battery:.0f} Wh, first '{NAMES[act]}'", (np.abs(got - want) <= limit).all(),
                    f"reached {got[0]:.1%} / {want[0]:.1%}, lost {got[1]:.1%} / {want[1]:.1%}")
    for battery in (3000.0, 2400.0, 1900.0):
        o = s.solve(target, None, hour, battery)[HOME]
        E, M, risk, F = (float(v[0, s.last["start"]]) for v in (*s.last["sun"][1:4], s.last["sun"][6]))
        got = road(E, M, risk, F, battery - t.reserve, s.last["block_sun"], s.ch["extra_Wh"], world.idle(False) * world.T_rec, rng)
        verdict(f"way home {M:.0f} m with {battery:.0f} Wh, not too hopeful", got - o[2] < 0.05, f"lost {got:.1%} / {o[2]:.1%}")
    print("                                                        (dice / table)\n\nDOES IT DECIDE SENSIBLY\n")
    values = [max(v[0] for v in s.solve(start, target, hour, b).values()) for b in np.linspace(t.reserve + 100, world.cap, 12)]
    verdict("more battery is never worse", (np.diff(values) >= -0.01).all(), f"value {values[0]:.2f} up to {values[-1]:.2f}")
    low = s.solve(start, target, hour, 1700.0)
    verdict("does not simply go on with little battery", best(low) != GO, f"chooses to {NAMES[best(low)]}")
    lost = []
    for loss in (1.0, 10.0, 100.0):
        o = Solver(t, loss).solve(start, target, hour, 2200.0)
        lost.append(o[best(o)][2])
    verdict("fears a loss more, loses the rover less", lost[0] >= lost[1] - 1e-4 >= lost[2] - 2e-4, "lost " + ", ".join(f"{v:.2%}" for v in lost))
    a1, a2 = (s.solve(start, target, hour, world.cap, n, 1000.0) for n in (0, 8))
    verdict("expects less after many stops", a2[best(a2)][1] < a1[best(a1)][1], f"reached {a1[best(a1)][1]:.0%} against {a2[best(a2)][1]:.0%}")
    if a.trips and os.path.exists(RAW):
        with open(RAW) as f:
            rows = {r["i"]: r for r in map(json.loads, f) if "error" not in r}
        rows, took, want = [rows[i] for i in sorted(rows)[:a.trips]], [], []
        for r in rows:
            t = tr.Trip(world, planner, faults=False)
            t.kappa, t.st.t, t0 = 1.0, r["hour"], time.time()
            o = Solver(t).solve(r["start"], r["target"], r["hour"], world.cap)
            want.append(o[best(o)][1:])
            took.append(time.time() - t0)
        n, want = len(rows), np.array(want)
        real = np.mean([r["out"]["reached"] for r in rows])
        print(f"\nBEFORE DEPARTURE, {n} practice trips\n\n  the table expects {want[:, 0].mean():.0%} of the targets, our rules reached {real:.0%} of them"
              f"\n  the table expects {want[:, 1].sum():.2f} lost rovers, our rules lost {sum(r['out']['result'] == 'lost' for r in rows)}"
              f"\n  one decision took {np.median(took):.1f} s, at most {max(took):.1f} s")
    print("\n  ALL GOOD\n" if all(good) else "\n  SOMETHING IS WRONG, see above\n")


if __name__ == "__main__":
    main()
