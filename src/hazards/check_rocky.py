import sys
sys.path.insert(0, "src/hazards")

import numpy as np

import ground as gr
from drive import LIGHTS, Drive, ends
from dstar import DStarLite
from eyes import Eyes
from rocky import RockMap, p
from sight import NAME, Sight

LEVELS = (0.0, 0.2, 0.3, 0.5, 1.0)
RESULTS = []


def verdict(name, ok):
    RESULTS.append((name, bool(ok)))
    return "PASS" if ok else "FAIL"


def strip(length, seed, areas):
    keep, gr.rocky_areas = gr.rocky_areas, lambda *a: np.array(areas, dtype=float).reshape(-1, 4)
    g = gr.build(np.array([[0.0, 0.0], [length, 0.0]]), "patchy", 1.0, seed)
    gr.rocky_areas = keep
    return g


def estimate(sight, seeds=12):
    print("\nTALL ROCKS PER 40 M CELL, judged by the rover after 25 m / true")
    print(f"  {'':<22s}" + "".join(f"{f'level {v:.1f}':>14s}" for v in LEVELS))
    grounds = {v: [strip(40.0, s, [(0, 0, 1e5, v)] if v else []) for s in range(seeds)] for v in LEVELS}
    true = {v: np.mean([(g["rocks"]["h"] > gr.p("rock_limit")).sum() / g["area"] * 1600 for g in gs])
            for v, gs in grounds.items()}
    for light in ("sunlit", "low_sun", "headlights"):
        got = {}
        for v, gs in grounds.items():
            out = []
            for s, g in enumerate(gs):
                e = Eyes(g, s, sight)
                m = RockMap(e)
                for x in np.arange(0.0, 26.0):
                    e.look(x, 0.0, 0.0, LIGHTS[light])
                    m.update(x, 0.0, LIGHTS[light])
                r, c = gr.to_cell(g, 25.0, 0.0)
                out.append(m.rocks()[r // m.k, c // m.k])
            got[v] = np.mean(out)
        ok = got[0.0] < p("careful") and got[1.0] > p("too_rocky") and all(np.diff(list(got.values())) > 0)
        print(f"  {NAME[light]:<22s}" + "".join(f"{f'{got[v]:.0f} / {true[v]:.0f}':>14s}" for v in LEVELS)
              + f"   {verdict(NAME[light] + ': rockiness', ok)}")


def drives(sight, seeds=8):
    cases = (("easy ground", [], False), ("slightly rocky, level 0.25", [(80, 0, 45, 0.25)], False),
             ("very rocky, level 0.9", [(80, 0, 45, 0.9)], True))
    print("\nAN AREA OF 45 M RADIUS IN THE WAY, 35 m after the start")
    print(f"  {'':<28s}{'arrived':>9s}{'new route':>11s}{'deepest in':>12s}{'hits':>6s}")
    wrong = 0
    for name, areas, stop in cases:
        end, deep, hits = [], [], 0
        for s in range(seeds):
            light = ("sunlit", "headlights")[s % 2]
            g = strip(160.0, s, areas)
            d = Drive(g, LIGHTS[light], s, sight=sight)
            end.append(d.run(*ends(g)))
            x = g["x0"] + np.array(d.trail)[:, 1] * g["res"]
            y = g["y0"] - np.array(d.trail)[:, 0] * g["res"]
            deep.append(max(45.0 - np.hypot(x - 80.0, y).min(), 0.0) if areas else 0.0)
            hits += len(d.hit | d.low)
            wrong += (~np.isclose(d.costs(np.s_[:, :]), d.cost)).sum()
            d.plan.move(d.pos)
            wrong += not np.isclose(d.plan.plan(), DStarLite(d.cost, d.pos, d.goal).plan())
        new = sum(e in ("too rocky", "too long", "stuck") for e in end)
        ok = new >= seeds - 1 if stop else new <= seeds // 4
        print(f"  {name:<28s}{end.count('arrived'):9d}{new:11d}{np.mean(deep):10.0f} m{hits:6d}   {verdict(name, ok)}")
    print(f"  cost map and path against a fresh start: {wrong} differences   {verdict('cost map', wrong == 0)}")


def main():
    sight = Sight()
    estimate(sight)
    drives(sight)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n  {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + "".join(f"\n  FAIL  {n}" for n in bad) + "\n")


if __name__ == "__main__":
    main()
