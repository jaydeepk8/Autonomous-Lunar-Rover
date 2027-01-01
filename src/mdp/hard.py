import sys
sys.path.insert(0, "src/hazards")
sys.path.insert(0, "src/mdp")

import numpy as np

import route as rt
import trip as tr
from planner import outbound_path
from test_drives import MONTH

SEED = 45
NEED = (0.30, 0.80)      # share of the battery the way there and back takes


def pick(world, planner, i):
    # dark targets that are far away, spread evenly over the battery they need
    rng, refused, cap = np.random.default_rng([SEED, i]), 0, world.cap
    while True:
        hour = float(rng.uniform(0.0, MONTH))
        dep = planner.departure(hour)
        need = planner.round_trip(dep).ravel() * rt.p("detour") / cap
        ok = planner.terr["passable"].ravel() & ~dep["lit"].ravel() & (need >= NEED[0]) & (need <= NEED[1])
        cells = np.flatnonzero(ok)
        for _ in range(4 if cells.size else 0):
            want = rng.uniform(*NEED)
            near = cells[np.argsort(np.abs(need[cells] - want))[:50]]
            target = int(rng.choice(near))
            start = int(outbound_path(dep, target)[0])
            trip = tr.Trip(world, planner, faults=False)
            trip.st.t = hour
            r = trip.router.new_route(start, target, hour, cap, (1.0 - NEED[1]) * cap)
            if r["action"] == "go" and r["out"] + r["home"] >= NEED[0] * cap and trip.safe_here(start):
                return hour, start, target, refused
            refused += 1
        planner.departs.clear()
