import sys
sys.path.insert(0, "src/hazards")
sys.path.insert(0, "src/mdp")

import math
import numpy as np

import planner as pl
import route as rt
import trip as tr
from solver import GO, HOME, NAMES, STAY, SUN, Solver

CLOSE = 0.01       # goes on when that is worth nearly as much as the best choice
NOTHING = 0.002    # gives up when nothing is better than that by at least this much
THINK_H = 1.0      # h, longest drive before it decides again


def choice(o):
    act = max(o, key=lambda k: o[k][0])
    if GO in o and o[GO][0] >= o[act][0] - CLOSE:
        act = GO
    return HOME if o[act][0] <= o[HOME][0] + NOTHING else act


class MdpTrip(tr.Trip):
    # the same rover, only the big decisions come from the table

    def __init__(self, *a, loss=None, **k):
        super().__init__(*a, **k)
        self.solver, self.loss, self.did, self.choices = None, loss, None, []

    def trouble(self, leg):
        if self.want is not None and self.st.t - self.planned_at >= THINK_H:
            return "sun moved"
        return super().trouble(leg)

    def think(self, here):
        self.solver = self.solver or Solver(self, self.loss)
        return self.solver.solve(here, self.want, self.hour(), self.st.soc, self.st.reroutes, self.driven)

    def decide(self, here):
        st, o = self.st, self.think(here)
        act = choice(o)
        self.choices.append((round(float(st.t), 2), round(float(st.soc)), NAMES[act], round(o[act][1], 3), round(o[act][2], 4)))
        return act, o

    def sleeps(self, here):
        # on the way home: wait here for the Sun, or drive
        self.solver = self.solver or Solver(self, self.loss)
        o = self.solver.solve(here, None, self.hour(), self.st.soc, self.st.reroutes, self.driven)
        return SUN in o and o[STAY][0] > o[SUN][0] + NOTHING

    def sleep(self):
        hours = self.solver.stays(self.st.soc, "best_home")
        self.say("sleeps, the Sun comes closer", hours=hours)
        self.st.waits += 1
        for _ in range(hours):
            if not self.rest(1.0, True):
                return "battery empty"
            if self.w.charging(self.square(*self.where), self.st.t):
                break
        return "rested"

    def step(self):
        st, here = self.st, self.on_map()
        if self.want is None:
            return super().step() if not self.lamps or self.w.charging(here, st.t) or not self.sleeps(here) else self.sleep()
        left = math.dist(self.where, self.centre(self.want))
        if left < self.best - tr.p("closer_m"):
            self.best, self.tries = left, 0
        if here != self.want and self.router.level.flat[self.want] == rt.BAD:
            self.give_up("target is too rocky")
            return "planned"
        act, o = self.decide(here)
        if act == GO:
            s = self.router.look(here, self.hour())
            if not np.isfinite(s["label"][self.want]):
                self.give_up("no way to the target")
                return "planned"
            path, self.did = self.router.back(s, self.want), GO
            self.say("goes on", squares=len(path))
            end = self.drive_to(path, "target", np.zeros(len(path)), self.reserve) if len(path) > 1 else "arrived"
            if end == "arrived":
                self.reached = True
                self.say("target")
                self.turn_back()
            elif end != "sun moved":
                self.say(end)
            return end
        if act == SUN:
            r, creep = self.router.way_home(here, self.hour(), st.soc, self.reserve), False
            if not r["path"]:
                r, creep = self.router.way_home(here, self.hour(), st.soc, self.reserve, through=True), True
            if r["path"] and len(r["path"]) > 1:
                self.did = SUN
                self.say("creeps to sunlight over rocky ground" if creep else "goes to charge", squares=len(r["path"]))
                self.creeping = creep
                end = self.to_sun(r["path"], "charge", left=np.zeros(len(r["path"])))
                self.creeping = False
                return end
            # nothing the rover can drive now, the rules for the way home know more
            act = HOME
        if act == HOME or not o:
            self.give_up("not worth the risk")
            return "planned"
        lit = self.w.charging(here, st.t)
        if self.did != STAY:
            self.say("charging" if lit else "sleeps and waits for the Sun")
            self.charges += lit
            st.waits += not lit
        self.did = STAY
        for _ in range(self.solver.stays(st.soc)):
            if not self.rest(1.0, not lit):
                return "battery empty"
            if self.w.charging(here, st.t) != lit:
                break
        return "rested"


class FreeRules(tr.Trip):
    # our rules, but they may plan with a bigger share of the battery

    def __init__(self, *a, budget=0.5, **k):
        super().__init__(*a, **k)
        self.budget = budget

    def fly(self, *a, **k):
        keep = pl.PARAMS["budget"]["value"]
        pl.PARAMS["budget"]["value"] = self.budget
        try:
            return super().fly(*a, **k)
        finally:
            pl.PARAMS["budget"]["value"] = keep
