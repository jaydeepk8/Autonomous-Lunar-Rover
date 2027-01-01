import sys
sys.path.insert(0, "src/hazards")

import math
import numpy as np

import route as rt
import test_drives as td
import trip as tr
from coupling import PARAMS as FAULT
from trip import GROUND

FIRST = 1000        # practice trips start here, the 99 test drives are 0 to 98
DECISION = ("hour", "battery", "action", "reason", "metres", "out", "home", "left_m", "driven", "hits")
LEG = ("decision", "aim", "careful", "end", "plan_m", "done_m", "rest_m", "rest_Wh", "driven", "hours", "plan_Wh", "used_Wh",
       "dark_m", "risk", "hits", "slow_m")


def plain_prices(router, hour):
    # the same prices without the expected cost of faults, headlights on in the dark
    pl, keep = router.pl, {k: v["value"] for k, v in FAULT.items() if k.startswith("lambda0")}
    lights = pl.lights_always
    try:
        pl.lights_always = True
        for k in keep:
            FAULT[k]["value"] = 0.0
        return router.priced(0.0, 90.0), router.priced(hour, -90.0)
    finally:
        pl.lights_always = lights
        for k, v in keep.items():
            FAULT[k]["value"] = v


class Practice(tr.Trip):
    # the same rover, it only writes down what was planned and what happened

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.decisions, self.legs, self.plain = [], [], None
        plan = self.router.plan

        def write(here, *args):
            r = plan(here, *args)
            path = r["path"] or []
            self.decisions.append((round(self.st.t, 3), round(self.st.soc, 1), r["action"], r["reason"], round(self.metres(path), 1),
                                   *(None if r[v] is None else round(float(r[v]), 1) for v in ("out", "home")),
                                   round(math.dist(self.where, self.centre(self.want)), 1), round(self.driven, 1), len(self.hits)))
            return r
        self.router.plan = write

    def metres(self, path):
        return sum(math.dist(self.centre(a), self.centre(b)) for a, b in zip(path[:-1], path[1:]))

    def cheap(self, path, t):
        router = self.router
        router.prices(t)
        keep = router.dark, router.sunny
        try:
            router.dark, router.sunny = self.plain
            return float(sum(router.along(path, t)))
        finally:
            router.dark, router.sunny = keep

    def drive_to(self, path, aim, left, limit, points=None, passing=False):
        if self.plain is None:
            self.plain = plain_prices(self.router, self.hour())
        st, t, creeping = self.st, self.hour(), self.creeping
        full, price = self.metres(path), [self.cheap(path[:i + 1], t) if i else 0.0 for i in range(len(path))]
        was = self.driven, st.t, st.ledger, self.dark_m, st.hazard, len(self.hits), self.careful_m
        end = super().drive_to(path, aim, left, limit, points, passing)
        here = self.square(*self.where)
        i = path.index(here) if here in path else int(np.argmin([math.dist(self.where, self.centre(v)) for v in path]))
        now = self.driven, st.t, st.ledger, self.dark_m, st.hazard, len(self.hits), self.careful_m
        driven, hours, used, dark, risk, hits, slow = (b - a for a, b in zip(was, now))
        done = self.metres(path[:i + 1])
        self.legs.append((len(self.decisions) - 1, aim if self.want is not None else "home", int(not creeping), end, round(full, 1),
                          round(done, 1), round(full - done, 1), round(float(left[i]), 1), round(driven, 1), round(hours, 3),
                          round(price[i], 1), round(used, 1), round(dark, 1), round(risk, 4), hits, round(slow, 1)))
        return end


def practice(world, planner, base, sight, i):
    share = td.SHARES[i % len(td.SHARES)]
    hour, start, target, refused = td.pick(world, planner, i)
    seed = tr.easy_start(world, start, i + 1, share)
    t = Practice(world, planner, "patchy", share, seed, base, sight)
    out = t.fly(target, start, hour)
    return dict(i=i, share=share, hour=round(hour, 2), start=int(start), target=int(target), refused=refused, out=out,
                decisions=t.decisions, legs=t.legs,
                target_class=int(t.router.level.flat[target]), rocky=int((t.router.level == rt.BAD).sum()),
                seen=int((t.router.level != rt.UNSEEN).sum()))


def blocks(row):
    # every time the ground stopped the rover on the way to the target, and what the next plan looked like
    out = []
    for leg in row["legs"]:
        v = dict(zip(LEG, leg))
        if v["aim"] != "target" or v["end"] not in GROUND or v["decision"] + 1 >= len(row["decisions"]):
            continue
        n = dict(zip(DECISION, row["decisions"][v["decision"] + 1]))
        out.append(dict(v, next=n["action"], reason=n["reason"],
                        more_m=n["metres"] - v["rest_m"] if n["action"] == "go" else None,
                        more_Wh=n["out"] + n["home"] - v["rest_Wh"] if n["action"] == "go" else None))
    return out
