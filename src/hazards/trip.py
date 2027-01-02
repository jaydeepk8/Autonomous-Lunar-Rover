import sys
sys.path.insert(0, "src/hazards")

import argparse
import json
import math
import os
import numpy as np
from scipy.ndimage import binary_dilation, label

import ground as gr
import route as rt
from battery import p as batt_p
from drive import Drive, p as drive_p
from execute import State, World
from horizon_field import DISC_RADIUS_DEG, R_MOON
from eyes import light, phase_angle
from loads import drive_power, p as load_p
from planner import Planner, budget_Wh, charge_power, outbound_path
from rocky import TOO_ROCKY, p as rocky_p
from route import BAD, EASY, LiveRouter
from sight import Sight

PARAMS = {
    "section": dict(value=6, unit="squares", tag="assumed", source="ground is built this far ahead"),
    "refresh_h": dict(value=2.0, unit="h", tag="assumed", source="shadows are planned again, same as replan_h in Phase 3"),
    "hits_max": dict(value=3, unit="-", tag="assumed", source="tall rocks hit within hits_m, then this way is given up"),
    "hits_m": dict(value=50.0, unit="m", tag="assumed", source="see hits_max"),
    "back_out": dict(value=5.0, unit="m", tag="assumed", source="backs out this far past the edge of rocky ground"),
    "reverse": dict(value=20.0, unit="m", tag="assumed", source="reverses this far on its own track when it is stuck without a view"),
    "old_path": dict(value=1.3, unit="-", tag="derived", sweep=(0.0, 99.0),
                     source="the old path is taken home up to this many times the cost of a new one; on 11 test trips "
                            "new ground needed about 1.3 times more than expected"),
    "old_near": dict(value=10.0, unit="m", tag="assumed", source="the rover counts as on the old path when this close"),
    "push_after": dict(value=2, unit="-", tag="assumed", source="times stuck while creeping, then it pushes slowly over the rocks"),
    "push": dict(value=40.0, unit="-", tag="assumed", source="cost of a cell on a rock then, every rock still counts as a hit"),
    "back_most": dict(value=80.0, unit="m", tag="assumed", source="never backs out further than this"),
    "charge_to": dict(value=0.995, unit="-", tag="assumed", source="share of the battery at which it drives on"),
    "sleep_first": dict(value=1.0, unit="-", tag="assumed",
                        source="sleeps until the Sun comes closer if that needs less than this share of the drive now"),
    "sleep_share": dict(value=0.6, unit="-", tag="assumed", sweep=(0.3, 0.9),
                        source="share of the battery it may use to sleep through a dark time, the rest is for faults"),
    "nap_from": dict(value=500.0, unit="Wh", tag="assumed", source="shorter ways home are driven at once"),
    "charges_max": dict(value=3, unit="-", tag="assumed", source="then the target is given up"),
    "tries_max": dict(value=8, unit="-", tag="assumed", source="new routes without getting closer_m closer, then the target is given up"),
    "closer_m": dict(value=200.0, unit="m", tag="assumed", source="see tries_max"),
    "stand": dict(value=15.0, unit="m", tag="assumed", source="the trip starts on free ground this close to the planned start"),
    "last_try": dict(value=3.0, unit="-", tag="derived",
                     source="when nothing else is left it tries a way up to this many times over the battery; the planned "
                            "cost holds the risk of faults, without a fault a third of it was used on 11 test trips"),
    "wait_h": dict(value=2.0, unit="h", tag="assumed", source="sleeps this long before it looks for sunlight again"),
    "max_h": dict(value=240.0, unit="h", tag="assumed", source="same as Phase 3"),
    "can_drive": dict(value=0.5, unit="-", tag="assumed", sweep=(0.0, 1.0),
                      source="share of faults after which the wheels still work; nothing published"),
}

GROUND = ("too rocky", "too long", "stuck", "too many hits", "gave up")


def p(name):
    return PARAMS[name]["value"]


class Leg(Drive):

    def __init__(self, trip, g, felt):
        self.trip = trip
        super().__init__(g, light(False), trip.seed, None, trip.sight, judge=trip.careful and not trip.creeping,
                         careful=trip.careful and (trip.lamps or not trip.creeping))
        res = self.res
        for x, y, D in felt:
            r, c = (g["y0"] - y) / res, (x - g["x0"]) / res
            a, b = np.ogrid[:self.felt.shape[0], :self.felt.shape[1]]
            self.felt |= np.hypot(a - r, b - c) <= D / 2 / res + 0.5
        if trip.trail:
            xy = np.array(trip.trail)
            r, c = np.rint((g["y0"] - xy[:, 1]) / res).astype(int), np.rint((xy[:, 0] - g["x0"]) / res).astype(int)
            ok = (r >= 0) & (c >= 0) & (r < self.sure.shape[0]) & (c < self.sure.shape[1])
            self.sure[r[ok], c[ok]] = True
            self.sure = binary_dilation(self.sure, np.ones((3, 3)))

    def costs(self, window):
        out = super().costs(window)
        if self.trip.creeping and self.trip.stopped >= p("push_after"):
            out[np.isinf(out) & ~self.outside[window]] = p("push")
        return out

    def square(self, cell):
        return self.trip.square(*self.xy(cell))

    def look(self, to):
        t, (x, y), (tx, ty) = self.trip, self.xy(self.pos), self.xy(to)
        t.where = x, y
        self.verdict = t.trouble(self)
        if self.verdict:
            return None
        self.lamps = t.lamps
        self.mix = t.light_at(self.square(self.pos), math.degrees(math.atan2(ty - y, tx - x)))
        path = self.path() if t.blind else super().look(to)
        t.lamps_on = "headlights" in self.mix
        if path is not None and t.aim == "target":
            self.verdict = t.turn_cost(self, path)
            path = None if self.verdict else path
        return path

    def go(self, cell):
        a, b = self.xy(self.pos), self.xy(cell)
        before = self.seconds
        super().go(cell)
        if self.trip.creeping:
            self.seconds = before + math.hypot(b[0] - a[0], b[1] - a[1]) / drive_p("careful_speed")
        self.trip.drove(a, b, self.seconds - before, self.square(cell))


class Trip:

    def __init__(self, world, planner, ground="patchy", share=0.3, seed=1, base_fn=None, sight=None,
                 careful=True, lamps=True, battery=None, faults=True, record=False, blind=False):
        self.w, self.pl, self.router = world, planner, LiveRouter(planner, self.light)
        self.ground, self.share, self.seed, self.base_fn = ground, share, seed, base_fn
        self.sight, self.careful, self.lamps = sight or Sight(), careful, lamps
        self.rng = np.random.default_rng([seed, 77])
        st = self.st = State()
        st.t = st.ledger = st.hazard = 0.0
        st.soc = world.cap if battery is None else battery
        st.soc0 = st.min_soc = st.soc
        st.faults = st.reroutes = st.waits = 0
        st.rng, st.trace = self.rng, None
        st.next_fault = self.rng.exponential() if faults else math.inf
        self.reserve = world.cap - world.cap * batt_p("dod")
        self.track, self.log, self.record = [], [], record
        self.driven = self.careful_m = self.lamp_m = self.dark_m = 0.0
        self.hits, self.felt, self.lamps_on = [], [], False
        self.small = self.steep = self.looks = self.charges = self.tries = 0
        self.fault = self.reached = self.creeping = False
        self.blind, self.stopped = blind, 0
        self.careful &= not blind
        self.recent, self.trail, self.fault_at = [], [], []
        self.old, self.back, self.turned = None, None, None
        self.extra, self.low_at = 0.0, -math.inf

    def square(self, x, y):
        w = self.w
        r = int(round((w.ys[0] - y) / (w.ys[0] - w.ys[1])))
        c = int(round((x - w.xs[0]) / (w.xs[1] - w.xs[0])))
        return min(max(r, 0), w.shape[0] - 1) * w.shape[1] + min(max(c, 0), w.shape[1] - 1)

    def centre(self, idx):
        r, c = divmod(int(idx), self.w.shape[1])
        return self.w.xs[c], self.w.ys[r]

    def on_map(self):
        # the square to plan from, the nearest one when the rover backed into a square with no way out
        here, terr = self.square(*self.where), self.pl.terr
        if "leaves" not in terr:
            terr["leaves"] = np.any([s["valid"] for s in terr["steps"]], axis=0).ravel()
        if terr["leaves"][here]:
            return here
        w = self.w
        far = np.hypot(np.asarray(w.xs)[None, :] - self.where[0], np.asarray(w.ys)[:, None] - self.where[1]).ravel()
        return int(np.where(terr["leaves"], far, np.inf).argmin())

    def sun(self, idx):
        return self.w.cell_sun(*divmod(int(idx), self.w.shape[1]), self.st.t)

    def light_at(self, idx, look):
        lit, _, az = self.sun(idx)
        if lit:
            return light(True, phase_angle(look, az - 90.0))
        return light(False, lamps=self.lamps and self.pl.lights)

    def power_ahead(self, cells, hours):
        w = self.w
        r, c = np.divmod(np.atleast_1d(cells), w.shape[1])
        out = np.zeros((len(hours), len(r)))
        n_az = w.H.shape[2]
        for i, h in enumerate(hours):
            el, az = w.sun(self.st.t + h)
            a = math.radians(az)
            e = el + np.degrees((np.asarray(w.xs)[c] * math.sin(a) - np.asarray(w.ys)[r] * math.cos(a)) / R_MOON)
            x = (az % 360.0) / 360.0 * n_az
            k, part = int(x) % n_az, x - math.floor(x)
            top = (1.0 - part) * w.H[r, c, k] + part * w.H[r, c, (k + 1) % n_az]
            f = np.clip((e + DISC_RADIUS_DEG - top) / (2.0 * DISC_RADIUS_DEG), 0.0, 1.0)
            out[i] = w.peak * f * np.maximum(np.cos(np.radians(e)), 0.0)
        return out

    def light(self, t):
        cells = np.arange(self.w.shape[0] * self.w.shape[1])
        return (self.power_ahead(cells, [t - self.st.t])[0] >= charge_power()) & self.pl.terr["passable"].ravel()

    def stays_lit(self, idx):
        return self.router.sun_at(idx, self.hour(), rt.p("stay_h"))

    def safe_here(self, idx):
        # sunlight that lasts, or comes back before the battery runs out asleep
        if self.stays_lit(idx):
            return True
        asleep = int((self.st.soc - self.reserve) * p("sleep_share") / load_p("P_hibernate"))
        lit = self.power_ahead(idx, np.arange(0.0, asleep + 12.0))[:, 0] >= charge_power()
        if lit.all():
            return True
        if asleep < 1 or not lit[0]:
            return False
        dark = int(np.argmin(lit))
        back = np.flatnonzero(lit[dark:dark + asleep + 1])
        return bool(back.size and lit[dark + back[0]:dark + back[0] + 3].all())

    def fill(self, cells, battery, arrive=0.0):
        # battery reached before the shadow comes, and the level that counts as charged
        w, step = self.w, 1.0
        hours = np.arange(0.0, 60.0, step)
        P, there = self.power_ahead(cells, hours), hours[:, None] >= np.atleast_1d(arrive)
        stays = np.logical_and.accumulate((P >= charge_power()) | ~there, axis=0) & there
        gain = (stays * (P - w.idle(True)) * w.eta * step).sum(axis=0)
        return np.minimum(battery + gain, w.cap), p("charge_to") * w.cap

    def sun_comes(self, idx):
        most = (self.st.soc - self.reserve) / load_p("P_hibernate")
        hours = np.arange(0.0, max(most, 0.0) + 1e-9, 0.5)
        lit = np.flatnonzero(self.power_ahead(idx, hours)[:, 0] >= charge_power())
        return float(hours[lit[0]]) if len(lit) else None

    def sun_near(self, here):
        got = self.router.nap(here, self.hour(), self.st.soc - self.reserve, load_p("P_hibernate"))
        return got if got and got[0] > 0 else None

    def say(self, event, **more):
        st = self.st
        self.log.append(dict(t=round(st.t, 3), x=round(self.where[0], 1), y=round(self.where[1], 1),
                             battery=round(st.soc), driven=round(self.driven), event=event, **more))

    def drove(self, a, b, seconds, idx):
        st, w = self.st, self.w
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length == 0.0:
            return
        lit, P_sun, az = self.sun(idx)
        r, c = divmod(idx, w.shape[1])
        climb = (self.slope[0][r, c] * (b[0] - a[0]) + self.slope[1][r, c] * (b[1] - a[1])) / length
        lamps = self.lamps_on and not lit
        load = w.idle(lit) + float(drive_power(math.degrees(math.atan(climb)), v=length / seconds))
        w.spend(st, load + (load_p("P_light") if lamps else 0.0), P_sun, seconds / 3600.0)
        q = w.q
        if lit:
            u = np.clip((phase_angle(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), az - 90.0) - 105.0) / 65.0, 0, 1)
            see = q["sunlit_low"] * (1 - u) + q["sunlit_high"] * u
        else:
            see = q["headlight"] if lamps else q["dark"]
        st.hazard += w.lam0 * (1.0 + self.kappa * min(max(1.0 - see, 0.0), 1.0)) * length
        self.fault |= st.hazard >= st.next_fault
        self.driven += length
        if self.fault_at and self.driven >= self.fault_at[0]:
            self.fault_at.pop(0)
            self.fault = True
        self.trail.append(b)
        self.lamp_m += length * lamps
        self.dark_m += length * (not lit)
        if self.record:
            self.track.append((round(st.t, 4), round(b[0], 2), round(b[1], 2), round(st.soc, 1), int(lit), int(lamps)))

    def trouble(self, leg):
        st = self.st
        if st.soc <= self.reserve:
            return "battery empty"
        if self.fault:
            return "fault"
        if self.lamps and self.fail_lamps_at is not None and self.driven >= self.fail_lamps_at:
            self.lamps = False
            return "headlights failed"
        new = len(leg.hit) + len(leg.low) - leg.counted
        leg.counted += new
        self.recent = [d for d in self.recent + [self.driven] * new if d > self.driven - p("hits_m")]
        if leg.judge and len(self.recent) >= p("hits_max"):
            self.recent = []
            return "too many hits"
        idx = leg.square(leg.pos)
        if self.aim == "sun" and self.w.charging(idx, st.t) and (self.passing or self.safe_here(idx)):
            return "sunlight"
        if self.creeping:
            return None
        if st.t - self.planned_at >= p("refresh_h"):
            return "sun moved"
        if idx != self.last_square:
            self.last_square = idx
            i = self.path.index(idx) if idx in self.path else None
            if i is not None and st.soc - self.limit < self.left[i]:
                return "battery low"
        return None

    def ahead(self, path, factor=None):
        steps = self.router.along(path, self.hour())
        return np.r_[np.cumsum(steps[::-1])[::-1], 0.0] * (factor or rt.p("detour"))

    def turn_cost(self, leg, path):
        # battery for the way around, then the rest of the trip and the way home
        i, j = self.part
        plain = sum(math.dist(self.centre(a), self.centre(b)) for a, b in zip(self.path[i:j], self.path[i + 1:j + 1]))
        per_m = (self.left[i] - self.left[j]) / rt.p("detour") / plain
        metres = np.hypot(*np.diff(path, axis=0).T).sum() * leg.res
        need = metres * per_m + self.left[j]
        if need <= self.st.soc - self.limit:
            return None
        here = leg.square(leg.pos)
        planned = self.left[self.path.index(here)] if here in self.path else self.left[i]
        self.extra = (self.extra if self.driven - self.low_at < 5.0 else 0.0) + max(need - planned, 0.0) + 1.0
        self.low_at = self.driven
        return "battery low"

    def hour(self):
        return float(self.w.plan_time(self.st.t))

    def drive_to(self, path, aim, left, limit, points=None, passing=False):
        self.path, self.aim, self.left, self.limit = path, aim, left, limit
        self.passing = passing
        points = points or [self.centre(v) for v in path]
        self.last_square, self.planned_at = path[0], self.st.t
        i = 0
        while i < len(path) - 1:
            j = min(i + p("section"), len(path) - 1)
            pts, self.part = [self.where] + points[i + 1:j + 1], (i, j)
            end = self.section(np.array(pts))
            if end != "arrived":
                return end
            i = j
        return "sunlight" if aim == "sun" and self.w.charging(path[-1], self.st.t) else "arrived"

    def section(self, pts):
        g = gr.build(pts, self.ground, 1.0, self.seed, self.base_fn, self.share)
        leg = Leg(self, g, self.felt)
        leg.counted = 0
        lab, _ = label(~gr.blocked_for_rover(g["hazard"], g["res"]))
        if not lab.any():
            self.router.close(self.path[self.part[1]])
            return "stuck"
        start = self.stand(leg, lab)
        if not self.trail:
            self.trail.append(self.where)
        want = np.array(gr.to_cell(g, *pts[-1]))
        same = np.argwhere(lab == lab[start]) if lab[start] else np.zeros((0, 2))
        goal = None
        if len(same):
            d = np.hypot(*(same - want).T)
            if d.min() * g["res"] < 25.0:
                goal = tuple(same[d.argmin()].tolist())
        if goal is None:
            free = np.argwhere(lab > 0)
            goal = tuple(free[np.hypot(*(free - want).T).argmin()].tolist())
        self.look_round(leg, start, goal)
        end = leg.run(start, goal) if leg.verdict is None else leg.verdict
        self.where = tuple(float(v) for v in leg.xy(leg.pos))
        self.learn(leg, end)
        if leg.judge and end in GROUND:
            self.back_out(leg)
        if not leg.judge:
            self.no_way(leg, end)
        return end

    def no_way(self, leg, end):
        if end not in GROUND:
            self.stopped = 0
            return
        self.stopped += 1
        begin = self.driven
        self.retrace(lambda: self.driven - begin >= p("reverse") * self.stopped or self.st.soc <= self.reserve)
        if self.blind:
            self.router.close(self.shut(leg, leg.square(leg.pos)))
        if self.stopped % 5 == 0:
            self.say("cannot move, waits")
            self.rest(p("wait_h"), True)

    def stand(self, leg, lab):
        start = gr.to_cell(leg.g, *self.where)
        if lab[start] and (self.trail or (lab == lab[start]).sum() > 0.2 * (lab > 0).sum()):
            return start
        ok = lab > 0 if self.trail else lab == np.bincount(lab.ravel())[1:].argmax() + 1
        free = np.argwhere(ok)
        d = np.hypot(*(free - start).T) * leg.res
        if d.min() > (1.0 if self.trail else p("stand")):
            return start
        start = tuple(free[d.argmin()].tolist())
        self.where = tuple(float(v) for v in leg.xy(start))
        return start

    def retrace(self, stop):
        self.lamps_on = self.lamps and self.pl.lights
        while self.trail and not stop():
            a, b = self.where, self.trail.pop()
            keep = len(self.trail)
            self.where = b
            self.drove(a, b, math.hypot(b[0] - a[0], b[1] - a[1]) / drive_p("careful_speed"), self.square(*b))
            del self.trail[keep:]

    def back_out(self, leg):
        begin, good = self.driven, [None]

        def stop():
            r, c = gr.to_cell(leg.g, *self.where)
            inside = 0 <= r < leg.outside.shape[0] and 0 <= c < leg.outside.shape[1]
            if inside and leg.map.at_cells(r, c) == TOO_ROCKY:
                good[0] = None
            elif good[0] is None:
                good[0] = self.driven
            return (good[0] is not None and self.driven - good[0] >= p("back_out")) \
                or self.driven - begin > p("back_most") or self.st.soc <= self.reserve
        stop()
        if good[0] is None or leg.verdict == "too rocky":
            self.retrace(stop)

    def look_round(self, leg, start, goal):
        x, y = leg.xy(start)
        leg.pos, leg.goal, leg.trail = start, goal, [start]
        if self.blind:
            return
        for a in np.arange(0.0, 360.0, 360.0 / 7):
            mix = self.light_at(self.square(x, y), a)
            leg.eyes.look(x, y, a, mix)
            if leg.judge:
                leg.map.update(x, y, mix)
        if leg.judge:
            leg.map.classes()

    def learn(self, leg, end):
        ro = leg.g["rocks"]
        new = leg.hit | leg.low
        self.hits += [self.driven] * len(new)
        self.felt += [(ro["x"][i], ro["y"][i], ro["D"][i]) for i in new]
        self.small += len(leg.small)
        self.steep += leg.steep
        self.looks += leg.looks
        self.careful_m += leg.careful_m
        if not leg.judge:
            return
        m, k, res = leg.map, leg.map.k, leg.res
        a, b = np.nonzero(m.area > 25.0)
        idx = np.array([self.square(leg.g["x0"] + (v + 0.5) * k * res, leg.g["y0"] - (u + 0.5) * k * res)
                        for u, v in zip(a, b)], dtype=int)
        rocks = m.rocks()[a, b]
        here = leg.square(leg.pos)
        for s in np.unique(idx):
            v = np.average(rocks[idx == s], weights=m.area[a, b][idx == s])
            self.router.mark(s, BAD if v > rocky_p("too_rocky") else rt.CAREFUL if v > rocky_p("careful") else EASY)
        for x, y, _ in self.felt[len(self.felt) - len(new):]:
            if self.router.level.flat[self.square(x, y)] in (rt.UNSEEN, EASY):
                self.router.mark(self.square(x, y), rt.CAREFUL)
        if end in GROUND:
            self.router.close(self.shut(leg, here))

    def shut(self, leg, here):
        level = self.router.level.flat
        plan = leg.plan.path() if hasattr(leg, "plan") else None
        if plan is not None:
            for c in plan[leg.map.at_cells(plan[:, 0], plan[:, 1]) == TOO_ROCKY]:
                v = leg.square(tuple(c))
                if v != here and level[v] != BAD:
                    return v
        i = self.path.index(here) if here in self.path else 0
        ahead = [v for v in self.path[i + 1:] if level[v] != BAD]
        return ahead[0] if ahead else self.path[-1]

    def charge(self):
        w, st = self.w, self.st
        self.charges += 1
        self.say("charging")
        start = st.t
        while st.soc < p("charge_to") * w.cap and st.t - start < 48.0:
            if not w.charging(self.square(*self.where), st.t):
                break
            st.idx = self.square(*self.where)
            w.stop(st, 0.25)
        self.say("charged", hours=round(float(st.t - start), 1))

    def rest(self, hours, hibernate):
        self.st.idx = self.square(*self.where)
        return self.w.stop(self.st, hours, hibernate=hibernate)

    def repair(self):
        st, w = self.st, self.w
        self.fault = False
        st.faults += 1
        if st.hazard >= st.next_fault:
            st.next_fault = st.hazard + self.rng.exponential()
        here = self.on_map()
        if self.rng.random() < p("can_drive") and not w.charging(here, st.t):
            r = self.router.way_home(here, self.hour(), st.soc, self.reserve)
            if r["path"] and r["back"] < w.idle(False) * w.T_rec:
                self.say("fault, drives to sunlight")
                if self.to_sun(r["path"], stays=r["stays"]) == "battery empty":
                    return False
                return self.rest(w.T_rec, False)
        self.say("fault, waits here")
        return self.rest(w.T_rec, False)

    def to_sun(self, path, aim="sun", left=None, points=None, stays=True):
        left = self.ahead(path) if left is None else left
        end = self.drive_to(path, aim, left, self.reserve, points, not stays) if len(path) > 1 else "sunlight"
        if end == "arrived":
            end = "sunlight" if self.w.charging(self.square(*self.where), self.st.t) else "sunlight is gone"
        if not (self.creeping and end == "sunlight is gone"):
            self.say("in sunlight" if end == "sunlight" else end)
        return end

    def back_on_track(self):
        self.say("drives back on its own track")
        self.retrace(lambda: self.w.charging(self.square(*self.where), self.st.t) or self.st.soc <= self.reserve)
        if self.st.soc <= self.reserve:
            return "battery empty"
        lit = self.w.charging(self.square(*self.where), self.st.t)
        self.say("in sunlight" if lit else "back at the start, no sunlight")
        return "sunlight" if lit else "no sunlight"

    def last_way(self):
        here = self.on_map()
        if not self.lamps and len(self.trail) > 1:
            return self.back_on_track()
        hours = self.sun_comes(here)
        if hours is not None:
            self.say("sleeps until the Sun comes", hours=round(hours, 1))
            self.st.waits += 1
            return "rested" if self.rest(max(hours, 0.5), True) else "battery empty"
        nap = self.sun_near(here) if self.lamps else None
        if nap:
            self.say("sleeps, then drives to sunlight", hours=round(nap[0], 1))
            self.st.waits += 1
            return "rested" if self.rest(nap[0], True) else "battery empty"
        r = self.router.way_home(here, self.hour(), self.st.soc, self.reserve, through=True)
        if r["path"] is None and self.lamps:
            for through in (False, True):
                last = self.router.way_home(here, self.hour(), math.inf, 0.0, through)
                if last["path"] and last["back"] <= p("last_try") * (self.st.soc - self.reserve):
                    self.say("tries for sunlight with the last battery" + (" over rocky ground" if through else ""),
                             squares=len(last["path"]))
                    self.creeping = through
                    end = self.to_sun(last["path"], left=np.zeros(len(last["path"])), stays=last["stays"])
                    self.creeping = False
                    return end
        if r["path"] is None:
            self.say("sleeps and waits for the Sun")
            self.st.waits += 1
            return "rested" if self.rest(p("wait_h"), True) else "battery empty"
        self.say("creeps to sunlight " + ("over rocky ground" if self.lamps else "in the dark"), squares=len(r["path"]))
        self.creeping = True
        end = self.to_sun(r["path"])
        self.creeping = False
        if not self.lamps:
            self.trail = self.trail[-1:]
        return end

    def give_up(self, why):
        self.say("gives up the target", why=why)
        self.why = why
        self.turn_back()

    def turn_back(self):
        self.want, self.turned = None, (self.driven, len(self.hits))
        self.router.unseen = rt.p("unseen_home")
        self.old = np.array(self.trail[::-1]) if len(self.trail) > 1 else None

    def old_way(self):
        if self.old is None:
            return None
        d = np.hypot(*(self.old - self.where).T)
        if d.min() > p("old_near"):
            return None
        xy = np.vstack([self.where, self.old[d.argmin():]])
        path, points, metres = [], [], []
        s = np.array([self.square(*v) for v in xy])
        cut = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
        for a, b in zip(cut[:-1], cut[1:]):
            v = int(s[a])
            if v in path:
                k = path.index(v) + 1
                del path[k:], points[k:], metres[k:]
                continue
            path.append(v)
            points.append(tuple(xy[(a + b) // 2]))
            metres.append(np.hypot(*np.diff(xy[max(a - 1, 0):b], axis=0).T).sum())
            if self.router.sun_at(v, self.hour() + sum(metres) / load_p("v_drive") / 3600.0, rt.p("stay_h")):
                break
        else:
            return None
        plain = sum(math.dist(self.centre(a), self.centre(b)) for a, b in zip(path[:-1], path[1:]))
        left = self.ahead(path, max(sum(metres) / plain, 1.0) if plain else 1.0)
        return dict(path=path, points=points, left=left, back=float(left[0]))

    def go_home(self, here):
        spare = self.st.soc - self.reserve
        new, old = self.router.way_home(here, self.hour(), self.st.soc, self.reserve), self.old_way()
        old = old if old and old["back"] <= spare else None
        if new["path"] is None and old is None:
            return self.last_way()
        best = min(v["back"] for v in (new, old) if v and v["path"])
        nap = self.sun_near(here) if best > p("nap_from") else None
        if nap and nap[1] <= p("sleep_first") * best:
            self.say("sleeps, then drives to sunlight", hours=round(nap[0], 1))
            self.st.waits += 1
            return "rested" if self.rest(nap[0], True) else "battery empty"
        use_old = old and (new["path"] is None or old["back"] <= p("old_path") * new["back"])
        cost = {k: round(float(v["back"])) for k, v in (("old", old), ("new", new)) if v and v["path"]}
        self.back = self.back or ("old" if use_old else "new")
        if not use_old:
            cross = self.router.way_home(here, self.hour(), self.st.soc, self.reserve, through=True)["path"] or []
            bad = [i for i, v in enumerate(cross) if i and self.router.level.flat[v] == BAD]
            if bad:
                return self.cross(cross[:bad[-1] + 2], len(bad))
        self.say("goes home on the old path" if use_old else "goes home on a new path",
                 squares=len((old if use_old else new)["path"]), **cost)
        if use_old:
            return self.to_sun(old["path"], left=old["left"], points=old["points"])
        return self.to_sun(new["path"], stays=new["stays"])

    def cross(self, path, n):
        self.say("crosses rocky ground, the way around is too long", squares=n)
        self.creeping = True
        end = self.to_sun(path)
        self.creeping = False
        return end

    def progress(self):
        return self.st.t, self.driven, self.want, int(self.router.closed.sum())

    def step(self):
        w, st = self.w, self.st
        here = self.on_map()
        if self.want is None:
            if w.charging(here, st.t):
                if self.safe_here(here):
                    return "home"
                if not self.lamps or not self.router.way_home(here, self.hour(), st.soc, self.reserve)["stays"]:
                    return "home"
            if not self.lamps:
                return self.last_way()
            return self.go_home(here)
        left = math.dist(self.where, self.centre(self.want))
        if left < self.best - p("closer_m"):
            self.best, self.tries = left, 0
        if self.driven - self.low_at > 40.0:
            self.extra = 0.0
        r = self.router.plan(here, self.want, self.hour(), st.soc - self.extra, w.cap, self.reserve, self.fill)
        if r["action"] == "charge" and self.charges >= p("charges_max"):
            r = dict(r, action="home", reason="too many charges")
        if r["action"] == "charge":
            self.say("goes to charge", squares=len(r["path"]))
            end = self.to_sun(r["path"], "charge")
            if end == "sunlight":
                self.charge()
            return end
        if r["action"] == "go":
            path = r["path"]
            self.say("goes on", squares=len(path), spare=round(r["spare"]))
            left = self.ahead(path) + r["home"]
            end = self.drive_to(path, "target", left, self.floor) if len(path) > 1 else "arrived"
            if end == "arrived":
                self.reached = True
                self.say("target")
                self.turn_back()
            else:
                self.say(end)
            return end
        self.give_up(r["reason"])
        return "planned"

    def fly(self, target, start, hour, kappa=1.0, fail_lamps_at=None):
        w, st = self.w, self.st
        self.kappa, self.fail_lamps_at = kappa, fail_lamps_at
        self.floor = w.cap - budget_Wh()
        dy, dx = np.gradient(self.pl.terr["z"], np.array(w.ys), np.array(w.xs))
        self.slope = dx, dy
        st.t = t0 = float(hour)
        self.where, self.want, self.why = self.centre(start), int(target), None
        self.best = math.inf
        self.say("depart")
        result, idle = None, 0
        while result is None:
            was = self.progress()
            end = self.step()
            idle = idle + 1 if self.progress() == was else 0
            if end == "home":
                result = "done" if self.reached else "home without the target"
            elif end == "fault":
                end = "rested" if self.repair() else "battery empty"
            elif end in ("headlights failed", "too dark"):
                if self.want is not None:
                    self.give_up("no headlights in the dark")
            elif end in GROUND:
                self.tries += 1
                st.reroutes += 1
                if self.want is not None and self.tries > p("tries_max"):
                    self.give_up("too many new routes")
            if idle >= 4 and end != "home":
                idle = 0
                self.say("nothing changed, waits")
                end = "rested" if self.rest(1.0, True) else "battery empty"
            if end == "battery empty":
                result = "lost"
            elif result is None and st.t - t0 > p("max_h"):
                result = "out of time"
        self.say(result)
        at, before = self.turned or (self.driven, len(self.hits))
        return dict(back=self.back, driven_back=round(self.driven - at), hits_back=len(self.hits) - before, result=result, reached=self.reached, reason=self.why, hours=round(float(st.t - t0), 2),
                    driven=round(self.driven), battery_min=round(st.min_soc), battery_end=round(st.soc),
                    hits=len(self.hits), small=self.small, steep=self.steep, new_routes=st.reroutes,
                    charges=self.charges, faults=st.faults, used=round(st.ledger), waits=st.waits, careful_m=round(self.careful_m),
                    shadow_m=round(self.dark_m), lamp_m=round(self.lamp_m), looks=self.looks)


def pick_target(planner, hour, seed=0, share=0.6):
    dep = planner.departure(hour)
    ok = np.flatnonzero(planner.terr["passable"].ravel() & ~dep["lit"].ravel() & planner.accepts(dep))
    if ok.size == 0:
        return None
    cost = planner.round_trip(dep)[ok]
    t = int(ok[np.argsort(cost)[min(int(share * ok.size), ok.size - 1)]])
    return outbound_path(dep, t)[0], t


def safe_to_start(world, planner, start, target, hour):
    # to the target and back to sunlight that lasts, within the budget
    trip = Trip(world, planner, faults=False)
    trip.st.t = hour
    return trip.router.new_route(int(start), int(target), hour, world.cap, world.cap - budget_Wh())["action"] == "go"


def easy_start(world, start, seed, share):
    r, c = divmod(int(start), world.shape[1])
    x, y = np.array([world.xs[c]]), np.array([world.ys[r]])
    while gr.rockiness(x, y, gr.rocky_areas(np.r_[x - 60, x + 60], np.r_[y - 60, y + 60], seed, share))[0] > 0:
        seed += 1000
    return seed


def show(trip, out):
    for e in trip.log:
        more = "".join(f"   {k} {v}" for k, v in e.items() if k in ("why", "squares", "spare", "hours", "old", "new"))
        print(f"  {e['t']:7.2f} h{e['battery']:6d} Wh{e['driven']:6d} m   {e['event']}{more}")
    print(f"\n  {out['result']}: {out['hours']:.1f} h, {out['driven']} m driven, {out['shadow_m']} m in shadow, "
          f"{out['careful_m']} m careful")
    print(f"  battery never below {out['battery_min']} Wh, tall rocks hit {out['hits']}, new routes {out['new_routes']}, "
          f"charges {out['charges']}, faults {out['faults']}")


def picture(trip, out, target, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    w, t = trip.w, np.array(trip.track)
    x, y = t[:, 1], t[:, 2]
    gx, gy = trip.centre(target)
    pad = 160.0
    box = min(x.min(), gx) - pad, max(x.max(), gx) + pad, min(y.min(), gy) - pad, max(y.max(), gy) + pad
    lit = trip.router.costs(trip.log[0]["t"])[3]
    m = np.where(~trip.pl.terr["passable"], 0, np.where(lit, 2, 1))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw=dict(width_ratios=(1.25, 1)))
    ext = [w.xs[0] - 20, w.xs[-1] + 20, w.ys[-1] - 20, w.ys[0] + 20]
    ax.imshow(m, cmap=ListedColormap(["#8f949b", "#c9d6e2", "#fff6dc"]), vmin=0, vmax=2, extent=ext, interpolation="none")
    for r, c in np.argwhere(trip.router.level == BAD):
        ax.add_patch(plt.Rectangle((w.xs[c] - 20, w.ys[r] - 20), 40, 40, color="#cf3f3b", alpha=0.7, lw=0))
    after = next((e["t"] for e in trip.log if e["event"] == "target"), np.inf)
    there = t[:, 0] <= after
    ax.plot(x[there], y[there], color="#257de0", lw=1.7)
    ax.plot(x[~there], y[~there], color="#00b894", lw=1.7)
    ax.plot(x[0], y[0], "o", color="#257de0", mec="white", ms=8)
    ax.plot(gx, gy, "*", color="#191919", mec="white", ms=14)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal")
    ax.set_xlabel("metres")
    ax.set_ylabel("metres")
    h = np.r_[[e["t"] for e in trip.log], t[:, 0]]
    b = np.r_[[e["battery"] for e in trip.log], t[:, 3]]
    k = np.argsort(h, kind="stable")
    bx.plot(h[k] - h.min(), b[k] / 1000.0, color="#257de0", lw=1.8)
    bx.axhline(trip.floor / 1000.0, color="#cf3f3b", lw=1, ls="--")
    names = {"charging": "charging", "fault, waits here": "fault", "fault, drives to sunlight": "fault", "target": "target",
             "headlights failed": "headlights failed", "battery low": "battery low"}
    used = []
    for e in trip.log:
        if e["event"] in names and all(abs(e["t"] - v) > 0.06 * np.ptp(h) for v in used):
            used.append(e["t"])
            bx.annotate(names[e["event"]], (e["t"] - h.min(), e["battery"] / 1000.0), xytext=(4, 10),
                        textcoords="offset points", fontsize=8, color="#191919")
            bx.plot(e["t"] - h.min(), e["battery"] / 1000.0, "o", color="#191919", ms=4)
    bx.set_xlabel("hours since departure")
    bx.set_ylabel("battery (kWh)")
    bx.set_ylim(min(b.min(), trip.floor) / 1000.0 - 0.3, w.cap / 1000.0 + 0.3)
    bx.margins(x=0.08)
    bx.grid(axis="y", color="#e7e7e7", lw=0.8)
    for a in (ax, bx):
        a.tick_params(labelsize=8, length=2)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    line = plt.Line2D
    handles = [Patch(fc="#fff6dc", ec="#c2c2c2", label="Sunlight at departure"), Patch(color="#c9d6e2", label="Shadow"),
               Patch(color="#8f949b", label="Too steep"), Patch(color="#cf3f3b", alpha=0.7, label="Found too rocky"),
               line([], [], color="#257de0", lw=2, label="To the target"), line([], [], color="#00b894", lw=2, label=f"Back, {out['back']} path" if out["back"] else "Back"),
               line([], [], color="#191919", marker="*", ls="", ms=10, label="Target"),
               line([], [], color="#cf3f3b", ls="--", label="30% budget")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs("figures", exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def save(trip, out, target, path, quiet=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rocky = [[int(r), int(c)] for r, c in np.argwhere(trip.router.level == BAD)]
    with open(path, "w") as f:
        json.dump(dict(out=out, target=int(target), seed=trip.seed, ground=trip.ground, share=trip.share,
                       columns=["hour", "x", "y", "battery", "sunlight", "headlights"], track=trip.track,
                       log=trip.log, too_rocky=rocky), f)
    if not quiet:
        print(f"  wrote {path}")


def inputs(kappa=1.0, rate="2023"):
    import montecarlo as mc
    import rasterio
    from horizon_field import WIDE
    d = mc.load_inputs()
    with rasterio.open(WIDE) as f:
        crs = f.crs
    return (World(d["terr"], d["H"], d["q"], rate), Planner("aware", d["terr"], d["H"], d["q"], kappa, rate),
            gr.base_from_dem(crs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", type=float, default=360.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--share", type=float, default=0.3, help="rocky share of the ground")
    ap.add_argument("--far", type=float, default=0.6, help="0 = nearest target, 1 = furthest within the budget")
    ap.add_argument("--no-faults", action="store_true")
    a = ap.parse_args()
    world, planner, base_fn = inputs()
    got = pick_target(planner, a.hour, share=a.far)
    if got is None:
        sys.exit("no shadow target within budget at this hour, try another --hour")
    start, target = got
    if not safe_to_start(world, planner, start, target, a.hour):
        sys.exit("not safe to start: no way back to lasting sunlight within budget, try another --hour or --far")
    trip = Trip(world, planner, share=a.share, seed=easy_start(world, start, a.seed, a.share), base_fn=base_fn,
                faults=not a.no_faults, record=True)
    print(f"\nTRIP, t = {a.hour:.0f} h, {a.share:.0%} of the ground rocky, budget {budget_Wh():.0f} Wh\n")
    out = trip.fly(target, start, a.hour)
    show(trip, out)
    picture(trip, out, target, "figures/trip.png")
    save(trip, out, target, "results/trips/trip.json")
    print()


if __name__ == "__main__":
    main()
