import sys
sys.path.insert(0, "src/mdp")

import copy
import math
import queue
import threading
import numpy as np
from scipy.spatial import cKDTree

import ground as gr
import route as rt
import trip as tr
from execute import outbound_path
from export import CHARGE, DRIVE, FINE_NEAR, FINE_STEP, MM, SLEEP, SMALL_NEAR, TRACK, WAIT, Pack, middle, thin, tile, tiles_near
from loads import p as load_p
from mdp_trip import MdpTrip, choice
from planner import charge_power
from solver import HOME, STAY, Halted, Solver
from sun_geometry import SYNODIC_HOURS

EVERY = 30.0       # m
AHEAD = 2          # parts made before the page asks for them
SHARE, ROCKS = 0.3, 7     # rocky share of the ground and its seed, the same for every live trip
STEP_H, CHARGE_H = 0.25, 72.0     # h
LATER_H = 8.0     # h, the way home must still be there
REACH = 0.8       # share of the battery a trip may plan with
STAYS = [0, 1, 2, 3, 5, 8, 12, 18, 24]     # h
WHY = {"target is too rocky": "This place is too rocky.",
       "no way to the target": "There is no way to drive there.",
       "no way home from the target": "There is no safe way back to sunlight from there at this time.",
       "not enough battery": "The battery is not enough for the way there and back."}


class Stopped(Exception):
    pass


def remember(router, rest):
    router.level[:], router.closed[:] = rest["level"], rest["closed"]


class Live(MdpTrip):

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.parts = queue.Queue(maxsize=AHEAD)
        self.stop, self.go = threading.Event(), threading.Event()
        self.hours, self.state, self.power, self.ready = 0.0, None, (0.0, 0.0), None
        self.rows, self.routes, self.told, self.sent = [], [], 0, 0.0
        self.tiles, self.small_rocks, self.last, self.stands = set(), [], None, None
        self.spend = self.w.spend
        self.w.spend = self.spent

    def go_on(self, rest, battery):
        # keeps the place, the rocks and what the rover already knows
        st = self.st
        st.soc = st.soc0 = st.min_soc = battery
        self.stands, self.trail, self.felt = rest["where"], [rest["where"]], list(rest["felt"])
        remember(self.router, rest)

    def think(self, here):
        # the first decision was already made when the place was chosen
        if self.ready:
            self.solver, o = self.ready
            self.solver.trip, self.solver.router, self.ready = self, self.router, None
            return o
        return super().think(here)

    def say(self, event, **more):
        if event == "sun moved":
            event = "thinks again"
        if event == "depart" and self.stands:
            self.where = self.stands
        super().say(event, **more)

    # recording

    def spent(self, st, load, P_sun, dt):
        self.spend(st, load, P_sun, dt)
        self.power = load, P_sun
        if self.state is not None:
            self.row(self.where, P_sun > 0.0, False, self.state)

    def row(self, at, lit, lamps, state):
        if self.stop.is_set():
            raise Stopped
        self.rows.append((self.st.t, *at, self.st.soc, lit, lamps, state, *self.power))

    def drove(self, a, b, seconds, idx):
        n = self.driven
        super().drove(a, b, seconds, idx)
        if self.driven > n:
            lit = self.sun(idx)[0]
            self.row(b, lit, self.lamps_on and not lit, DRIVE)
            if self.driven - self.sent >= EVERY:
                self.send()

    def rest(self, hours, hibernate):
        self.state = SLEEP if hibernate else CHARGE if self.want is not None and self.did == STAY else WAIT
        try:
            return super().rest(hours, hibernate)
        finally:
            self.state = None

    def charge(self):
        self.state = CHARGE
        try:
            super().charge()
        finally:
            self.state = None

    def drive_to(self, path, aim, *a, **k):
        self.routes.append(dict(t=self.st.t - self.hour0, squares=[int(v) for v in path]))
        return super().drive_to(path, aim, *a, **k)

    # the target

    def turn_back(self, *a, **k):
        out = super().turn_back(*a, **k)
        if self.reached and not self.go.is_set():
            self.send(waiting=dict(stays=self.stays()))
            while not self.go.wait(0.2):
                if self.stop.is_set():
                    raise Stopped
            if self.hours > 0.0:
                self.rest(self.hours, False)
                self.say("leaves the target")
        return out

    def stays(self):
        # battery and way home after some hours at the target
        w, here, out = self.w, self.on_map(), []
        router = rt.LiveRouter(self.pl, self.light)
        router.level[:] = self.router.level
        for h in STAYS:
            st = copy.copy(self.st)
            st.idx, st.trace = here, None
            alive = w.stop(st, float(h)) if h else True
            back = router.way_home(here, float(w.plan_time(st.t)), st.soc, self.reserve) if alive and st.soc > self.reserve else {}
            need = back.get("back")
            out.append(dict(hours=h, battery=float(st.soc), home=need, safe=need is not None and need <= st.soc - self.reserve))
        return out

    # parts for the page

    def send(self, **more):
        t0, (mx, my) = self.hour0, middle(self.w)
        pack = Pack()
        rows = thin([self.last] + self.rows)[1:] if self.rows else np.zeros((0, len(TRACK)))
        if self.rows:
            self.last = self.rows[-1]
        first = not self.tiles
        if first:
            rows = np.vstack([self.first, rows])
        at = np.vstack([rows[:, 1:3], [self.last[1:3]]])
        new = [c for c in map(tuple, tiles_near(at, FINE_NEAR).tolist()) if c not in self.tiles]
        made = [tile(a, b, self) for a, b in new]
        self.tiles.update(new)
        low = np.array([z.min() for z, _ in made])
        pack.add("tiles", np.stack([np.rint((z - v) / MM) for (z, _), v in zip(made, low)]) if made else np.zeros((0, 81, 81)), "u2")
        pack.add("tile_at", np.c_[np.array(new) * gr.TILE - (mx, my), low] if made else np.zeros((0, 3)))

        tall, limit = [], gr.p("rock_limit")
        for _, r in made:
            tall.append(r[r[:, 3] > limit])
            self.small_rocks.append(r[r[:, 3] <= limit])
        rest = np.concatenate(self.small_rocks) if self.small_rocks else np.zeros((0, 4))
        near = cKDTree(at).query(rest[:, :2])[0] <= SMALL_NEAR if len(rest) else np.zeros(0, dtype=bool)
        self.small_rocks = [rest[~near]]
        rocks = np.concatenate(tall + [rest[near]]) if tall or len(rest) else np.zeros((0, 4))
        rocks[:, :2] -= mx, my
        pack.add("rocks", rocks)

        rows[:, 0] -= t0
        rows[:, 1:3] -= mx, my
        pack.add("track", rows)
        log = [dict(e, t=e["t"] - t0, x=e["x"] - mx, y=e["y"] - my) for e in self.log[self.told:]]
        part = dict(more, log=log, routes=self.routes, driven=self.driven, done=more.get("done", False))
        self.told, self.routes, self.rows, self.sent = len(self.log), [], [], self.driven
        while True:
            if self.stop.is_set():
                raise Stopped
            try:
                return self.parts.put((part, pack), timeout=0.2)
            except queue.Full:
                pass

    def run(self, target, start, hour):
        self.hour0 = float(hour)
        x, y = self.stands or self.centre(start)
        lit = self.w.cell_sun(*divmod(int(start), self.w.shape[1]), self.hour0)[0]
        self.first = self.last = (self.hour0, x, y, self.st.soc, lit, False, DRIVE, 0.0, 0.0)
        self.out = self.error = None
        try:
            self.out = self.fly(target, start, hour)
            self.send(done=True, out=self.out)
        except (Stopped, Halted):
            pass
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            raise
        finally:
            del self.w.spend


class Planner:

    def __init__(self):
        self.world, self.planner, self.base = tr.inputs()
        self.sight = tr.Sight()
        self.trip = self.thread = self.dep = self.rest = self.near = self.thinking = self.decided = None
        self.planner.starts = self.lasting
        t = MdpTrip(self.world, self.planner, faults=False)
        t.router.prices(0.0)
        # the first run translates the solver, so a short one is done here
        t.kappa, s = 1.0, Solver(t)
        s.H = 2
        s.solve(int(np.flatnonzero(self.planner.terr["passable"])[0]), None, 0.0, self.world.cap)

    def lasting(self, hour, cells):
        # sunlight that lasts, or comes back before the battery runs out asleep
        t = tr.Trip(self.world, self.planner, faults=False)
        t.st.t = hour
        asleep = int((t.st.soc - t.reserve) * tr.p("sleep_share") / load_p("P_hibernate"))
        lit = t.power_ahead(cells, np.arange(0.0, asleep + 12.0)) >= charge_power()
        stay = lit[:int(rt.p("stay_h")) + 1].all(axis=0)
        dark = np.where(lit.all(axis=0), 0, lit.argmin(axis=0))
        ahead = np.arange(len(lit))[:, None]
        back = np.where((lit & (ahead >= dark)).any(axis=0), (lit & (ahead >= dark)).argmax(axis=0), len(lit))
        again = [lit[np.minimum(back + k, len(lit) - 1), np.arange(len(cells))] for k in range(3)]
        return stay | (lit[0] & (back - dark <= asleep) & np.all(again, axis=0))

    def decide(self, trip, cell, start, hour, battery):
        # what the rover itself thinks of this target
        s = self.thinking = Solver(trip)
        try:
            return s, s.solve(int(start), int(cell), hour, battery)
        finally:
            self.thinking = None

    def known(self, cell, hour, onward):
        d = self.decided
        return d["found"] if d and d["asked"] == (int(cell), float(hour), onward) else None

    def hurry(self):
        # a newer click is waiting
        s = self.thinking
        if s is not None:
            s.halt[0] = 1

    def departure(self, hour):
        if self.dep is None or self.dep[0] != hour:
            self.end()
            pl = self.planner
            pl.departs.clear()
            d = pl.departure(hour)
            ok = pl.terr["passable"].ravel() & ~d["lit"].ravel()
            cost = pl.round_trip(d) * rt.p("detour")
            self.dep = hour, d, ok, cost, ok & (cost <= REACH * self.world.cap)
        return self.dep[1:]

    def places(self, hour):
        return self.departure(hour)[3]

    def check(self, cell, hour):
        pl, w, most = self.planner, self.world, REACH * self.world.cap
        self.end()
        if self.known(cell, hour, False):
            return self.known(cell, hour, False)
        dep, _, cost, ok = self.departure(hour)
        if not pl.terr["passable"].flat[cell]:
            return dict(ok=False, why="This place is too steep to drive.")
        if dep["lit"].flat[cell]:
            return dict(ok=False, why="This place is in sunlight now. Choose a dark one.")
        if not np.isfinite(cost[cell]):
            return dict(ok=False, why="There is no way to drive there from sunlight that lasts.")
        if not ok[cell]:
            return dict(ok=False, why="It is too far for the battery.", need=float(cost[cell]), budget=most)
        start = int(outbound_path(dep, cell)[0])
        trip = MdpTrip(w, pl, faults=False)
        trip.kappa, trip.st.t = 1.0, hour
        r = trip.router.new_route(start, cell, hour, w.cap, w.cap - most)
        if r["action"] != "go":
            return dict(ok=False, why=WHY.get(r["reason"], "There is no safe way there and back at this time."))
        return self.way(trip, cell, start, hour, w.cap, r, most, False)

    # the next target, from where the rover stands

    def stay(self):
        t, w = self.trip, self.world
        here = t.on_map()
        r = dict(t=float(t.st.t) % SYNODIC_HOURS, soc=float(t.st.soc), where=t.where, cell=here, share=t.share, seed=t.seed,
                 level=t.router.level.copy(), closed=t.router.closed.copy(), felt=list(t.felt), name=getattr(t, "name", None))
        self.end()
        self.rest, self.near, self.decided = r, None, None
        hour, soc, full = r["t"], r["soc"], tr.p("charge_to") * w.cap
        while soc < full and hour - r["t"] < CHARGE_H and w.charging(here, hour):
            hour += STEP_H
            soc = self.pause(r, hour)
        if soc < full:
            # the sunlight ends first, so take the time with the most places in reach
            tries = np.linspace(r["t"], hour, 5).tolist()
            hour = max(tries, key=lambda h: int(self.onward(h)[2].sum()))
        return dict(begin=r["t"], hour=hour, start=here)

    def pause(self, r, hour):
        w, st = self.world, tr.State()
        st.t, st.idx, st.trace, st.ledger = r["t"], r["cell"], None, 0.0
        st.soc = st.min_soc = r["soc"]
        while hour - st.t > 1e-6:
            if not w.stop(st, min(STEP_H, hour - st.t), hibernate=not w.charging(st.idx, st.t)):
                return None
        return float(st.soc)

    def onward(self, hour):
        if self.near is None or self.near[0] != hour:
            r, pl, w = self.rest, self.planner, self.world
            soc = self.pause(r, hour)
            if soc is None:
                raise ValueError("The rover cannot wait that long here, its battery would run out.")
            d = self.departure(hour)[0]
            later = pl.departure((hour + LATER_H) % SYNODIC_HOURS)
            trip = MdpTrip(w, pl, faults=False, battery=soc)
            trip.kappa, trip.st.t = 1.0, hour
            remember(trip.router, r)
            need = trip.router.look(r["cell"], hour)["cost"] + np.maximum(np.ravel(d["home"]), np.ravel(later["home"])) * rt.p("detour")
            ok = pl.terr["passable"].ravel() & ~d["lit"].ravel() & (need <= soc - (1.0 - REACH) * w.cap)
            self.near = hour, soc, need, ok, trip
        return self.near[1:]

    def check_onward(self, cell, hour):
        self.end()
        if self.known(cell, hour, True):
            return self.known(cell, hour, True)
        soc, need, ok, trip = self.onward(hour)
        dep, r = self.departure(hour)[0], self.rest
        floor = (1.0 - REACH) * self.world.cap
        if not self.planner.terr["passable"].flat[cell]:
            return dict(ok=False, why="This place is too steep to drive.")
        if dep["lit"].flat[cell]:
            return dict(ok=False, why="This place is in sunlight then. Choose a dark one.")
        if not np.isfinite(need[cell]):
            return dict(ok=False, why="There is no way to drive there from here.")
        if not ok[cell]:
            return dict(ok=False, why="It is too far for the battery from here.")
        got = trip.router.new_route(r["cell"], cell, hour, soc, floor)
        if got["action"] != "go":
            return dict(ok=False, why=WHY.get(got["reason"], "There is no safe way there and back at this time."))
        return self.way(trip, cell, r["cell"], hour, soc, got, soc - floor, True)

    def way(self, trip, cell, start, hour, battery, r, budget, onward):
        try:
            solver, o = self.decide(trip, cell, start, hour, battery)
        except Halted:
            return dict(ok=False, why="Another place was chosen.")
        if choice(o) == HOME:
            return dict(ok=False, why="The rover would not go there, the risk of losing it is too high.")
        path = [int(v) for v in r["path"]]
        metres = sum(math.dist(trip.centre(a), trip.centre(b)) for a, b in zip(path, path[1:]))
        found = dict(ok=True, start=start, path=path, metres=metres, need=float(r["out"] + r["home"]), budget=budget)
        self.decided = dict(asked=(int(cell), float(hour), onward), found=found, ready=(solver, o))
        return found

    def end(self):
        if self.trip:
            self.trip.stop.set()
            if self.trip.solver:
                self.trip.solver.halt[0] = 1
            self.thread.join()
        self.trip = self.thread = None

    def begin(self, cell, start, hour, share=SHARE, seed=ROCKS, luck=None, onward=False):
        self.end()
        if onward:
            share, seed, battery = self.rest["share"], self.rest["seed"], self.onward(hour)[0]
        else:
            seed = tr.easy_start(self.world, start, seed, share)
        t = self.trip = Live(self.world, self.planner, "patchy", share, seed, self.base, self.sight)
        if onward:
            t.go_on(self.rest, battery)
        if self.known(cell, hour, onward):
            t.ready = self.decided["ready"]
            t.ready[0].halt[0] = 0
        self.decided = None
        if luck is not None:
            t.rng = t.st.rng = np.random.default_rng([luck, 77])
            t.st.next_fault = t.rng.exponential()
        self.thread = threading.Thread(target=t.run, args=(cell, start, hour), daemon=True)
        self.thread.start()
        (x, y), (mx, my) = t.stands or t.centre(start), middle(self.world)
        return dict(at=[x - mx, y - my], share=share, start=int(start), target=int(cell), hour=float(hour), seed=seed, columns=TRACK,
                    states=["drive", "wait", "charge", "sleep"], tile=dict(size=gr.TILE, step=FINE_STEP, unit=MM))
