import sys
sys.path.insert(0, "src/hazards")
sys.path.insert(0, "src/mdp")

import heapq
import json
import math
import numpy as np
from numba import njit

import route as rt
from edges import STEPS, q_sunlit
from loads import p as load_p
from planner import charge_power
from practice import plain_prices
from trip import p as trip_p

CHANCES = "results/chances.json"
PARAMS = {
    "hours": dict(value=60, unit="h", tag="assumed", source="looks this far ahead"),
    "bin": dict(value=100.0, unit="Wh", tag="assumed", source="battery steps of the table"),
    "chunk": dict(value=1.0, unit="h", tag="assumed", source="longest drive between two decisions"),
    "margin": dict(value=1600.0, unit="m", tag="assumed", source="map used around the rover, the target and the nearest sunlight"),
    "loss": dict(value=10.0, unit="targets", tag="assumed", sweep=(3.0, 100.0), source="how bad a lost rover is, one reached target is 1"),
    "hit": dict(value=0.01, unit="targets", tag="assumed", source="price of one tall rock hit"),
    "hour": dict(value=0.005, unit="targets", tag="assumed", sweep=(0.001, 0.02), source="price of one hour, a day costs an eighth of a target"),
    "late": dict(value=0.3, unit="-", tag="assumed", source="share of rovers lost when still in the dark at the end of the table"),
}
GO, SUN, STAY, HOME = range(4)
NAMES = ("go on", "drive to sunlight", "stay here", "give up the target")
AT = np.array([1 / 6, 1 / 2, 5 / 6])      # where on a drive something can happen


class Halted(Exception):
    pass


def p(name):
    return PARAMS[name]["value"]


@njit(cache=True, nogil=True)
def tree(source, lit, label_dark, label_sun, plain_dark, plain_sun, weight, shut, slow, hours, road, dist, risk_sun, risk_dark,
         steps, rows, cols):
    n = rows * cols
    label, E, M, R = np.full(n, np.inf), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    nxt, root, done, F = np.full(n, -1, np.int32), np.full(n, -1, np.int32), np.zeros(n, np.bool_), np.zeros(n, np.float32)
    heap = [(0.0, 0)]
    heap.clear()
    for b in np.flatnonzero(source):
        label[b], root[b] = 0.0, b
        heap.append((0.0, int(b)))
    heapq.heapify(heap)
    while heap:
        _, b = heapq.heappop(heap)
        if done[b]:
            continue
        done[b] = True
        if shut[b] and not source[b]:
            continue
        r, c = b // cols, b % cols
        for k in range(len(steps)):
            i, j = r - steps[k, 0], c - steps[k, 1]
            if i < 0 or j < 0 or i >= rows or j >= cols:
                continue
            a = i * cols + j
            if done[a]:
                continue
            s = 1 if slow[a] or slow[b] else 0
            e = label_sun[s, k, a] if lit[a] else label_dark[s, k, a]
            if not np.isfinite(e):
                continue
            new = label[b] + (e + road * hours[s, k]) * weight[b] + 1e-9
            if new < label[a]:
                label[a], nxt[a], root[a] = new, b, root[b]
                E[a] = E[b] + (plain_sun[s, k, a] if lit[a] else plain_dark[s, k, a])
                F[a] = F[b] + e
                M[a] = M[b] + dist[k]
                R[a] = R[b] + dist[k] * (risk_sun[k] if lit[a] else risk_dark)
                heapq.heappush(heap, (new, a))
    return label.astype(np.float32), E, M, R, nxt, root, F


@njit(cache=True)
def points(a, M, nxt, most, at, out):
    # cells where the ground may stop the rover (0-2), where the drive ends (3) and where a fault may happen (4-6)
    length, b, j = min(M[a], most), a, 0
    while nxt[b] >= 0 and (M[a] - M[nxt[b]] <= most + 1e-3 or b == a):
        before, b = b, nxt[b]
        while j < 3 and M[a] - M[b] >= at[j] * length:
            # a fault is in the nearest cell, but never at the end of the way
            far = nxt[b] < 0 or M[a] - M[b] - at[j] * length > at[j] * length - M[a] + M[before]
            out[j], out[4 + j] = b, before if far else b
            j += 1
    while j < 3:
        out[j], out[4 + j] = b, b
        j += 1
    out[3] = b


@njit(cache=True, nogil=True)
def reach(start, go, sun, most_go, most_sun, at, rest, H, n):
    # cells the rover can be in at every hour
    goM, goN, sunM, sunN, sunR = go[2], go[4], sun[2], sun[4], sun[5]
    mark, out = np.zeros((H + rest + 3, n), np.bool_), np.zeros(7, np.int32)
    mark[0, start] = True
    for h in range(H):
        stack = [int(v) for v in np.flatnonzero(mark[h])]
        while stack:
            a = stack.pop()
            mark[h + 1, a] = True
            for way in range(2):
                M, nxt = (goM[h], goN[h]) if way == 0 else (sunM[h], sunN[h])
                if nxt[a] < 0:
                    continue
                points(a, M, nxt, most_go if way == 0 else most_sun, at, out)
                for b in out:
                    if not mark[h, b]:
                        mark[h, b] = True
                        stack.append(int(b))
                    mark[h + 1, b] = mark[h + rest, b] = mark[h + rest + 1, b] = True
                    s = sunR[h, b]
                    if s >= 0:
                        mark[h + rest, s] = mark[h + rest + 1, s] = True
    return mark


@njit(cache=True, fastmath=True)
def add(V, h, f, i, shift, cut, w, out):
    # adds w times the table rows of cell i for every battery step k, read at k + shift, nothing left when k <= cut
    if w <= 0.0:
        return
    B, hh = V.shape[2], h + int(f)
    g = f - int(f)
    A, C = V[hh, i], V[hh + 1, i] if g > 0.0 else V[hh, i]
    low = math.floor(shift)
    u = shift - low
    first = max(int(math.floor(cut)) + 1, -low)
    last = min(B, B - 1 - low)
    a0, a1, c0, c1 = w * (1.0 - g) * (1.0 - u), w * (1.0 - g) * u, w * g * (1.0 - u), w * g * u
    for m in range(3):
        empty = w * V[h, i, 0, m]
        full = w * ((1.0 - g) * A[B - 1, m] + g * C[B - 1, m])
        for k in range(1, min(first, B)):
            out[k, m] += empty
        for k in range(max(first, 1), last):
            out[k, m] += a0 * A[k + low, m] + a1 * A[k + low + 1, m] + c0 * C[k + low, m] + c1 * C[k + low + 1, m]
        for k in range(max(last, first, 1), B):
            out[k, m] += full


@njit(cache=True, fastmath=True)
def drive(V, T, h, a, ids, tr, sun, at, to_target, speed, block, lost_target, c, rest_gain, rest, out):
    # V: table if the trip goes on, T: table after the target is reached or given up
    use, can_drive, idle_rest, extra, per_m, per_h = c
    E, M, R, nxt, sE, root, sF = tr[1], tr[2], tr[3], tr[4], sun[1], sun[5], sun[6]
    end = at[3]
    dR, dM = R[h, a] - R[h, end], M[h, a] - M[h, end]
    some = dR + block * dM
    calm = math.exp(-some)
    there = to_target and nxt[h, end] < 0
    out[:] = 0.0
    need = (E[h, a] - E[h, end]) * use
    add(T if there else V, h, dM / speed, ids[end], -need, need, calm, out)
    if some > 0.0:
        fault, third = dR / some, math.exp(-some / 3.0)
        for j in range(3):
            part = third ** j * (1.0 - third)
            b = at[4 + j]
            f, need = (M[h, a] - M[h, b]) / speed, (E[h, a] - E[h, b]) * use
            s, w = root[h, b], part * fault
            # waits for the repair here, or drives to sunlight first when that costs less and no new fault stops it
            drives = can_drive if s >= 0 and s != b and sF[h, b] * use < idle_rest else 0.0
            again = drives * (1.0 - math.exp(-sun[3][h, b]))
            drives -= again
            add(V, h + rest, f, ids[b], rest_gain[h, b] - need, need, w * (1.0 - drives - again), out)
            if again > 0.0:
                more = need + 0.5 * sE[h, b] * use
                add(V, h + rest, f, ids[b], rest_gain[h, b] - more, more, w * again, out)
            if drives > 0.0:
                more = need + sE[h, b] * use
                add(V, h + rest, f, ids[s], rest_gain[h, s] - more, more, w * drives, out)
            b = at[j]
            f, need = (M[h, a] - M[h, b]) / speed, (E[h, a] - E[h, b]) * use
            add(V, h, f, ids[b], -need - extra, need + extra, part * (1.0 - fault) * (1.0 - lost_target), out)
            add(T, h, f, ids[b], -need - extra, need + extra, part * (1.0 - fault) * lost_target, out)
    price = dM * per_m + dM / speed * per_h
    for k in range(1, out.shape[0]):
        out[k, 0] -= price
        if there:
            out[k, 0] += calm
            out[k, 1] += calm


@njit(cache=True, nogil=True)
def backwards(mark, ids, go, sun, speed_go, speed_sun, chunk, at, rest, H, B, home, gain, rest_gain, block_go, block_sun, lost_target,
              c, loss, late, passes, halt):
    n, per_h = int(ids.max()) + 1, c[5]
    most_g, most_s = speed_go * chunk, speed_sun * chunk
    U, W = np.zeros((mark.shape[0], n, B, 3), np.float32), np.zeros((mark.shape[0], n, B, 3), np.float32)
    best, best_home = np.full((H, n, B), 3, np.int8), np.full((H, n, B), 2, np.int8)
    for V in (U, W):
        V[:, :, 0, 0], V[:, :, 0, 2] = -loss, 1.0
        for h in range(H, mark.shape[0]):
            for a in np.flatnonzero(mark[h]):
                if not home[H, a]:
                    V[h, ids[a], 1:, 0], V[h, ids[a], 1:, 2] = -loss * late, late
    at_g, at_s, got, row = np.zeros(7, np.int32), np.zeros(7, np.int32), np.zeros((B, 3)), np.zeros((B, 3))
    for h in range(H - 1, -1, -1):
        if halt[0]:
            break
        cells = np.flatnonzero(mark[h])
        for a in cells[np.argsort(sun[0][h][cells])]:
            i = ids[a]
            if home[h, a]:
                continue
            row[:] = 0.0
            add(W, h + 1, 0.0, i, gain[h, a], 0.0, 1.0, row)
            row[:, 0] -= per_h
            if sun[4][h, a] >= 0:
                points(a, sun[2][h], sun[4][h], most_s, at, at_s)
                drive(W, W, h, a, ids, sun, sun, at_s, False, speed_sun, block_sun, 0.0, c, rest_gain, rest, got)
                for k in range(1, B):
                    if got[k, 0] > row[k, 0]:
                        row[k], best_home[h, i, k] = got[k], 1
            W[h, i, 1:] = row[1:]
        for a in cells:
            U[h, ids[a]] = W[h, ids[a]]
        order = cells[np.argsort(go[0][h][cells])]
        for turn in range(passes):
            change = 0.0
            for a in order:
                i = ids[a]
                row[:] = W[h, i]
                act = best[h, i]
                act[:] = 3
                got[:] = 0.0
                add(U, h + 1, 0.0, i, gain[h, a], 0.0, 1.0, got)
                for k in range(1, B):
                    if got[k, 0] - per_h > row[k, 0] + 1e-6:
                        row[k], act[k] = got[k], 2
                        row[k, 0] -= per_h
                if sun[4][h, a] >= 0:
                    points(a, sun[2][h], sun[4][h], most_s, at, at_s)
                    drive(U, W, h, a, ids, sun, sun, at_s, False, speed_sun, block_sun, 0.0, c, rest_gain, rest, got)
                    for k in range(1, B):
                        if got[k, 0] > row[k, 0] + 1e-6:
                            row[k], act[k] = got[k], 1
                if go[4][h, a] >= 0:
                    points(a, go[2][h], go[4][h], most_g, at, at_g)
                    drive(U, W, h, a, ids, go, sun, at_g, True, speed_go, block_go, lost_target, c, rest_gain, rest, got)
                    for k in range(1, B):
                        if got[k, 0] > row[k, 0] + 1e-6:
                            row[k], act[k] = got[k], 0
                for k in range(1, B):
                    change = max(change, abs(row[k, 0] - U[h, i, k, 0]))
                    U[h, i, k] = row[k]
            if change < 1e-3:
                break
    return U, W, best, best_home


def load_chances(path=CHANCES):
    with open(path) as f:
        d = json.load(f)
    shares = [v["value"] for v in d["blocked_by_share"].values()]
    rate = d["blocked_per_km"]["there"]["value"]
    return dict(block=rate / 1000.0, block_home=d["blocked_per_km"]["home"]["value"] / 1000.0,
                shape=rate ** 2 / max(float(np.var(shares)), 1e-9),
                lost_target=d["after_block"]["too rocky"]["value"], extra_Wh=d["longer"]["mean_Wh"],
                ways={k: {m: x["value"] for m, x in v.items()} for k, v in d["ways"].items()},
                hits=d["hits_per_km"]["normal"]["value"] / 1000.0)


class Solver:

    def __init__(self, trip, loss=None, chances=None):
        self.trip, self.w, self.pl, self.router = trip, trip.w, trip.pl, trip.router
        self.loss = p("loss") if loss is None else float(loss)
        self.ch = chances or load_chances()
        self.H, self.rest = int(p("hours")), int(round(self.w.T_rec))
        self.steps = np.array(STEPS)
        self.dist = np.hypot(*self.steps.T) * abs(self.w.xs[1] - self.w.xs[0])
        self.plain, self.halt = None, np.zeros(1, np.uint8)

    def box(self, here, target):
        side, m = self.w.shape[1], int(p("margin") / abs(self.w.xs[1] - self.w.xs[0]))
        r, c = np.divmod([here, target, *self.suns(here)], side)
        a, b = max(r.min() - m, 0), min(r.max() + m + 1, self.w.shape[0])
        c, d = max(c.min() - m, 0), min(c.max() + m + 1, side)
        return np.add.outer(np.arange(a, b) * side, np.arange(c, d)), (a, c)

    def suns(self, here):
        # where the nearest lasting sunlight is now and later
        out = []
        for h in (0.0, 12.0, 30.0):
            r = self.router.way_home(here, self.trip.hour() + h, math.inf, 0.0, through=True)
            out += r["path"][-1:] if r["path"] else []
        return out

    def risks(self, hour):
        lam, kappa, q = self.w.lam0, self.trip.kappa, self.w.q
        az = self.w.sun(hour)[1]
        phase = np.array([180.0 - abs((s["az"] - az + 180.0) % 360.0 - 180.0) for s in self.pl.terr["steps"]])
        return lam * (1.0 + kappa * (1.0 - q_sunlit(phase, q))), lam * (1.0 + kappa * (1.0 - q["headlight"]))

    def prices(self, hour):
        if self.plain is None or abs(hour - self.plain[0]) > 12.0:
            self.plain = (hour, *plain_prices(self.router, hour))
        return self.plain[1:]

    def block_rate(self, stops, metres):
        # starts at the practice value and follows what this trip has met so far
        k = self.ch["shape"]
        return (k + stops) / (k / self.ch["block"] + metres)

    def solve(self, here, target, hour, battery, stops=0, metres=0.0):
        # without a target only the way home is planned
        w, H, rest, tr = self.w, self.H, self.rest, self.trip
        self.last = None
        cells, corner = self.box(here, here if target is None else target)
        shape, ix = cells.shape, cells.ravel()
        side = w.shape[1]

        def local(v):
            return (v // side - corner[0]) * shape[1] + v % side - corner[1]
        weight, bad = self.router.ground()
        dark, sunny = (v[:, :, ix] for v in self.router.prices(hour))
        pdark, psunny = (v[:, :, ix] for v in self.prices(hour))
        weight, bad = weight.ravel()[ix], bad.ravel()[ix]
        slow = (self.router.level == rt.CAREFUL).ravel()[ix]
        # towards sunlight the rover may also creep over too rocky ground
        ways = (weight, bad, slow), (weight, np.zeros_like(bad), slow | bad)
        ahead = np.arange(H + 2 * rest + 3, dtype=float) + hour - tr.st.t
        P = tr.power_ahead(ix, ahead)
        ok = self.pl.terr["passable"].ravel()[ix]
        lit = (P >= charge_power()) & ok
        stay = int(rt.p("stay_h"))
        home = np.stack([lit[h:h + stay + 1].all(axis=0) for h in range(H + 1)]) & ~bad
        goal = np.zeros(len(ix), bool)
        if target is not None:
            goal[local(target)] = not bad[local(target)]
        grow = [[], []]
        for h in range(H):
            if self.halt[0]:
                raise Halted
            sun_risk, dark_risk = self.risks(hour + h)
            for k, source in enumerate((goal, home[h])):
                grow[k].append(tree(source, lit[h], dark, sunny, pdark, psunny, *ways[k], self.router.hours, rt.p("road"), self.dist,
                                    sun_risk, dark_risk, self.steps, *shape))
        go, sun = ([np.stack(v) for v in zip(*g)] for g in grow)
        for t, way in ((go, "there"), (sun, "home")):
            # the planned way and what it really takes
            t[1] = t[1] * np.float32(self.ch["ways"][way]["use"])
            t[3] = t[3] * np.float32(self.ch["ways"][way]["driven"])
        sun[6] = sun[6] * np.float32(rt.p("detour"))
        go, sun = tuple(go), tuple(sun)
        dx = (w.cap - tr.reserve) / round((w.cap - tr.reserve) / p("bin"))
        self.dx = dx
        awake = np.where(P > w.idle(True), (P - w.idle(True)) * w.eta, P - np.where(P > 0.0, w.idle(True), w.idle(False)))
        asleep = P - load_p("P_hibernate")
        asleep = np.where(asleep > 0.0, asleep * w.eta, asleep)
        gain = np.where(lit, awake, asleep)[:H] / dx
        total = np.cumsum(np.vstack([np.zeros(len(ix)), awake]), axis=0)
        rest_gain = (total[rest:rest + H] - total[:H]) / dx
        fast = [self.ch["ways"][k]["metres_per_hour"] for k in ("there", "home")]
        start = local(here)
        mark = reach(start, go, sun, *(v * p("chunk") for v in fast), AT, rest, H, len(ix))
        used = np.flatnonzero(mark.any(axis=0))
        ids = np.full(len(ix), -1, np.int32)
        ids[used] = np.arange(len(used))
        top, ch = (w.cap - tr.reserve) / dx, self.ch
        c = (1.0 / dx, trip_p("can_drive"), w.idle(False) * w.T_rec / dx, ch["extra_Wh"] / dx, ch["hits"] * p("hit"), p("hour"))
        block = self.block_rate(stops, metres)
        block_sun = ch["block_home"] * max(block / ch["block"], 1.0)
        U, W, act, act_home = backwards(mark, ids, go, sun, *fast, p("chunk"), AT, rest, H, int(round(top)) + 1, home, gain, rest_gain, block,
                              block_sun, ch["lost_target"], c, self.loss, p("late"), 8, self.halt)
        if self.halt[0]:
            raise Halted
        self.last = dict(mark=mark, ids=ids, go=go, sun=sun, fast=fast, home=home, gain=gain, rest_gain=rest_gain, top=top, c=c, block=block, block_sun=block_sun,
                         U=U, W=W, best=act, best_home=act_home, start=start, lit=lit, cells=ix)
        return self.options((battery - tr.reserve) / dx)

    def stays(self, battery, table="best"):
        # hours for which the table keeps saying stay here
        d, h = self.last, 1
        x, a = (battery - self.trip.reserve) / self.dx, self.last["start"]
        while h < self.H // 2:
            x = min(x + d["gain"][h - 1, a], d["top"])
            if x < 1.0 or d[table][h, d["ids"][a], int(round(x))] != STAY:
                break
            h += 1
        return h

    def options(self, x):
        # every choice now: value, chance to reach the target, chance to lose the rover
        d, a = self.last, self.last["start"]
        i, at, out, B = d["ids"][a], np.zeros(7, np.int32), {}, d["U"].shape[2]

        def at_x(rows):
            k = min(int(max(x, 0.0)), B - 2)
            return tuple(float(v) for v in rows[k] + (min(x, B - 1.0) - k) * (rows[k + 1] - rows[k]))
        out[HOME] = at_x(d["W"][0, i].astype(float))
        got = np.zeros((B, 3))
        got[0] = d["U"][0, i, 0]
        add(d["U"], 1, 0.0, i, d["gain"][0, a], 0.0, 1.0, got)
        got[1:, 0] -= p("hour")
        out[STAY] = at_x(got)
        for k, t, speed, block, lost in ((SUN, d["sun"], d["fast"][1], d["block_sun"], 0.0),
                                         (GO, d["go"], d["fast"][0], d["block"], self.ch["lost_target"])):
            if t[4][0, a] >= 0:
                points(a, t[2][0], t[4][0], speed * p("chunk"), AT, at)
                drive(d["U"], d["W"], 0, a, d["ids"], t, d["sun"], at, k == GO, speed, block, lost, d["c"], d["rest_gain"], self.rest, got)
                got[0] = d["U"][0, i, 0]
                out[k] = at_x(got)
        return out


def best(options):
    return max(options, key=lambda k: options[k][0])
