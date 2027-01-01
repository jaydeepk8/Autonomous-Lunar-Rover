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
    "margin": dict(value=1600.0, unit="m", tag="assumed", source="map used around the rover and the target"),
    "loss": dict(value=10.0, unit="targets", tag="assumed", sweep=(3.0, 100.0), source="how bad a lost rover is, one reached target is 1"),
    "hit": dict(value=0.01, unit="targets", tag="assumed", source="price of one tall rock hit"),
    "hour": dict(value=0.001, unit="targets", tag="assumed", source="price of one hour"),
    "late": dict(value=0.3, unit="-", tag="assumed", source="share of rovers lost when still in the dark at the end of the table"),
}
GO, SUN, STAY, HOME = range(4)
NAMES = ("go on", "drive to sunlight", "stay here", "give up the target")
AT = np.array([1 / 6, 1 / 2, 5 / 6])      # where on a drive something can happen


def p(name):
    return PARAMS[name]["value"]


@njit(cache=True)
def tree(source, lit, label_dark, label_sun, plain_dark, plain_sun, weight, shut, slow, hours, road, dist, risk_sun, risk_dark,
         steps, rows, cols):
    n = rows * cols
    label, E, M, R = np.full(n, np.inf), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    nxt, root, done = np.full(n, -1, np.int32), np.full(n, -1, np.int32), np.zeros(n, np.bool_)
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
                M[a] = M[b] + dist[k]
                R[a] = R[b] + dist[k] * (risk_sun[k] if lit[a] else risk_dark)
                heapq.heappush(heap, (new, a))
    return label.astype(np.float32), E, M, R, nxt, root


@njit(cache=True)
def points(a, M, nxt, most, at, out):
    # cells where something may happen on the next drive, the last one is where it ends
    length, b, j = min(M[a], most), a, 0
    while nxt[b] >= 0 and M[a] - M[nxt[b]] <= most + 1e-3:
        b = nxt[b]
        while j < 3 and M[a] - M[b] >= at[j] * length:
            out[j] = b
            j += 1
    if b == a and nxt[a] >= 0:
        b = nxt[a]
    while j < 3:
        out[j] = b
        j += 1
    out[3] = b


@njit(cache=True)
def reach(start, go, sun, most, at, rest, H, n):
    # cells the rover can be in at every hour
    goM, goN, sunM, sunN, sunR = go[2], go[4], sun[2], sun[4], sun[5]
    mark, out = np.zeros((H + rest + 3, n), np.bool_), np.zeros(4, np.int32)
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
                points(a, M, nxt, most, at, out)
                for j in range(4):
                    b = out[j]
                    if not mark[h, b]:
                        mark[h, b] = True
                        stack.append(int(b))
                    mark[h + 1, b] = mark[h + rest, b] = mark[h + rest + 1, b] = True
                    s = sunR[h, b]
                    if s >= 0:
                        mark[h + rest, s] = mark[h + rest + 1, s] = True
    return mark


@njit(cache=True, fastmath=True)
def add(V, h, f, i, x, w, out):
    # adds w times the table row between two hours and two battery steps: value, target reached, rover lost
    B, hh = V.shape[2], h + int(f)
    g = f - int(f)
    x = min(max(x, 0.0), B - 1.0)
    k = min(int(x), B - 2)
    u = x - k
    for m in range(3):
        v = (1.0 - u) * V[hh, i, k, m] + u * V[hh, i, k + 1, m]
        if g > 0.0:
            v = (1.0 - g) * v + g * ((1.0 - u) * V[hh + 1, i, k, m] + u * V[hh + 1, i, k + 1, m])
        out[m] += w * v


@njit(cache=True, fastmath=True)
def repaired(V, h, f, b, x, w, ids, sunE, sunR, rest_gain, rest, use, can_drive, idle_rest, out):
    # waits for the repair here, or drives to sunlight first when that costs less
    top, s = V.shape[2] - 1.0, sunR[h, b]
    if x <= 0.0:
        return add(V, h, 0.0, ids[b], 0.0, w, out)
    drives = can_drive if s >= 0 and s != b and sunE[h, b] * use < idle_rest else 0.0
    add(V, h + rest, f, ids[b], min(x + rest_gain[h, b], top), w * (1.0 - drives), out)
    if drives > 0.0:
        y = x - sunE[h, b] * use
        add(V, h + rest if y > 0.0 else h, f if y > 0.0 else 0.0, ids[s], min(y + rest_gain[h, s], top) if y > 0.0 else 0.0,
            w * drives, out)


@njit(cache=True, fastmath=True)
def drive(V, T, h, a, x, ids, tr, sun, at, to_target, block, lost_target, c, rest_gain, rest, out):
    # V: table if the trip goes on, T: table after the target is reached or given up
    use, speed, can_drive, idle_rest, extra, per_m, per_h = c
    E, M, R, nxt = tr[1], tr[2], tr[3], tr[4]
    end = at[3]
    dR, dM = R[h, a] - R[h, end], M[h, a] - M[h, end]
    some = dR + block * dM
    calm = math.exp(-some)
    there = to_target and nxt[h, end] < 0
    out[:] = 0.0
    add(T if there else V, h, dM / speed, ids[end], x - (E[h, a] - E[h, end]) * use, calm, out)
    if there:
        out[0] += calm
        out[1] += calm
    if some > 0.0:
        fault, part = dR / some, (1.0 - calm) / 3.0
        for j in range(3):
            b = at[j]
            f = (M[h, a] - M[h, b]) / speed
            y = x - (E[h, a] - E[h, b]) * use
            repaired(V, h, f, b, y, part * fault, ids, sun[1], sun[5], rest_gain, rest, use, can_drive, idle_rest, out)
            add(V, h, f, ids[b], y - extra, part * (1.0 - fault) * (1.0 - lost_target), out)
            if lost_target > 0.0:
                add(T, h, f, ids[b], y - extra, part * (1.0 - fault) * lost_target, out)
    out[0] -= dM * per_m + dM / speed * per_h


@njit(cache=True)
def backwards(mark, ids, go, sun, most, at, rest, H, B, home, gain, rest_gain, top, block_go, block_sun, lost_target, c, loss, late,
              passes):
    n, per_h = int(ids.max()) + 1, c[6]
    U, W = np.zeros((mark.shape[0], n, B, 3), np.float32), np.zeros((mark.shape[0], n, B, 3), np.float32)
    best, best_home = np.full((H, n, B), 3, np.int8), np.full((H, n, B), 2, np.int8)
    for V in (U, W):
        V[:, :, 0, 0], V[:, :, 0, 2] = -loss, 1.0
        for h in range(H, mark.shape[0]):
            for a in np.flatnonzero(mark[h]):
                if not home[H, a]:
                    V[h, ids[a], 1:, 0], V[h, ids[a], 1:, 2] = -loss * late, late
    at_g, at_s, got = np.zeros(4, np.int32), np.zeros(4, np.int32), np.zeros(3)
    for h in range(H - 1, -1, -1):
        cells = np.flatnonzero(mark[h])
        for a in cells[np.argsort(sun[0][h][cells])]:
            i = ids[a]
            if home[h, a]:
                continue
            can = sun[4][h, a] >= 0
            if can:
                points(a, sun[2][h], sun[4][h], most, at, at_s)
            for k in range(1, B):
                got[:] = 0.0
                add(W, h + 1, 0.0, i, min(k + gain[h, a], top), 1.0, got)
                W[h, i, k] = got
                W[h, i, k, 0] -= per_h
                if can:
                    drive(W, W, h, a, float(k), ids, sun, sun, at_s, False, block_sun, 0.0, c, rest_gain, rest, got)
                    if got[0] > W[h, i, k, 0]:
                        W[h, i, k], best_home[h, i, k] = got, 1
        for a in cells:
            U[h, ids[a]] = W[h, ids[a]]
        order = cells[np.argsort(go[0][h][cells])]
        for turn in range(passes):
            change = 0.0
            for a in order:
                i = ids[a]
                can_g, can_s = go[4][h, a] >= 0, sun[4][h, a] >= 0
                if can_g:
                    points(a, go[2][h], go[4][h], most, at, at_g)
                if can_s:
                    points(a, sun[2][h], sun[4][h], most, at, at_s)
                for k in range(1, B):
                    was = U[h, i, k, 0]
                    U[h, i, k], best[h, i, k] = W[h, i, k], 3
                    got[:] = 0.0
                    add(U, h + 1, 0.0, i, min(k + gain[h, a], top), 1.0, got)
                    got[0] -= per_h
                    if got[0] > U[h, i, k, 0] + 1e-6:
                        U[h, i, k], best[h, i, k] = got, 2
                    if can_s:
                        drive(U, W, h, a, float(k), ids, sun, sun, at_s, False, block_sun, 0.0, c, rest_gain, rest, got)
                        if got[0] > U[h, i, k, 0] + 1e-6:
                            U[h, i, k], best[h, i, k] = got, 1
                    if can_g:
                        drive(U, W, h, a, float(k), ids, go, sun, at_g, True, block_go, lost_target, c, rest_gain, rest, got)
                        if got[0] > U[h, i, k, 0] + 1e-6:
                            U[h, i, k], best[h, i, k] = got, 0
                    change = max(change, abs(U[h, i, k, 0] - was))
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
                use=d["battery_per_planned"]["value"], driven=d["driven_per_planned"]["value"],
                speed=d["speed"]["value"] * 3600.0 / d["driven_per_planned"]["value"],
                hits=d["hits_per_km"]["normal"]["value"] / 1000.0)


class Solver:

    def __init__(self, trip, loss=None, chances=None):
        self.trip, self.w, self.pl, self.router = trip, trip.w, trip.pl, trip.router
        self.loss = p("loss") if loss is None else float(loss)
        self.ch = chances or load_chances()
        self.H, self.rest = int(p("hours")), int(round(self.w.T_rec))
        self.steps = np.array(STEPS)
        self.dist = np.hypot(*self.steps.T) * abs(self.w.xs[1] - self.w.xs[0])
        self.plain = None

    def box(self, here, target):
        side, m = self.w.shape[1], int(p("margin") / abs(self.w.xs[1] - self.w.xs[0]))
        (r0, c0), (r1, c1) = divmod(here, side), divmod(target, side)
        a, b = max(min(r0, r1) - m, 0), min(max(r0, r1) + m + 1, self.w.shape[0])
        c, d = max(min(c0, c1) - m, 0), min(max(c0, c1) + m + 1, side)
        return np.add.outer(np.arange(a, b) * side, np.arange(c, d)), (a, c)

    def risks(self, hour):
        lam, kappa, q = self.w.lam0 * self.ch["driven"], self.trip.kappa, self.w.q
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
        w, H, rest, tr = self.w, self.H, self.rest, self.trip
        cells, corner = self.box(here, target)
        shape, ix = cells.shape, cells.ravel()
        side = w.shape[1]

        def local(v):
            return (v // side - corner[0]) * shape[1] + v % side - corner[1]
        weight, bad = self.router.ground()
        dark, sunny = (v[:, :, ix] for v in self.router.prices(hour))
        pdark, psunny = (v[:, :, ix] for v in self.prices(hour))
        args = (weight.ravel()[ix], bad.ravel()[ix], (self.router.level == rt.CAREFUL).ravel()[ix])
        ahead = np.arange(H + 2 * rest + 3, dtype=float) + hour - tr.st.t
        P = tr.power_ahead(ix, ahead)
        ok = self.pl.terr["passable"].ravel()[ix]
        lit = (P >= charge_power()) & ok
        stay = int(rt.p("stay_h"))
        home = np.stack([lit[h:h + stay + 1].all(axis=0) for h in range(H + 1)]) & ~args[1]
        goal = np.zeros(len(ix), bool)
        goal[local(target)] = not args[1][local(target)]
        grow = [[], []]
        for h in range(H):
            sun_risk, dark_risk = self.risks(hour + h)
            for k, source in enumerate((goal, home[h])):
                grow[k].append(tree(source, lit[h], dark, sunny, pdark, psunny, *args, self.router.hours, rt.p("road"), self.dist,
                                    sun_risk, dark_risk, self.steps, *shape))
        go, sun = (tuple(np.stack(v) for v in zip(*g)) for g in grow)
        dx = p("bin")
        awake = np.where(P > w.idle(True), (P - w.idle(True)) * w.eta, P - np.where(P > 0.0, w.idle(True), w.idle(False)))
        asleep = P - load_p("P_hibernate")
        asleep = np.where(asleep > 0.0, asleep * w.eta, asleep)
        gain = np.where(lit, awake, asleep)[:H] / dx
        total = np.cumsum(np.vstack([np.zeros(len(ix)), awake]), axis=0)
        rest_gain = (total[rest:rest + H] - total[:H]) / dx
        most = p("chunk") * self.ch["speed"]
        start = local(here)
        mark = reach(start, go, sun, most, AT, rest, H, len(ix))
        used = np.flatnonzero(mark.any(axis=0))
        ids = np.full(len(ix), -1, np.int32)
        ids[used] = np.arange(len(used))
        top, ch = (w.cap - tr.reserve) / dx, self.ch
        c = (ch["use"] / dx, ch["speed"], trip_p("can_drive"), w.idle(False) * w.T_rec / dx, ch["extra_Wh"] / dx, ch["hits"] * p("hit"), p("hour"))
        block = self.block_rate(stops, metres)
        U, W, act, act_home = backwards(mark, ids, go, sun, most, AT, rest, H, int(math.ceil(top)) + 1, home, gain, rest_gain, top, block,
                              ch["block_home"], ch["lost_target"], c, self.loss, p("late"), 8)
        self.last = dict(mark=mark, ids=ids, go=go, sun=sun, most=most, home=home, gain=gain, rest_gain=rest_gain, top=top, c=c, block=block,
                         U=U, W=W, best=act, best_home=act_home, start=start, lit=lit, cells=ix)
        return self.options((battery - tr.reserve) / dx)

    def options(self, x):
        # every choice now: value, chance to reach the target, chance to lose the rover
        d, a = self.last, self.last["start"]
        i, at, out = d["ids"][a], np.zeros(4, np.int32), {}
        for k, V, h, y, price in ((HOME, d["W"], 0, x, 0.0), (STAY, d["U"], 1, min(x + d["gain"][0, a], d["top"]), p("hour"))):
            got = np.zeros(3)
            add(V, h, 0.0, i, y, 1.0, got)
            out[k] = float(got[0] - price), float(got[1]), float(got[2])
        for k, t, block, lost in ((SUN, d["sun"], self.ch["block_home"], 0.0), (GO, d["go"], d["block"], self.ch["lost_target"])):
            if t[4][0, a] >= 0:
                got = np.zeros(3)
                points(a, t[2][0], t[4][0], d["most"], AT, at)
                drive(d["U"], d["W"], 0, a, float(x), d["ids"], t, d["sun"], at, k == GO, block, lost, d["c"], d["rest_gain"], self.rest, got)
                out[k] = tuple(float(v) for v in got)
        return out


def best(options):
    return max(options, key=lambda k: options[k][0])
