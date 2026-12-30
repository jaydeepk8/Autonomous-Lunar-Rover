import sys
sys.path.insert(0, "src/illumination")
sys.path.insert(0, "src/energy")
sys.path.insert(0, "src/planning")

import heapq
import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

import loads
from edges import STEPS, edge_costs, shift
from planner import NO_PRED, budget_Wh, charge_power, graph_layout, path_cost

PARAMS = {
    "slow": dict(value=0.5, unit="-", tag="assumed", source="speed on slightly rocky ground, same as drive.py"),
    "avoid": dict(value=1.3, unit="-", tag="assumed", source="extra weight of slightly rocky squares, same as drive.py"),
    "near_bad": dict(value=3.0, unit="-", tag="derived",
                     source="unseen squares next to a too rocky one; 7 of 10 are too rocky as well on patchy ground"),
    "unseen": dict(value=1.1, unit="-", tag="assumed", source="extra weight of squares not seen yet, so known ground is preferred"),
    "unseen_home": dict(value=1.3, unit="-", tag="derived",
                        source="same on the way home; on 11 test trips new ground needed about 1.3 times more than expected"),
    "through": dict(value=10.0, unit="-", tag="derived",
                    source="too rocky squares on the way home; about 3 hits per 100 m there, 3 per km elsewhere"),
    "stay_h": dict(value=6, unit="h", tag="assumed", sweep=(0, 12),
                   source="sunlight counts as home if it stays this long after arrival: a fault (5 h) or a charge"),
    "road": dict(value=100.0, unit="Wh/h", tag="assumed", sweep=(0, 300),
                 source="price of an hour of driving on top of the battery, every km brings hits even in sunlight"),
    "horizon": dict(value=60, unit="h", tag="assumed", source="hours of sunlight looked ahead"),
    "detour": dict(value=1.15, unit="-", tag="derived",
                   source="metres driven per metre planned on typical ground, test drives of 4.4"),
}
UNSEEN, EASY, CAREFUL, BAD = range(4)


def p(name):
    return PARAMS[name]["value"]


@njit(cache=True)
def add_up(order, pred, edge, total):
    for v in order:
        if pred[v] >= 0:
            total[v] = total[pred[v]] + edge[v]


class Router:

    def __init__(self, planner):
        self.pl, self.shape = planner, planner.shape
        self.level = np.full(self.shape, UNSEEN, dtype=np.uint8)
        self.closed = np.zeros(self.shape, dtype=bool)
        self.maps, self.unseen = {}, p("unseen")

    def mark(self, cells, level):
        r, c = np.divmod(np.atleast_1d(cells), self.shape[1])
        self.level[r, c] = np.where(self.closed[r, c], BAD, level)

    def close(self, cell):
        self.closed.flat[int(cell)] = True
        self.mark(cell, BAD)

    def costs(self, hour):
        if hour not in self.maps:
            pl, keep = self.pl, loads.PARAMS["v_drive"]["value"]
            args = dict(rate=pl.rate, return_sun=True, lights_always=pl.lights_always)
            fast, lights, lit, P_sun = edge_costs(pl.terr, pl.H, hour, pl.kappa, pl.q, **args)
            loads.PARAMS["v_drive"]["value"] = keep * p("slow")
            try:
                slow = edge_costs(pl.terr, pl.H, hour, pl.kappa, pl.q, **args)[0]
            finally:
                loads.PARAMS["v_drive"]["value"] = keep
            self.maps = {hour: (fast, slow, lights, lit, pl.terr["passable"] & (P_sun >= charge_power()))}
        return self.maps[hour]

    def homes(self, hour):
        return np.flatnonzero(self.costs(hour)[4] & (self.level != BAD))

    def energy(self, hour):
        fast, slow = self.costs(hour)[:2]
        careful = self.level == CAREFUL
        out = np.empty_like(fast)
        for k, (dr, dc) in enumerate(STEPS):
            out[k] = np.where(careful | shift(careful, dr, dc, False), slow[k], fast[k])
        return out

    def ground(self):
        bad = self.level == BAD
        near = np.zeros(self.shape, dtype=bool)
        for dr, dc in STEPS:
            near |= shift(bad, dr, dc, False)
        w = np.where(self.level == UNSEEN, self.unseen, 1.0)
        w[self.level == CAREFUL] = p("avoid")
        w[near & (self.level == UNSEEN)] = p("near_bad")
        w[bad] = p("through")
        return w, bad

    def weights(self, energy, through=False):
        w, bad = self.ground()
        shut = np.zeros_like(bad) if through else bad
        return np.stack([np.where(shift(shut, dr, dc, True), np.inf, energy[k] * shift(w, dr, dc, 1.0))
                         for k, (dr, dc) in enumerate(STEPS)])

    def graph(self, weights, side):
        lay = graph_layout(self.pl.terr)
        perm, ind, ptr = lay[side]
        data = np.concatenate([weights[k][m] for k, m in enumerate(lay["masks"])]) + 1e-9
        return sparse.csr_matrix((data[perm], ind, ptr), shape=(lay["n"], lay["n"]))

    def follow(self, pred, last):
        path = [int(last)]
        while pred[path[-1]] != NO_PRED:
            path.append(int(pred[path[-1]]))
        return path

    def true_cost(self, tree, energy, outward):
        # battery along the chosen paths, the weights only pick them
        dist, pred = tree
        v = np.flatnonzero(np.isfinite(dist) & (pred >= 0))
        a, b = (pred[v], v) if outward else (v, pred[v])
        (r0, c0), (r1, c1) = np.divmod(a, self.shape[1]), np.divmod(b, self.shape[1])
        step = np.zeros((3, 3), dtype=int)
        for k, (dr, dc) in enumerate(STEPS):
            step[dr + 1, dc + 1] = k
        edge = np.zeros(dist.size)
        edge[v] = energy[step[r1 - r0 + 1, c1 - c0 + 1], r0, c0] + 1e-9
        total = np.where(np.isfinite(dist), 0.0, np.inf)
        add_up(v[np.argsort(dist[v], kind="stable")], pred.astype(np.int64), edge, total)
        return total

    def trees(self, start, target, hour, through=False):
        energy = self.energy(hour)
        weights = self.weights(energy, through)
        charge = np.flatnonzero(self.costs(hour)[4] & (self.level != BAD))
        homes = self.homes(hour)
        fwd, bwd = self.graph(weights, "fwd"), self.graph(weights, "bwd")
        none = np.full(weights[0].size, np.inf), np.full(weights[0].size, NO_PRED)
        out = dijkstra(fwd, indices=int(start), return_predecessors=True)
        to_target = dijkstra(bwd, indices=int(target), return_predecessors=True)
        home = dijkstra(bwd, indices=homes, min_only=True, return_predecessors=True)[:2] if homes.size else none
        return energy, charge, out, to_target, home

    def plan(self, start, target, hour, battery, full, reserve, fill=None):
        floor = floor_Wh(full)
        res = self.new_route(start, target, hour, battery, floor)
        if res["action"] == "go" or res["reason"] == "target is too rocky":
            return self.affordable(res, battery, reserve)
        energy, charge, out, there, home = self.trees(start, target, hour)
        d = p("detour")
        if charge.size and np.isfinite(home[0][target]):
            first = self.true_cost(out, energy, True)[charge] * d
            then = (self.true_cost(there, energy, False)[charge] + self.true_cost(home, energy, False)[target]) * d
            level, enough = (full, full) if fill is None else fill(charge, battery - first)
            fills = np.broadcast_to(level, first.shape) >= enough
            useful = then <= enough - floor
            near, reach = useful & (first <= battery - floor), first <= battery - reserve
            if near.any() or (useful.any() and reach.any() and battery < enough):
                if (near & fills).any():
                    score = np.where(near & fills, first + then, np.inf)
                elif (reach & fills).any() and battery < enough:
                    score = np.where(reach & fills, first, np.inf)
                else:
                    score = np.where(reach, first - level, np.inf)
                c = charge[np.argmin(score)]
                path = self.follow(out[1], c)[::-1]
                return dict(res, action="charge", path=path, reason="charge on the way",
                            out=path_cost(path, energy, self.shape) * d)
        return self.affordable(res, battery, reserve)

    def way_home(self, start, hour, battery, reserve, through=False):
        energy, _, out, _, _ = self.trees(start, start, hour, through)
        places = self.homes(hour)
        if places.size:
            c = places[np.argmin(out[0][places])]
            if np.isfinite(out[0][c]):
                path = self.follow(out[1], c)[::-1]
                cost = path_cost(path, energy, self.shape) * p("detour")
                if cost <= battery - reserve:
                    return dict(action="home", path=path, back=cost)
        return dict(action="wait", path=None, back=None)

    def reach(self, start, hour):
        energy = self.energy(hour)
        tree = dijkstra(self.graph(self.weights(energy), "fwd"), indices=int(start), return_predecessors=True)
        return self.true_cost(tree, energy, True) * p("detour")

    def affordable(self, res, battery, reserve):
        if res["action"] == "home" and res["back"] > battery - reserve:
            return dict(res, action="wait", path=None)
        return res

    def new_route(self, start, target, hour, battery, floor):
        energy = self.energy(hour)
        weights = self.weights(energy)
        charge = self.homes(hour)
        out, out_pred = dijkstra(self.graph(weights, "fwd"), indices=int(start), return_predecessors=True)
        if charge.size:
            home, home_pred, _ = dijkstra(self.graph(weights, "bwd"), indices=charge, min_only=True,
                                          return_predecessors=True)
        else:
            home, home_pred = np.full(out.size, np.inf), np.full(out.size, NO_PRED)

        def cost(path):
            return path_cost(path, energy, self.shape) * p("detour")

        back = self.follow(home_pred, start) if np.isfinite(home[start]) else None
        res = dict(action="home" if back else "wait", path=back, spare=None, out=None, home=None,
                   reason=None, back=cost(back) if back else None)
        if self.level.flat[target] == BAD:
            return dict(res, reason="target is too rocky")
        if not np.isfinite(out[target]):
            return dict(res, reason="no way to the target")
        if not np.isfinite(home[target]):
            return dict(res, reason="no way home from the target")
        there = self.follow(out_pred, target)[::-1]
        go, ret = cost(there), cost(self.follow(home_pred, target))
        res.update(out=go, home=ret, spare=battery - floor - go - ret)
        if res["spare"] < 0:
            return dict(res, reason="not enough battery")
        return dict(res, action="go", path=there)


@njit(cache=True)
def sweep(start, t, most, lit, dark, sunny, careful, weight, shut, hours, road, steps, shape):
    n = weight.size
    label, energy = np.full(n, np.inf), np.full(n, np.inf)
    clock, pred, done = np.full(n, np.inf), np.full(n, -1), np.zeros(n, dtype=np.bool_)
    label[start], energy[start], clock[start] = 0.0, 0.0, t
    heap = [(0.0, start)]
    while heap:
        _, a = heapq.heappop(heap)
        if done[a]:
            continue
        done[a] = True
        r, c = a // shape[1], a % shape[1]
        sun = lit[min(int(clock[a] + 0.5), lit.shape[0] - 1), a]
        for k in range(len(steps)):
            i, j = r + steps[k, 0], c + steps[k, 1]
            if i < 0 or j < 0 or i >= shape[0] or j >= shape[1]:
                continue
            b = i * shape[1] + j
            if done[b] or shut[b]:
                continue
            slow = 1 if careful[a] or careful[b] else 0
            e = sunny[slow, k, a] if sun else dark[slow, k, a]
            if not energy[a] + e <= most:
                continue
            new = label[a] + (e + road * hours[slow, k]) * weight[b] + 1e-9
            if new < label[b]:
                label[b], energy[b] = new, energy[a] + e
                clock[b], pred[b] = clock[a] + hours[slow, k], a
                heapq.heappush(heap, (new, b))
    return label, energy, clock, pred


class LiveRouter(Router):
    # plans with the sunlight at the time a square is reached

    def __init__(self, planner, light):
        super().__init__(planner)
        self.light, self.rows = light, {}
        if not hasattr(planner, "dark_costs"):
            planner.dark_costs = self.priced(0.0, 90.0)
        self.dark, self.sunny, self.sunny_at = planner.dark_costs, None, None
        size = [np.hypot(dr, dc) * abs(planner.terr["xs"][1] - planner.terr["xs"][0]) for dr, dc in STEPS]
        fast = np.array(size) * p("detour") / loads.p("v_drive") / 3600.0
        self.hours = np.stack([fast, fast / p("slow")])

    def priced(self, hour, horizon):
        pl, keep = self.pl, loads.PARAMS["v_drive"]["value"]
        H, out = np.broadcast_to(np.float32(horizon), pl.H.shape), []
        try:
            for v in (keep, keep * p("slow")):
                loads.PARAMS["v_drive"]["value"] = v
                out.append(edge_costs(pl.terr, H, hour, pl.kappa, pl.q, rate=pl.rate, lights_always=pl.lights_always)[0])
        finally:
            loads.PARAMS["v_drive"]["value"] = keep
        return np.stack(out).reshape(2, len(STEPS), -1)

    def prices(self, t):
        if self.sunny_at is None or abs(t - self.sunny_at) > 12.0:
            self.sunny, self.sunny_at = self.priced(t, -90.0), t
        return self.dark, self.sunny

    def table(self, t, n):
        first = int(t)
        for h in range(first, first + n):
            if h not in self.rows:
                self.rows[h] = self.light(float(h))
        return first, np.stack([self.rows[h] for h in range(first, first + n)])

    def sun_at(self, cell, t, stay):
        first, lit = self.table(t, int(stay) + 2)
        row = int(t - first + 0.5)
        return bool(lit[row:row + int(stay) + 1, cell].all())

    def look(self, start, t, most=np.inf, through=False):
        (w, bad), (dark, sunny) = self.ground(), self.prices(t)
        first, lit = self.table(t, p("horizon"))
        shut = np.zeros_like(bad) if through else bad
        label, energy, clock, pred = sweep(int(start), t - first, most / p("detour"), lit, dark, sunny,
                                           (self.level == CAREFUL).ravel(), w.ravel(), shut.ravel(), self.hours,
                                           p("road"), np.array(STEPS), self.shape)
        return dict(label=label, cost=energy * p("detour"), clock=clock, pred=pred, lit=lit, first=first, bad=bad.ravel())

    def sunlit(self, s, stay):
        cells = np.flatnonzero(np.isfinite(s["label"]) & ~s["bad"])
        row = np.minimum((s["clock"][cells] + 0.5).astype(int), len(s["lit"]) - 1)
        ok = np.ones(cells.size, dtype=bool)
        for h in range(int(stay) + 1):
            ok &= s["lit"][np.minimum(row + h, len(s["lit"]) - 1), cells]
        return cells[ok]

    def back(self, s, last):
        path = [int(last)]
        while s["pred"][path[-1]] >= 0:
            path.append(int(s["pred"][path[-1]]))
        return path[::-1]

    def along(self, path, t):
        dark, sunny = self.prices(t)
        first, lit = self.table(t, p("horizon"))
        clock, out = t - first, []
        for a, b in zip(path[:-1], path[1:]):
            k = STEPS.index((b // self.shape[1] - a // self.shape[1], b % self.shape[1] - a % self.shape[1]))
            slow = int(CAREFUL in (self.level.flat[a], self.level.flat[b]))
            out.append((sunny if lit[min(int(clock + 0.5), len(lit) - 1), a] else dark)[slow, k, a])
            clock += self.hours[slow, k]
        return out

    def way_home(self, start, hour, battery, reserve, through=False):
        s = self.look(start, hour, battery - reserve, through)
        for stay in (p("stay_h"), 1):
            cells = self.sunlit(s, stay)
            if cells.size:
                c = cells[s["label"][cells].argmin()]
                return dict(action="home", path=self.back(s, c), back=float(s["cost"][c]), stays=stay > 1)
        return dict(action="wait", path=None, back=None, stays=False)

    def new_route(self, start, target, hour, battery, floor):
        home = self.way_home(start, hour, battery, 0.0)
        res = dict(home, spare=None, out=None, home=None, reason=None)
        if self.level.flat[target] == BAD:
            return dict(res, reason="target is too rocky")
        s = self.look(start, hour)
        if not np.isfinite(s["label"][target]):
            return dict(res, reason="no way to the target")
        self.there = self.look(target, s["first"] + s["clock"][target])
        cells = self.sunlit(self.there, p("stay_h"))
        if not cells.size:
            return dict(res, reason="no way home from the target")
        go = float(s["cost"][target])
        ret = float(self.there["cost"][cells[self.there["label"][cells].argmin()]])
        res.update(out=go, home=ret, spare=battery - floor - go - ret)
        if res["spare"] < 0:
            return dict(res, reason="not enough battery")
        return dict(res, action="go", path=self.back(s, target))

    def plan(self, start, target, hour, battery, full, reserve, fill=None):
        floor = floor_Wh(full)
        res = self.new_route(start, target, hour, battery, floor)
        if res["action"] == "go" or res["home"] is None:
            return self.affordable(res, battery, reserve)
        s, there = self.look(start, hour, battery - reserve), self.there
        cells = self.sunlit(s, 1)
        first, then = s["cost"][cells], there["cost"][cells] + res["home"]
        pick = np.argsort(first + then)[:4000]
        cells, first, then = cells[pick], first[pick], then[pick]
        if cells.size:
            level, enough = (full, full) if fill is None else fill(cells, battery - first, s["clock"][cells] + s["first"] - hour)
            fills, useful = np.broadcast_to(level, first.shape) >= enough, then <= enough - floor
            if not useful.any() and battery < enough:
                # the way back was priced in reverse, so the best few are checked again
                for i in np.argsort(then)[:12]:
                    at = s["first"] + s["clock"][cells[i]]
                    if self.new_route(int(cells[i]), target, at, enough, floor)["action"] == "go":
                        useful[i] = True
                        break
            near = useful & (first <= battery - floor)
            if near.any() or (useful.any() and battery < enough):
                drive = p("road") * (s["clock"][cells] + s["first"] - hour)
                onward = p("road") * (there["clock"][cells] - there["clock"][target])
                if (near & fills).any():
                    score = np.where(near & fills, first + then + drive + onward, np.inf)
                elif fills.any() and battery < enough:
                    score = np.where(fills, first + drive, np.inf)
                else:
                    score = first - level + drive
                c = cells[np.argmin(score)]
                return dict(res, action="charge", path=self.back(s, c), reason="charge on the way", out=float(s["cost"][c]))
        return self.affordable(res, battery, reserve)

    def nap(self, start, hour, free, sleep_W):
        best = None
        for wait in (0, 2, 4, 7, 10, 14, 19, 25, 32, 40, 50, 60, 75, 90):
            left = free - wait * sleep_W
            if left <= 0 or (best and wait * sleep_W >= best[1]):
                break
            s = self.look(start, hour + wait, left)
            cells = self.sunlit(s, p("stay_h"))
            if cells.size:
                total = float(s["cost"][cells].min()) + wait * sleep_W
                if best is None or total < best[1]:
                    best = float(wait), total
        return best


def floor_Wh(full):
    return full - budget_Wh()
