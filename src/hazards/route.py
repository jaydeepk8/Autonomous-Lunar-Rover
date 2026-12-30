import sys
sys.path.insert(0, "src/illumination")
sys.path.insert(0, "src/energy")
sys.path.insert(0, "src/planning")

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

    def energy(self, hour):
        fast, slow = self.costs(hour)[:2]
        careful = self.level == CAREFUL
        out = np.empty_like(fast)
        for k, (dr, dc) in enumerate(STEPS):
            out[k] = np.where(careful | shift(careful, dr, dc, False), slow[k], fast[k])
        return out

    def weights(self, energy, through=False):
        bad = self.level == BAD
        near = np.zeros(self.shape, dtype=bool)
        for dr, dc in STEPS:
            near |= shift(bad, dr, dc, False)
        w = np.where(self.level == UNSEEN, self.unseen, 1.0)
        w[self.level == CAREFUL] = p("avoid")
        w[near & (self.level == UNSEEN)] = p("near_bad")
        w[bad] = p("through")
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
        fwd, bwd = self.graph(weights, "fwd"), self.graph(weights, "bwd")
        none = np.full(weights[0].size, np.inf), np.full(weights[0].size, NO_PRED)
        out = dijkstra(fwd, indices=int(start), return_predecessors=True)
        to_target = dijkstra(bwd, indices=int(target), return_predecessors=True)
        home = dijkstra(bwd, indices=charge, min_only=True, return_predecessors=True)[:2] if charge.size else none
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
        energy, charge, out, _, _ = self.trees(start, start, hour, through)
        if charge.size:
            c = charge[np.argmin(out[0][charge])]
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
        charge = np.flatnonzero(self.costs(hour)[4] & (self.level != BAD))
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


def floor_Wh(full):
    return full - budget_Wh()
