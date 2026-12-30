import sys
sys.path.insert(0, "src/hazards")

import argparse
import os
import time
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, label, maximum_filter

import ground as gr
from dstar import DStarLite
from eyes import BLOCKED, CAUTION, CLEAR, UNSEEN, Eyes, light
from rocky import CAREFUL, TOO_ROCKY, RockMap
from sight import NAME, Sight

PARAMS = {
    "step": dict(value=1.0, unit="m", tag="assumed", source="distance between two looks"),
    "caution": dict(value=0.1, unit="-", tag="assumed", sweep=(0.0, 0.25, 0.5, 1.0),
                    source="extra cost per caution cell under the rover"),
    "hit_cost": dict(value=10.0, unit="m", tag="assumed", sweep=(25.0, 50.0, 100.0),
                     source="detour worth taking to avoid one tall rock"),
    "rough_cost": dict(value=(1.0, 1.3, 4.0), unit="-", tag="assumed",
                       source="cost of easy, slightly rocky and too rocky ground"),
    "careful_step": dict(value=0.5, unit="m", tag="assumed", source="distance between two looks on rocky ground"),
    "speed": dict(value=0.22, unit="m/s", tag="spec", source="v_drive in src/energy/loads.py"),
    "careful_speed": dict(value=0.11, unit="m/s", tag="assumed",
                          source="half speed on rocky ground, a hit then has a quarter of the energy"),
    "way_out": dict(value=15.0, unit="m", tag="assumed", source="drives this far to get out of ground that is too rocky"),
    "too_long": dict(value=1.6, unit="-", tag="assumed", source="path compared with the first plan, asks for a new route"),
    "slack": dict(value=40.0, unit="m", tag="assumed", source="short paths may be this much longer before too_long counts"),
    "lamps_on": dict(value=0.8, unit="-", tag="assumed",
                     source="share of the view without a height; about 0.6 with headlights and 0.96 in the dark"),
    "start_known": dict(value=3.0, unit="m", tag="assumed", source="ground already known around the start"),
    "no_height": dict(value=1.1, unit="-", tag="assumed", source="cost of ground without a height"),
}
LIGHTS = {"sunlit": light(True, 0), "low_sun": light(True, 180), "headlights": light(False, lamps=True),
          "dark": light(False)}
RUNS = {"sunlit": (NAME["sunlit"], "sunlit", True), "low_sun": (NAME["low_sun"], "low_sun", True),
        "headlights": (NAME["headlights"], "headlights", True), "dark": ("Dark, drives blind", "dark", False),
        "auto": ("Dark, switches lights", "dark", True)}


def p(name):
    return PARAMS[name]["value"]


def disc(radius, res):
    k = int(radius / res)
    a, b = np.mgrid[-k:k + 1, -k:k + 1]
    return (np.hypot(a, b) * res <= radius).astype(np.int32)


class Drive:

    def __init__(self, g, mix, seed=1, caution=None, sight=None, careful=True, lamps=True, judge=True):
        self.g, self.mix, self.res = g, mix, g["res"]
        self.careful, self.lamps, self.judge = careful, lamps, judge
        self.caution = p("caution") if caution is None else caution
        self.reach = gr.p("rover_half_width") + gr.p("clearance")
        self.near = disc(self.reach, self.res).astype(bool)
        self.body = disc(gr.p("rover_half_width"), self.res)
        self.eyes = Eyes(g, seed, sight)
        self.map, self.verdict = RockMap(self.eyes), None
        self.outside = g["hazard"] == gr.OUTSIDE
        self.felt = np.zeros(self.outside.shape, dtype=bool)
        self.sure = np.zeros(self.outside.shape, dtype=bool)
        self.cost = self.costs(np.s_[:, :])

        ro = g["rocks"]
        self.tall = ro["h"] > gr.p("rock_limit")
        self.touch = gr.p("rover_half_width") + ro["D"] / 2
        self.hit, self.low, self.small = set(), set(), set()
        self.steep = self.looks = self.turns = 0
        self.blind = self.driven = self.first = self.seconds = self.careful_m = 0.0
        self.took, self.too_dark = [], False

    def costs(self, window):
        rows, cols = (np.arange(n)[w] for n, w in zip(self.outside.shape, window))
        rough = self.map.at_cells(rows[:, None], cols[None, :])
        known = np.where(self.felt[window], BLOCKED, self.eyes.known[window])
        sure = self.sure[window]
        out = np.where((known == CLEAR) | sure, 1.0, p("no_height"))
        out += self.caution * convolve((known == CAUTION).astype(np.int32), self.body, mode="constant")
        doubt = np.where(known == BLOCKED, 0.0, self.eyes.risk[window])
        if doubt.any():
            out += maximum_filter(doubt, footprint=self.near, mode="constant") * ~sure * p("hit_cost") / (2 * self.reach)
        out *= np.array(p("rough_cost"))[rough]
        if (known == BLOCKED).any():
            out[distance_transform_edt(known != BLOCKED) * self.res <= self.reach] = np.inf
        out[self.outside[window]] = np.inf
        return out

    def refresh(self, rows, cols):
        if len(rows) == 0:
            return
        k = int(self.reach / self.res) + 1
        a, b = max(rows.min() - 2 * k, 0), max(cols.min() - 2 * k, 0)
        new = self.costs(np.s_[a:rows.max() + 2 * k + 1, b:cols.max() + 2 * k + 1])
        r0, r1 = max(rows.min() - k, 0) - a, rows.max() + k + 1 - a
        c0, c1 = max(cols.min() - k, 0) - b, cols.max() + k + 1 - b
        new = new[r0:r1, c0:c1]
        old = self.cost[a + r0:a + r0 + new.shape[0], b + c0:b + c0 + new.shape[1]]
        r, c = np.nonzero(old != new)
        old[:] = new
        self.plan.update(r + a + r0, c + b + c0, new[r, c])

    def judge_ground(self, x, y):
        self.map.update(x, y, self.mix)
        k = self.map.k
        for a, b in self.map.classes():
            corner = np.array([a * k, (a + 1) * k - 1]), np.array([b * k, (b + 1) * k - 1])
            self.refresh(*(np.minimum(v, n - 1) for v, n in zip(corner, self.outside.shape)))

    def blocked_ahead(self, path):
        level = self.map.at_cells(path[:, 0], path[:, 1])
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] * self.res
        if self.driven + s[-1] > p("too_long") * self.first + p("slack"):
            return "too long"
        bad = (level == TOO_ROCKY) & ~self.sure[path[:, 0], path[:, 1]]
        if bad[0]:
            out = np.flatnonzero(~bad)
            if len(out) and s[out[0]] <= p("way_out"):
                bad = bad[out[0]:]
        return "too rocky" if bad.any() else None

    def xy(self, cell):
        return self.g["x0"] + cell[1] * self.res, self.g["y0"] - cell[0] * self.res

    def look(self, to):
        x, y = self.xy(self.pos)
        tx, ty = self.xy(to)
        t = time.perf_counter()
        way = np.degrees(np.arctan2(ty - y, tx - x))
        self.refresh(*self.eyes.look(x, y, way, self.mix))
        self.looks += 1
        if self.careful and self.eyes.no_height > p("lamps_on") and "dark" in self.mix:
            if not self.lamps:
                self.too_dark = True
                return None
            self.mix = light(False, lamps=True)
            self.refresh(*self.eyes.look(x, y, way, self.mix))
            self.looks += 1
        if self.judge:
            self.judge_ground(x, y)
        path = self.path()
        if self.judge and path is not None:
            self.verdict = self.blocked_ahead(path)
            if self.verdict:
                path = None
        self.took.append(time.perf_counter() - t)
        return path

    def path(self):
        self.plan.move(self.pos)
        if np.isinf(self.cost[self.goal]):
            self.goal = self.nearest(self.goal)
            self.plan = DStarLite(self.cost, self.pos, self.goal)
        self.plan.plan()
        return self.plan.path()

    def nearest(self, cell):
        free = np.argwhere(np.isfinite(self.cost))
        return tuple(free[np.hypot(*(free - cell).T).argmin()].tolist())

    def ahead(self, path, metres):
        return path[min(int(metres / self.res), len(path) - 1)]

    def touched(self, cell):
        x, y = self.xy(cell)
        ro = self.g["rocks"]
        near = [i for i in self.eyes.tree.query_ball_point([x, y], self.touch.max()) if i < len(ro["x"])]
        near = [i for i in near if np.hypot(ro["x"][i] - x, ro["y"][i] - y) <= self.touch[i]]
        self.small.update(i for i in near if not self.tall[i])
        tall = [i for i in near if self.tall[i] and i not in self.hit | self.low]
        for i in tall:
            (self.low if self.eyes.level[i] else self.hit).add(i)
            r, c = self.eyes.r[i], self.eyes.c[i]
            k = self.eyes.D[i] / 2 / self.res + 0.5
            a, b = np.mgrid[max(int(r - k), 0):int(r + k) + 2, max(int(c - k), 0):int(c + k) + 2]
            m = (np.hypot(a - r, b - c) <= k) & (a < self.felt.shape[0]) & (b < self.felt.shape[1])
            self.felt[a[m], b[m]] = True
            self.refresh(a[m], b[m])
        if self.eyes.steep[cell] and not self.felt[cell]:
            self.steep += 1
            self.felt[cell] = True
            self.refresh(np.array([cell[0]]), np.array([cell[1]]))
            return True
        return bool(tall)

    def step(self, path):
        near = path[:int(5.0 / self.res)]
        rocky = self.judge and (self.map.at_cells(near[:, 0], near[:, 1]) >= CAREFUL).any()
        return int(p("careful_step" if rocky else "step") / self.res) + 1

    def go(self, cell):
        length = np.hypot(cell[0] - self.pos[0], cell[1] - self.pos[1]) * self.res
        self.driven += length
        rocky = self.judge and self.map.at_cells(cell[0], cell[1]) >= CAREFUL
        self.seconds += length / p("careful_speed" if rocky else "speed")
        self.careful_m += length * rocky
        if self.eyes.ground[cell] == UNSEEN:
            self.blind += length
        self.pos = cell
        self.trail.append(cell)

    def back_up(self):
        back = self.trail[:]
        while np.isinf(self.cost[self.pos]) and len(back) > 1:
            back.pop()
            self.go(back[-1])

    def why(self):
        return self.verdict or ("too dark" if self.too_dark else "stuck")

    def know_start(self):
        a, b = np.indices(self.outside.shape, sparse=True)
        near = np.hypot(a - self.pos[0], b - self.pos[1]) * self.res <= p("start_known")
        self.eyes.ground[near] = CLEAR
        self.eyes.known[near] = np.maximum(self.eyes.known[near], CLEAR)
        self.felt |= near & np.isin(self.g["hazard"], (gr.ROCK, gr.CRATER))
        self.cost = self.costs(np.s_[:, :])

    def run(self, start, goal, most=5.0):
        self.pos, self.goal, self.trail = start, goal, [start]
        self.know_start()
        self.plan = DStarLite(self.cost, start, goal)
        path = self.path()
        if path is None:
            return self.why()
        self.first = np.hypot(*np.diff(path, axis=0).T).sum() * self.res
        while self.pos != self.goal and self.driven < most * self.first:
            path = self.look(self.ahead(path, 3.0))
            if path is None:
                return self.why()
            part = path[1:self.step(path)]
            if (self.eyes.ground[part[:, 0], part[:, 1]] == UNSEEN).any():
                self.turns += 1
                path = self.look(self.ahead(path, 3.0))
                if path is None:
                    return self.why()
                part = path[1:self.step(path)]
            for cell in part:
                self.go(tuple(cell.tolist()))
                if self.touched(self.pos):
                    self.back_up()
                    path = self.path()
                    if path is None:
                        return self.why()
                    break
        return "arrived" if self.pos == self.goal else "gave up"


def cut_route(route, length):
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(route, axis=0).T))]
    end = min(length, s[-1])
    keep = route[s < end]
    return np.vstack([keep, [np.interp(end, s, route[:, k]) for k in (0, 1)]])


def ends(g):
    lab, _ = label(~gr.blocked_for_rover(g["hazard"], g["res"]))
    ok = np.argwhere(lab == np.bincount(lab.ravel())[1:].argmax() + 1)
    return [tuple(ok[np.hypot(*(ok - gr.to_cell(g, *g["route"][k])).T).argmin()].tolist()) for k in (0, -1)]


def picture(g, runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import EllipseCollection
    color = {"sunlit": "#257de0", "low_sun": "#f47230", "headlights": "#00b894", "dark": "#7a4fd0",
             "auto": "#00b894"}
    d0 = next(iter(runs.values()))[0]
    a, b = np.array(d0.xy(d0.trail[0])), np.array(d0.xy(d0.plan_goal))
    u = (b - a) / np.hypot(*(b - a))

    def turn(x, y):
        x, y = np.asarray(x) - a[0], np.asarray(y) - a[1]
        return x * u[0] + y * u[1], y * u[0] - x * u[1]

    lines = {k: turn(*np.array([d.xy(c) for c in d.trail]).T) for k, (d, _) in runs.items()}
    side = max(6.0, max(np.abs(v).max() for _, v in lines.values()) + 2.0)
    length = np.hypot(*(b - a))
    tall_fig = max(5 * (0.45 + 9.6 * 2 * side / (length + 6)), 5.5) + 0.8
    fig, axes = plt.subplots(5, 1, figsize=(10.5, tall_fig), sharex=True)
    ro = g["rocks"]
    rx, ry = turn(ro["x"], ro["y"])
    m = (np.abs(ry) < side + 5) & (rx > -8) & (rx < length + 8)
    r, c = np.nonzero(g["hazard"] == gr.CRATER)
    cx, cy = turn(g["x0"] + c * g["res"], g["y0"] - r * g["res"])
    spots = [(*turn(x, y), R, level) for x, y, R, level in g["areas"]]
    for ax, (name, (d, end)) in zip(axes, runs.items()):
        for x, y, R, level in spots:
            ax.add_patch(plt.Circle((x, y), R, color=plt.cm.Oranges(0.12 + 0.35 * level), lw=0, zorder=0))
        ax.set_aspect("equal")
        ax.set_xlim(-3, length + 3)
        ax.set_ylim(-side, side)
        for tall, col, least in ((False, "#f2c230", 0.4), (True, "#3b3f45", 0.7)):
            k = m & (d.tall == tall)
            wide = np.maximum(ro["D"][k], least)
            ax.add_collection(EllipseCollection(wide, wide, 0, units="xy", offsets=np.c_[rx[k], ry[k]],
                                                offset_transform=ax.transData, facecolors=col, lw=0))
        ax.plot(cx, cy, ".", color="#b9a59a", ms=1.5)
        ax.plot(*lines[name], color=color[name], lw=1.6)
        bad = sorted(d.hit | d.low)
        ax.plot(rx[bad], ry[bad], "x", color="#cf3f3b", ms=7, mew=1.8)
        ax.set_title(f"{RUNS[name][0]}: {end}, tall rocks hit: {len(bad)}, {d.driven:.0f} m driven", loc="left", fontsize=9.5)
        ax.tick_params(labelsize=8, length=2)
        for s in ax.spines.values():
            s.set_color("#c2c2c2")
    axes[-1].set_xlabel("metres along the route (small rocks drawn larger than they are)", fontsize=9)
    dot = dict(ls="", marker="o")
    handles = [plt.Line2D([], [], color="#3b3f45", label="Rock over 15 cm", **dot),
               plt.Line2D([], [], color="#f2c230", ms=4, label="Smaller rock", **dot),
               plt.Line2D([], [], color="#b9a59a", ms=4, label="Steep crater wall", **dot),
               plt.Line2D([], [], color=plt.cm.Oranges(0.3), label="Rocky area", **dot),
               plt.Line2D([], [], color="#666666", label="Path driven"),
               plt.Line2D([], [], color="#cf3f3b", marker="x", ls="", mew=1.8, label="Hit")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.35 / tall_fig, 1, 1))
    os.makedirs("figures", exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def one(g, name, seed, sight=None):
    _, kind, careful = RUNS[name]
    d = Drive(g, LIGHTS[kind], seed, None, sight, careful, judge=careful)
    start, d.plan_goal = ends(g)
    return d, d.run(start, d.plan_goal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--share", type=float, default=0.3, help="rocky share of the patchy ground")
    ap.add_argument("--hour", type=float, default=360.0)
    a = ap.parse_args()
    whole, base_fn, _ = gr.planner_route(a.hour)
    sight = Sight()
    Drive(gr.build(whole[:2], "typical", 1.0, 9, base_fn), LIGHTS["dark"])

    for ground, length in (("typical", a.length), ("blocky", a.length), ("patchy", gr.route_length(whole))):
        route = cut_route(whole, length)
        g = gr.build(route, ground, 1.0, a.seed, base_fn, a.share)
        runs = {}
        print(f"\n{ground.upper()} GROUND, first {gr.route_length(route):.0f} m of the route")
        print(f"  {'':<22s}{'result':>10s}{'driven':>9s}{'extra':>8s}{'careful':>9s}{'time':>9s}{'hit, not seen':>15s}"
              f"{'hit, seen':>11s}{'steep':>7s}{'small rocks':>13s}{'looks':>7s}{'one look':>10s}")
        for name in RUNS:
            d, end = runs[name] = one(g, name, a.seed, sight=sight)
            extra = f"{d.driven / d.first - 1:.0%}" if end == "arrived" else "-"
            print(f"  {RUNS[name][0]:<22s}{end:>10s}{d.driven:7.0f} m{extra:>8s}{d.careful_m:7.0f} m"
                  f"{d.seconds / 60:5.0f} min{len(d.hit):15d}{len(d.low):11d}{d.steep:7d}{len(d.small):13d}"
                  f"{d.looks:7d}{1000 * np.median(d.took):7.1f} ms")
        picture(g, runs, f"figures/drive_{ground}.png")
    print("\n  too rocky / too long: the rover stops here and needs a new route")
    print("  careful: driven at half speed with twice as many looks")
    print("  time: driving only; one look: with path repair, without camera and detector\n")


if __name__ == "__main__":
    main()
