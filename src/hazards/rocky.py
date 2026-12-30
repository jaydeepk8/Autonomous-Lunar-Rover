import numpy as np
from scipy.ndimage import gaussian_filter

import ground as gr
from eyes import BLOCKED, UNSEEN

PARAMS = {
    "square": dict(value=10.0, unit="m", tag="assumed", source="squares in which tall rocks are counted"),
    "spread": dict(value=15.0, unit="m", tag="assumed",
                   source="how far a count says something about the ground next to it; half the smallest rocky area"),
    "easy": dict(value=20.0, unit="per 40 m cell", tag="derived", source="tall rocks on typical ground, ground.py"),
    "careful": dict(value=35.0, unit="per 40 m cell", tag="assumed",
                    source="careful from here; hits start to rise in the test drives"),
    "too_rocky": dict(value=75.0, unit="per 40 m cell", tag="derived",
                      source="about one hit per 100 m in the test drives, sunlight and headlights"),
    "margin": dict(value=0.15, unit="-", tag="assumed", source="keeps a square from changing class at every look"),
    "strong": dict(value=0.5, unit="-", tag="assumed", source="chance from which a mark counts as a tall rock"),
    "doubt": dict(value=50.0, unit="m2", tag="assumed", source="seen area needed before the count outweighs typical"),
}
CELL = 1600.0
EASY, CAREFUL, TOO_ROCKY = range(3)


def p(name):
    return PARAMS[name]["value"]


def yield_of(sight, light, n=200000):
    # strong marks per tall rock
    rng = np.random.default_rng(7)
    D = gr.draw_sizes(n, gr.ROCK_LAWS["typical"], gr.p("rock_min"), gr.p("rock_max"), rng)
    h, away = D * gr.draw_height_ratio(n, rng), rng.uniform(2.0, 4.0, n)
    see, known = rng.random(n) < sight.chance(light, away, h), rng.random(n) < sight.measured(light, away, h)
    reads = np.where(known, sight.reading(light, h, rng.random(n)), np.nan)
    high = np.nan_to_num(reads) >= sight.blocked_from()
    boxed = rng.random(n) < sight.boxed(light, h)
    strong = np.where(high, boxed, sight.tall_chance(light, D, reads) > p("strong"))
    return float((see & strong).sum() / (h > gr.p("rock_limit")).sum())


class RockMap:

    def __init__(self, eyes):
        self.eyes, self.k = eyes, int(round(p("square") / eyes.res))
        self.shape = tuple(-(-n // self.k) for n in eyes.shape)
        self.area, self.count, self.gain = (np.zeros(self.shape) for _ in range(3))
        self.level = np.zeros(self.shape, dtype=int)
        self.yields = eyes.sight.__dict__.setdefault("yields", {})
        self.at = np.clip((eyes.r + 0.5) // self.k, 0, self.shape[0] - 1).astype(int) * self.shape[1] \
            + np.clip((eyes.c + 0.5) // self.k, 0, self.shape[1] - 1).astype(int)

    def update(self, x, y, mix):
        for n in mix:
            if n not in self.yields:
                self.yields[n] = yield_of(self.eyes.sight, n)
        found = sum(w * self.yields[n] for n, w in mix.items())
        e, k = self.eyes, self.k
        near = np.array(e.tree.query_ball_point([x, y], 20.0), dtype=int)
        near = near[(e.level[near] == BLOCKED) | ((e.level[near] > 0) & (e.chance[near] > p("strong")))]
        r, c = int((e.g["y0"] - y) / e.res) // k, int((x - e.g["x0"]) / e.res) // k
        for a in range(max(r - 1, 0), min(r + 2, self.shape[0])):
            for b in range(max(c - 1, 0), min(c + 2, self.shape[1])):
                part = e.ground[a * k:(a + 1) * k, b * k:(b + 1) * k]
                area = (part > UNSEEN).sum() * e.res ** 2
                self.gain[a, b] += (area - self.area[a, b]) * found
                self.area[a, b] = area
                self.count[a, b] = (self.at[near] == a * self.shape[1] + b).sum()

    def rocks(self):
        # tall rocks per 40 m cell
        s = p("spread") / p("square")
        full = 2.0 * np.pi * s ** 2
        count = gaussian_filter(self.count, s, mode="constant") * full
        gain = gaussian_filter(self.gain, s, mode="constant") * full
        return (count * CELL + p("easy") * p("doubt")) / (gain + p("doubt"))

    def classes(self):
        rocks, out = self.rocks(), self.level.copy()
        for level, limit in ((CAREFUL, p("careful")), (TOO_ROCKY, p("too_rocky"))):
            up, down = rocks > limit * (1 + p("margin")), rocks < limit * (1 - p("margin"))
            out[up & (out < level)] = level
            out[down & (out >= level)] = level - 1
        changed = np.argwhere(out != self.level)
        self.level = out
        return changed

    def at_cells(self, rows, cols):
        return self.level[np.asarray(rows) // self.k, np.asarray(cols) // self.k]
