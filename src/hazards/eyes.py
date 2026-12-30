# what the rover sees from one spot

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

import ground as gr
from sight import RANGE, Sight

PARAMS = {
    "cam_height": dict(value=1.52, unit="m", tag="derived",
                       source="POLAR camera above the ground, from the laser scan"),
    "fov": dict(value=51.8, unit="deg", tag="derived", source="POLAR camera, 966 px either side at f = 1991 px"),
    "phase": dict(value=(105.0, 170.0), unit="deg", tag="derived",
                  source="no photos between these two, blended as in src/energy/edges.py"),
    "patch": dict(value=0.5, unit="m", tag="assumed", source="size of one spot without stereo height"),
    "false_width": dict(value=0.25, unit="m", tag="assumed", source="width of a false rock"),
}

# what the rover knows about a cell, from best to worst
UNSEEN, NO_HEIGHT, CLEAR, CAUTION, UNKNOWN, SUSPECT, BLOCKED = range(7)

LIMITATIONS = [
    "Nothing is seen beyond 8 m or nearer than 2 m, because the 4.2 photos were tested in that range only.",
    "The 4.2 rates already contain some rocks hidden behind others; the line of sight here hides them again, "
    "so the rover sees slightly less than it should.",
    "Rocks up to the height limit do not hide the ground behind them.",
    "The up / down limit of the photo and the tilt of the rover are not modelled.",
    "Slopes are read without error where the height is known (measured error 0.4 to 0.6 deg).",
    "A mark is never removed from the map, also when it is false.",
]


def p(name):
    return PARAMS[name]["value"]


def luck_at(x, y, seed, k):
    # splitmix64 on the position in mm
    with np.errstate(over="ignore"):
        a = np.rint(np.asarray(x) * 1000).astype(np.int64).astype(np.uint64)
        b = np.rint(np.asarray(y) * 1000).astype(np.int64).astype(np.uint64)
        z = a * np.uint64(0x9E3779B97F4A7C15) ^ b * np.uint64(0xC2B2AE3D27D4EB4F)
        z = z + np.uint64(1000003 * (seed + 1) + 7919 * k) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / 2.0 ** 53


def light(sunlit, phase=None, lamps=False):
    """Mix of 4.2 light kinds. phase: 0 = Sun behind the rover, 180 = Sun straight ahead."""
    if not sunlit:
        return {"headlights" if lamps else "dark": 1.0}
    lo, hi = p("phase")
    w = float(np.clip((phase - lo) / (hi - lo), 0.0, 1.0))
    return {k: v for k, v in (("sunlit", 1.0 - w), ("low_sun", w)) if v > 0}


def phase_angle(look, sun):
    # both as map directions in degrees, the Sun is practically on the horizon here
    return 180.0 - abs((look - sun + 180.0) % 360.0 - 180.0)


@njit(cache=True)
def _in_sight(z, top, r0, c0, eye, rows, cols, zt, skip):
    h, w = z.shape
    out = np.ones(len(rows), dtype=np.bool_)
    for i in range(len(rows)):
        dr, dc = rows[i] - r0, cols[i] - c0
        d = np.hypot(dr, dc)
        n = int(2 * d) + 1
        for j in range(1, n):
            f = j / n
            if (1.0 - f) * d < skip[i]:
                break
            r, c = r0 + f * dr, c0 + f * dc
            a, b = int(r), int(c)
            if a < 0 or b < 0 or a >= h - 1 or b >= w - 1:
                continue
            u, v = r - a, c - b
            ground = ((1 - u) * ((1 - v) * z[a, b] + v * z[a, b + 1])
                      + u * ((1 - v) * z[a + 1, b] + v * z[a + 1, b + 1]))
            # rocks as full cells, interpolation would make them lower
            ground = max(ground, top[int(r + 0.5), int(c + 0.5)])
            if ground > eye + (zt[i] - eye) * f + 0.02:
                out[i] = False
                break
    return out


@njit(cache=True)
def _add(count, r, c, reach, level, sign):
    _, h, w = count.shape
    for i in range(len(r)):
        for a in range(max(int(r[i] - reach[i]), 0), min(int(r[i] + reach[i]) + 2, h)):
            for b in range(max(int(c[i] - reach[i]), 0), min(int(c[i] + reach[i]) + 2, w)):
                if np.hypot(a - r[i], b - c[i]) <= reach[i]:
                    count[level[i] - CAUTION, a, b] += sign


@njit(cache=True)
def _raise(risk, r, c, reach, value, a0, b0):
    h, w = risk.shape
    for i in range(len(r)):
        y, x = r[i] - a0, c[i] - b0
        for a in range(max(int(y - reach[i]), 0), min(int(y + reach[i]) + 2, h)):
            for b in range(max(int(x - reach[i]), 0), min(int(x + reach[i]) + 2, w)):
                if np.hypot(a - y, b - x) <= reach[i]:
                    risk[a, b] = max(risk[a, b], value[i])


class Eyes:

    def __init__(self, g, seed=1, sight=None):
        self.g, self.res, self.sight = g, g["res"], sight or Sight()
        self.shape = g["hazard"].shape
        h, w = self.shape

        ro, n = g["rocks"], len(g["rocks"]["x"])
        fake = self._false_rocks(seed)
        self.x, self.y = np.concatenate([ro["x"], fake["x"]]), np.concatenate([ro["y"], fake["y"]])
        self.D = np.concatenate([ro["D"], np.full(len(fake["x"]), p("false_width"))])
        self.height = np.concatenate([ro["h"], np.zeros(len(fake["x"]))])
        self.fake = np.concatenate([np.zeros(n, dtype=int), fake["level"]])
        self.r, self.c = (g["y0"] - self.y) / self.res, (self.x - g["x0"]) / self.res
        # drawn once per rock and reused, a second look from the same spot shows nothing new
        self.luck = np.stack([luck_at(self.x, self.y, seed, k) for k in range(4)])
        self.level = np.zeros(len(self.x), dtype=np.int64)
        self.tree = cKDTree(np.stack([self.x, self.y], axis=1))
        i = np.floor((g["x0"] + np.arange(w) * self.res) / p("patch") + 1e-6)
        j = np.floor((g["y0"] - np.arange(h) * self.res) / p("patch") + 1e-6)
        self.blind_luck = luck_at(*np.meshgrid(i, j), seed, 9).astype(np.float32)

        ground = g["base"] + g["relief"]
        self.steep = gr.slope_deg(ground, self.res) > gr.p("slope_limit")
        self.steep |= ~np.isfinite(ground)
        self.z = np.nan_to_num(ground).astype(np.float32)
        self.top = np.full(self.shape, -np.inf, dtype=np.float32)
        big = np.flatnonzero(ro["h"] > gr.p("rock_limit"))
        for i in big[np.argsort(ro["h"][big])]:
            k = int(ro["D"][i] / 2 / self.res)
            a, b = int(round(self.r[i])), int(round(self.c[i]))
            if 0 <= a < h and 0 <= b < w:
                part = np.s_[max(a - k, 0):a + k + 1, max(b - k, 0):b + k + 1]
                self.top[part] = np.maximum(self.top[part], self.z[a, b] + ro["h"][i])

        self.count = np.zeros((4, h, w), dtype=np.int16)
        self.ground = np.full(self.shape, UNSEEN, dtype=np.uint8)
        self.chance = np.zeros(len(self.x))
        self.risk = np.zeros(self.shape, dtype=np.float32)
        self.no_height = 0.0
        self.known = np.where(g["known"], BLOCKED, UNSEEN).astype(np.uint8)

    def _false_rocks(self, seed):
        g, rate = self.g, self.sight.d["false_per_m2"]
        h, w = self.shape
        out = dict(x=[], y=[], level=[])
        self.most = {}
        for kind, level in (("caution", CAUTION), ("blocked", SUSPECT)):
            self.most[level] = max(max(v) for v in rate[kind].values())
            x, y = [], []
            for i in range(int(g["x0"] // gr.TILE), int((g["x0"] + w * self.res) // gr.TILE) + 1):
                for j in range(int((g["y0"] - h * self.res) // gr.TILE), int(g["y0"] // gr.TILE) + 1):
                    rng = gr.rng_at(seed, 20 + level, 1.0, i, j)
                    n = rng.poisson(self.most[level] * gr.TILE ** 2)
                    x.append((i + rng.random(n)) * gr.TILE)
                    y.append((j + rng.random(n)) * gr.TILE)
            x, y = np.concatenate(x), np.concatenate(y)
            ok = (x > g["x0"]) & (x < g["x0"] + (w - 1) * self.res) & (y < g["y0"]) & (y > g["y0"] - (h - 1) * self.res)
            out["x"].append(x[ok])
            out["y"].append(y[ok])
            out["level"].append(np.full(int(ok.sum()), level))
        return {k: np.concatenate(v) for k, v in out.items()}

    def _mix(self, mix, f):
        return sum(w * f(name) for name, w in mix.items())

    def _view(self, x, y, look, px, py, wide=0.0):
        dx, dy = px - x, py - y
        d = np.hypot(dx, dy)
        off = np.abs((np.degrees(np.arctan2(dy, dx)) - look + 180.0) % 360.0 - 180.0)
        half = p("fov") / 2 + np.degrees(np.arcsin(np.clip(wide / np.maximum(d, 1e-9), 0.0, 1.0)))
        away = d - wide
        return away, (away >= RANGE[0]) & (away <= RANGE[1]) & (off <= half)

    def look(self, x, y, look, mix):
        """One photo pair from (x, y) in direction `look` (deg, map x to y). Returns the cells that changed."""
        s, res = self.sight, self.res
        r0, c0 = (self.g["y0"] - y) / res, (x - self.g["x0"]) / res
        eye = self.z[int(round(r0)), int(round(c0))] + p("cam_height")
        k = int(RANGE[1] / res) + 2
        a, b = max(int(r0) - k, 0), max(int(c0) - k, 0)
        window = np.s_[a:int(r0) + k + 2, b:int(c0) + k + 2]
        before, risk = self.known[window].copy(), self.risk[window].copy()

        rr, cc = np.mgrid[a:a + before.shape[0], b:b + before.shape[1]]
        away, ok = self._view(x, y, look, self.g["x0"] + cc * res, self.g["y0"] - rr * res)
        rr, cc, away = rr[ok], cc[ok], away[ok]
        see = _in_sight(self.z, self.top, r0, c0, eye, rr.astype(float), cc.astype(float), self.z[rr, cc].astype(float),
                        np.full(len(rr), 0.8))
        rr, cc, away = rr[see], cc[see], away[see]
        high = self.blind_luck[rr, cc] >= self._mix(mix, lambda n: s.blind(n, away))
        self.no_height = 1.0 - high.mean() if len(high) else 1.0
        self.ground[rr, cc] = np.maximum(self.ground[rr, cc], np.where(high, CLEAR, NO_HEIGHT))

        i = np.array(self.tree.query_ball_point([x, y], RANGE[1] + gr.p("rock_max") / 2), dtype=int)
        # big boulders are seen by their near side
        wide = np.where(self.D[i] > 1.0, self.D[i] / 2, 0.0)
        away, ok = self._view(x, y, look, self.x[i], self.y[i], wide)
        i, away = i[ok], away[ok]
        ri, ci = np.clip(self.r[i], 0, self.shape[0] - 1), np.clip(self.c[i], 0, self.shape[1] - 1)
        mid = self.z[np.rint(ri).astype(int), np.rint(ci).astype(int)] + self.height[i] / 2
        ok = _in_sight(self.z, self.top, r0, c0, eye, ri, ci, mid, self.D[i] / 2 / res + 1.5)
        i, away = i[ok], away[ok]
        self._rocks(i, away, mix)
        i = np.array(self.tree.query_ball_point([x, y], 1.5 * RANGE[1] + gr.p("rock_max") / 2), dtype=int)
        i = i[(self.level[i] > 0) & (self.level[i] < BLOCKED)]
        self.risk[window] = 0.0
        _raise(self.risk[window], self.r[i], self.c[i], self.D[i] / 2 / res + 0.5, self.chance[i], a, b)

        ground = self.ground[window]
        now = np.where((ground == CLEAR) & self.steep[window], BLOCKED, ground)
        for q, level in enumerate((CAUTION, UNKNOWN, SUSPECT, BLOCKED)):
            now = np.where(self.count[q][window] > 0, np.maximum(now, level), now)
        now = np.where(self.g["known"][window], BLOCKED, now).astype(np.uint8)
        self.known[window] = now
        rr, cc = np.nonzero((now != before) | (self.risk[window] != risk))
        return rr + a, cc + b

    def _rocks(self, i, away, mix):
        s, h, fake = self.sight, self.height[i], self.fake[i]
        see = self.luck[0, i] < self._mix(mix, lambda n: s.chance(n, away, h))
        measured = self.luck[1, i] < self._mix(mix, lambda n: s.measured(n, away, h))
        reads = self._mix(mix, lambda n: s.reading(n, h, self.luck[2, i]))
        boxed = self.luck[3, i] < self._mix(mix, lambda n: s.boxed(n, h))
        high = np.where(boxed, BLOCKED, SUSPECT)
        new = np.where(~measured, UNKNOWN, np.where(reads >= s.blocked_from(), high, CAUTION))
        for kind, level in (("caution", CAUTION), ("blocked", SUSPECT)):
            m = fake == level
            share = self._mix(mix, lambda n: s.false_marks(n, away, kind)) / max(self.most[level], 1e-9)
            see = np.where(m, self.luck[0, i] < share, see)
            new = np.where(m, level, new)
        old = self.level[i]
       
        better = see & ((old == 0) | ((old == UNKNOWN) & (new != UNKNOWN)) | ((old != UNKNOWN) & (new >= SUSPECT) & (new > old)))
        i, old, new = i[better], old[better], new[better]
        reach = self.D[i] / 2 / self.res + 0.5
        m = old > 0
        _add(self.count, self.r[i][m], self.c[i][m], reach[m], old[m], -1)
        _add(self.count, self.r[i], self.c[i], reach, new, 1)
        self.level[i] = new
        seen = np.where(new == UNKNOWN, np.nan, np.where(fake[better] > 0, 0.06, reads[better]))
        chance = self._mix(mix, lambda n: s.tall_chance(n, self.D[i], seen))
        self.chance[i] = np.where(new == SUSPECT, self._mix(mix, s.real_share), chance)
