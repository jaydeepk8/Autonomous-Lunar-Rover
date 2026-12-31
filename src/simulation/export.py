import sys
sys.path.insert(0, "src/hazards")

import argparse
import json
import math
import os
import time
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import ground as gr
import test_drives as td
import trip as tr
from eyes import BLOCKED, CAUTION, SUSPECT, UNKNOWN
import horizon_field as hf
from horizon_field import DISC_RADIUS_DEG, R_MOON
from planner import budget_Wh
from sun_geometry import SYNODIC_HOURS, sun_position

OUT = "web/public/data"
SITE_STEP = 5.0      # m
AROUND = 2, 6         # 40 m squares per point of the ground and of the sunlight around the site
FADE = 2500.0        # m
NEAR_STEP = 5.0      # m
NEAR_EDGE = 400.0    # m
FINE_STEP = 0.5      # m
FINE_NEAR = 40.0     # m, tiles this close to the track
SMALL_NEAR = 15.0    # m, small rocks this close to the track
MM = 0.001
HIT = 7
DRIVE, WAIT, CHARGE, SLEEP = range(4)
TRACK = ["hour", "x", "y", "battery", "sunlit", "headlights", "state", "load", "solar"]
SAME = ("result", "driven", "hours", "hits", "faults", "charges", "new_routes", "battery_min", "battery_end")
PLACE = {}


class Pack:

    def __init__(self):
        self.parts, self.list, self.at = [], {}, 0

    def add(self, name, a, kind="f4"):
        a = np.ascontiguousarray(np.asarray(a, dtype="<" + kind))
        raw = a.tobytes()
        raw += b"\0" * (-len(raw) % 4)
        self.list[name] = dict(type=kind, shape=list(a.shape), offset=self.at)
        self.parts.append(raw)
        self.at += len(raw)

    def write(self, path, info):
        with open(path + ".bin", "wb") as f:
            f.write(b"".join(self.parts))
        with open(path + ".json", "w") as f:
            json.dump(dict(info, arrays=self.list), f, default=float)
        return self.at + os.path.getsize(path + ".json")


def fill(z):
    bad = ~np.isfinite(z)
    if bad.any():
        r, c = distance_transform_edt(bad, return_distances=False, return_indices=True)
        z[bad] = z[r[bad], c[bad]]
    return z


def middle(w):
    return (w.xs[0] + w.xs[-1]) / 2.0, (w.ys[0] + w.ys[-1]) / 2.0


def key(x, y):
    return int(round(x * 1000)), int(round(y * 1000))


# sunlight

def sun_height(w, el, az):
    a = np.radians(az)
    return el + np.degrees((np.array(w.xs)[None, :] * np.sin(a) - np.array(w.ys)[:, None] * np.cos(a)) / R_MOON)


def share_of_sun(e, H, az):
    n = H.shape[2]
    x = az % 360.0 / 360.0 * n
    k, part = int(x) % n, x - math.floor(x)
    top = (1.0 - part) * H[:, :, k] + part * H[:, :, (k + 1) % n]
    return np.clip((e + DISC_RADIUS_DEG - top) / (2.0 * DISC_RADIUS_DEG), 0.0, 1.0)


def coarse(z, k):
    h, w = (n // k for n in z.shape)
    return z[:h * k, :w * k].reshape(h, k, w, k).mean(axis=(1, 3))


def around(w, z, pack):
    dem, res, r0, r1, c0, c1 = hf.load_dem()[:6]
    dem = fill(np.array(dem, dtype=float))
    inside = coarse(z.astype(float), int(round(res / SITE_STEP)))
    gap = inside - dem[r0:r1, c0:c1]
    r, c = np.arange(dem.shape[0]) - r0, np.arange(dem.shape[1]) - c0
    a, b = np.clip(r, 0, r1 - r0 - 1), np.clip(c, 0, c1 - c0 - 1)
    far = np.hypot((r - a)[:, None], (c - b)[None, :]) * res
    dem += gap[np.ix_(a, b)] * np.clip(1.0 - far / FADE, 0.0, 1.0)

    def place(k):
        middle_of = (k - 1) / 2.0
        return dict(step=k * res, x0=w.xs[0] + (middle_of - c0) * res, y0=w.ys[0] - (middle_of - r0) * res)
    k, m = AROUND
    pack.add("around", coarse(dem, k))
    low = coarse(dem, m)
    H = hf.horizon_field(low, m * res, 0, low.shape[0], 0, low.shape[1], w.H.shape[2], 30000.0)
    return dem, H, place(1), place(k), place(m)


def small(H):
    lo, hi = float(H.min()), float(H.max())
    step = (hi - lo) / 65535.0
    return np.rint((np.moveaxis(H, 2, 0).astype(float) - lo) / step).astype(np.uint16), dict(low=lo, step=step)


def site(w, base):
    pack, (mx, my) = Pack(), middle(w)
    cell = w.xs[1] - w.xs[0]
    k = int(round(cell / SITE_STEP))
    x0, y0 = w.xs[0] - (cell - SITE_STEP) / 2, w.ys[0] + (cell - SITE_STEP) / 2
    z = fill(base(x0, y0, SITE_STEP, (w.shape[0] * k, w.shape[1] * k)))
    pack.add("height", coarse(z, 2))
    dem, wide, best_at, ground_at, light_at = around(w, z, pack)
    fine = Pack()
    fine.add("height", z)
    fine.add("around", dem)
    extra = fine.write(f"{OUT}/ground", dict(height_at=dict(step=SITE_STEP, x0=x0 - mx, y0=y0 - my),
                                             around_at=dict(best_at, x0=best_at["x0"] - mx, y0=best_at["y0"] - my)))

    hours = np.arange(0.0, SYNODIC_HOURS + 1.0)
    el, az = sun_position(hours)
    H, scale = small(w.H)
    pack.add("horizon", H, "u2")
    wide, wide_scale = small(wide)
    pack.add("around_horizon", wide, "u2")
    pack.add("sun", np.stack([el, az], axis=1))
    pack.add("drivable", w.passable, "u1")

    info = dict(middle=[mx, my], cell=cell, cells=list(w.shape), x0=w.xs[0] - mx, y0=w.ys[0] - my,
                height=dict(step=2 * SITE_STEP, x0=x0 + SITE_STEP / 2 - mx, y0=y0 - SITE_STEP / 2 - my), horizon=scale,
                around=dict(ground_at, x0=ground_at["x0"] - mx, y0=ground_at["y0"] - my),
                around_horizon=dict(light_at, x0=light_at["x0"] - mx, y0=light_at["y0"] - my,
                                    low=wide_scale["low"], scale=wide_scale["step"]),
                disc=DISC_RADIUS_DEG, moon_radius=R_MOON, month=SYNODIC_HOURS, battery=w.cap, reserve=w.floor,
                budget=w.cap - budget_Wh())
    size = pack.write(f"{OUT}/site", info) + extra

    back = np.moveaxis(H, 0, 2) * scale["step"] + scale["low"]
    wrong, off = [], []
    for h in np.arange(5.0, SYNODIC_HOURS, 79.0):
        a, b = w.sun(h)
        e = sun_height(w, a, b)
        true, ours = share_of_sun(e, w.H, b), share_of_sun(e, back, b)
        wrong.append(((true > 0.0) != (ours > 0.0)).mean())
        off.append(np.abs(true - ours).max())
    print(f"\n  site        {w.shape[1]} x {w.shape[0]} squares, height {z.min():.0f} to {z.max():.0f} m   {size / 1e6:.1f} MB")
    print(f"  sunlight    {len(wrong)} moments compared: {100 * np.mean(wrong):.2f}% of squares differ, "
          f"light off by {100 * max(off):.1f}% at most")
    return np.mean(wrong) < 0.01 and max(off) < 0.05


# trips

class Seen(tr.Leg):

    def look(self, to):
        path = super().look(to)
        self.trip.saw(self, to, path)
        return path

    def touched(self, cell):
        before = self.hit | self.low
        out = super().touched(cell)
        for i in (self.hit | self.low) - before:
            self.trip.mark(self.eyes, i, HIT)
        return out


class Watched(tr.Trip):

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows, self.marks, self.level, self.false = [], [], {}, {}
        self.plans, self.looks_at, self.squares, self.routes = [], [], [], []
        self.state, self.leg, self.legs, self.old_level = None, None, 0, self.router.level.copy()
        self.spend = self.w.spend
        self.w.spend = self.spent

    def spent(self, st, load, P_sun, dt):
        self.spend(st, load, P_sun, dt)
        self.power = load, P_sun
        if self.state is not None:
            self.row(self.where, P_sun > 0.0, False, self.state)

    def row(self, at, lit, lamps, state):
        self.rows.append((self.st.t, *at, self.st.soc, lit, lamps, state, *self.power))

    def drove(self, a, b, seconds, idx):
        n = self.driven
        super().drove(a, b, seconds, idx)
        if self.driven > n:
            lit = self.sun(idx)[0]
            self.row(b, lit, self.lamps_on and not lit, DRIVE)

    def rest(self, hours, hibernate):
        self.state = SLEEP if hibernate else WAIT
        out = super().rest(hours, hibernate)
        self.state = None
        return out

    def charge(self):
        self.state = CHARGE
        super().charge()
        self.state = None

    def drive_to(self, path, aim, *a, **k):
        self.routes.append(dict(t=self.st.t, aim=aim, squares=[int(v) for v in path]))
        return super().drive_to(path, aim, *a, **k)

    def learn(self, leg, end):
        super().learn(leg, end)
        now = self.router.level
        for i in np.flatnonzero(now != self.old_level):
            self.squares.append((self.st.t, i, now.flat[i]))
        self.old_level = now.copy()

    def mark(self, eyes, i, level):
        k = key(eyes.x[i], eyes.y[i])
        if eyes.fake[i]:
            self.false[k] = eyes.x[i], eyes.y[i], eyes.D[i]
        self.level[k] = level
        self.marks.append((self.st.t, k, level))

    def saw(self, leg, to, path):
        e = leg.eyes
        if leg is not self.leg:
            self.leg, self.levels, self.legs = leg, np.zeros(len(e.level), dtype=int), self.legs + 1
        for i in np.flatnonzero(e.level != self.levels):
            old, new = self.level.get(key(e.x[i], e.y[i]), 0), int(e.level[i])
            if old == 0 or (old < HIT and new > old) or (old == UNKNOWN and new == CAUTION):
                self.mark(e, i, new)
        self.levels = e.level.copy()
        (x, y), (tx, ty) = leg.xy(leg.pos), leg.xy(to)
        self.looks_at.append((self.st.t, math.degrees(math.atan2(ty - y, tx - x))))
        if path is None:
            return
        line = path[np.unique(np.r_[0:len(path):4, len(path) - 1])]
        line = np.stack([leg.g["x0"] + line[:, 1] * leg.res, leg.g["y0"] - line[:, 0] * leg.res], axis=1)
        if self.plans and self.plans[-1][2] == self.legs and cKDTree(self.plans[-1][1]).query(line)[0].max() < 1.0:
            return
        self.plans.append((self.st.t, line, self.legs))


def thin(rows):
    keep, last = [0], rows[0]
    for i, r in enumerate(rows[1:-1], 1):
        if math.hypot(r[1] - last[1], r[2] - last[2]) >= 0.5 or r[4:7] != last[4:7] or r[6] != DRIVE \
                or rows[i + 1][6] != r[6]:
            keep.append(i)
            last = r
    return np.array([rows[i] for i in keep + [len(rows) - 1]], dtype=float)


def tiles_near(xy, reach):
    size, out = gr.TILE, set()
    for i, j in {(int(x // size), int(y // size)) for x, y in xy}:
        k = int(reach // size) + 1
        out |= {(i + a, j + b) for a in range(-k, k + 1) for b in range(-k, k + 1)}
    corner = np.array(sorted(out))
    tree, mid = cKDTree(xy), (corner + 0.5) * size
    near = [len(tree.query_ball_point(m, reach + size)) and
            np.hypot(*np.maximum(np.abs(xy[tree.query_ball_point(m, reach + size)] - m) - size / 2, 0.0).T).min() <= reach
            for m in mid]
    return corner[np.array(near, dtype=bool)]


def tile(i, j, t):
    x, y = (i + 0.5) * gr.TILE, (j + 0.5) * gr.TILE
    g = gr.build([(x - 1.0, y), (x + 1.0, y)], t.ground, 1.0, t.seed, t.base_fn, t.share)
    n, k = int(gr.TILE / FINE_STEP) + 1, int(round(FINE_STEP / g["res"]))
    r = int(round((g["y0"] - (j + 1) * gr.TILE) / g["res"]))
    c = int(round((i * gr.TILE - g["x0"]) / g["res"]))
    z = fill((g["base"] + g["relief"])[r:r + n * k:k, c:c + n * k:k].astype(float))
    ro = g["rocks"]
    m = (np.floor(ro["x"] / gr.TILE) == i) & (np.floor(ro["y"] / gr.TILE) == j)
    return z, np.stack([ro[v][m] for v in ("x", "y", "D", "h")], axis=1)


def fly(i):
    world, planner = PLACE["world"], PLACE["planner"]
    share = td.SHARES[i % len(td.SHARES)]
    hour, start, target, _ = td.pick(world, planner, i)
    seed = tr.easy_start(world, start, i + 1, share)
    t = Watched(world, planner, "patchy", share, seed, PLACE["base"], PLACE["sight"])
    kind, tr.Leg = tr.Leg, Seen
    try:
        out = t.fly(target, start, hour)
    finally:
        tr.Leg = kind
        del world.spend
    return t, out, hour, start, target


def export(i, saved):
    t0 = time.time()
    t, out, hour, start, target = fly(i)
    mx, my = middle(t.w)
    rows = thin(t.rows) if t.rows else np.zeros((0, len(TRACK)))
    x0, y0 = t.centre(start)
    first = [hour, *(rows[0, 1:3] if len(rows) else (x0, y0)), t.st.soc0, *(rows[0, 4:6] if len(rows) else (1, 0)), DRIVE, 0, 0]
    rows = np.vstack([first, rows])
    xy = rows[:, 1:3].copy()

    pack = Pack()
    corners = tiles_near(xy, FINE_NEAR)
    made = [tile(a, b, t) for a, b in corners.tolist()]
    low = np.array([z.min() for z, _ in made])
    pack.add("tiles", np.stack([np.rint((z - v) / MM) for (z, _), v in zip(made, low)]), "u2")
    pack.add("tile_at", np.c_[corners * gr.TILE - (mx, my), low])

    rocks = np.concatenate([r for _, r in made])
    ids = {key(*r[:2]): n for n, r in enumerate(rocks)}
    use = (rocks[:, 3] > gr.p("rock_limit")) | (cKDTree(xy).query(rocks[:, :2])[0] <= SMALL_NEAR)
    lost = 0
    for _, k, _ in t.marks:
        if k in ids:
            use[ids[k]] = True
        elif k not in t.false:
            lost += 1
    rocks = rocks[use]
    real = len(rocks)
    rocks = np.vstack([rocks, np.array([(*v, 0.0) for v in t.false.values()]).reshape(-1, 4)])
    ids = {key(*r[:2]): n for n, r in enumerate(rocks)}
    rocks[:, :2] -= mx, my
    pack.add("rocks", rocks)
    pack.add("marks", np.array([(a - hour, ids[k], v) for a, k, v in t.marks if k in ids]).reshape(-1, 3))

    a, b = xy.min(axis=0) - NEAR_EDGE, xy.max(axis=0) + NEAR_EDGE
    a, b = np.floor(a / NEAR_STEP) * NEAR_STEP, np.ceil(b / NEAR_STEP) * NEAR_STEP
    w, h = np.rint((b - a) / NEAR_STEP).astype(int) + 1
    near = fill(t.base_fn(a[0], b[1], NEAR_STEP, (h, w)))
    pack.add("near", near)

    rows[:, 0] -= hour
    rows[:, 1:3] -= mx, my
    pack.add("track", rows)
    lines = [p[1] for p in t.plans]
    pack.add("plan_points", np.concatenate(lines) - (mx, my) if lines else np.zeros((0, 2)))
    at = np.cumsum([0] + [len(v) for v in lines])[:-1]
    pack.add("plans", np.array([(p[0] - hour, n, len(p[1])) for p, n in zip(t.plans, at)]).reshape(-1, 3))
    pack.add("looks", np.array([(v - hour, d) for v, d in t.looks_at]).reshape(-1, 2))
    pack.add("squares", np.array([(v - hour, n, k) for v, n, k in t.squares]).reshape(-1, 3))

    log = [dict(e, t=e["t"] - hour, x=e["x"] - mx, y=e["y"] - my) for e in t.log]
    info = dict(trip=i, hour=hour, start=start, target=target, share=t.share, seed=t.seed, out=out, real_rocks=real,
                columns=TRACK, states=["drive", "wait", "charge", "sleep"], rock_limit=gr.p("rock_limit"),
                rock_columns=["x", "y", "width", "height"], tile=dict(size=gr.TILE, step=FINE_STEP, unit=MM),
                levels={str(CAUTION): "caution", str(UNKNOWN): "no height", str(SUSPECT): "maybe blocked",
                        str(BLOCKED): "blocked", str(HIT): "hit"},
                near=dict(step=NEAR_STEP, x0=a[0] - mx, y0=b[1] - my), log=log,
                routes=[dict(r, t=r["t"] - hour) for r in t.routes])
    size = pack.write(f"{OUT}/trip_{i:02d}", info)

    diff = [k for k in SAME if saved and saved[k] != out[k]]
    ok = not diff and lost == 0 and abs(rows[-1, 3] - out["battery_end"]) <= 1.0
    text = ("not in the 99 trips" if not saved else "same as the test drive" if not diff else
            "DIFFERENT: " + ", ".join(f"{k} {out[k]}, was {saved[k]}" for k in diff))
    print(f"\n  trip {i:2d}     {out['result']}, {out['driven']} m, {out['hours']:.1f} h, {out['hits']} hits, {out['faults']} faults")
    print(f"              {len(rows)} track points, {len(made)} ground tiles, {real} rocks, {len(t.false)} false rocks, "
          f"{len(t.plans)} paths")
    print(f"              {size / 1e6:.1f} MB, {time.time() - t0:.0f} s, {text}" + (f", {lost} rocks MISSING" if lost else ""), flush=True)
    return ok, dict(trip=i, share=t.share, **{k: out[k] for k in SAME + ("reached", "reason")})


def choose(rows):
    # one trip of each kind, the shortest that shows it
    r = [dict(v["sees"], i=i) for i, v in rows.items()]
    done = [v for v in r if v["result"] == "done"]
    kinds = [[v for v in done if v["hits"] == 0 and v["faults"] == 0 and v["driven"] > 400],
             [v for v in done if v["faults"] > 0 and v["driven"] > 400],
             [v for v in done if v["new_routes"] > 1 and v["driven"] > 400],
             [v for v in r if v["charges"] > 0],
             [v for v in r if v["reason"] == "target is too rocky" and v["driven"] > 400],
             [v for v in r if v["result"] == "lost"]]
    out = []
    for k in kinds:
        k = sorted((v for v in k if v["i"] not in out), key=lambda v: v["driven"])
        out += [v["i"] for v in k[:1]]
    return out


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, nargs="*", default=None, help="numbers of the test drives to export")
    ap.add_argument("--site", action="store_true", help="only the ground and the sunlight, keeps the trips")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    td.init_worker()
    PLACE.update(td._W)
    if a.site:
        sys.exit(0 if site(PLACE["world"], PLACE["base"]) else "  SOMETHING IS WRONG, see above")
    saved = td.load()
    trips = choose(saved) if a.trips is None else a.trips
    if not trips:
        sys.exit("no test drives found, run src/hazards/test_drives.py first or give --trips")
    good, cards = [site(PLACE["world"], PLACE["base"])], []
    print(f"\n  trips to export: {', '.join(map(str, trips))}", flush=True)
    for i in trips:
        ok, card = export(i, saved.get(i, {}).get("sees"))
        good.append(ok)
        cards.append(card)
    with open(f"{OUT}/trips.json", "w") as f:
        json.dump(cards, f, indent=1)
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    print(f"\n  wrote {OUT}, {size / 1e6:.1f} MB in all")
    print("  ALL GOOD\n" if all(good) else "  SOMETHING IS WRONG, see above\n")


if __name__ == "__main__":
    main()
