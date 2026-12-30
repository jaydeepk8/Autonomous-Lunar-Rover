import sys
sys.path.insert(0, "src/illumination")
sys.path.insert(0, "src/energy")
sys.path.insert(0, "src/planning")

import argparse
import json
import os
import time
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt, label

PARAMS = {
    "rock_limit": dict(
        value=0.15, unit="m", tag="spec", sweep=(0.20,),
        source="tallest obstacle VIPER must handle (NTRS 20240013903); an earlier NASA "
               "deck lists 20 cm (NTRS 20220000441)"),
    "slope_limit": dict(
        value=25.0, unit="deg", tag="assumed", sweep=(20.0, 30.0),
        source="same limit as src/energy/edges.py"),
    "rover_half_width": dict(
        value=0.9, unit="m", tag="spec",
        source="VIPER is about 1.8 m wide (NTRS 20220000441)"),
    "clearance": dict(
        value=0.2, unit="m", tag="assumed", sweep=(0.1, 0.5),
        source="gap kept between the rover body and an obstacle"),
    "res": dict(
        value=0.25, unit="m", tag="assumed",
        source="fine grid; slopes are read over two cells = 0.5 m, one wheel diameter"),
    "strip_half": dict(
        value=40.0, unit="m", tag="assumed",
        source="ground is built this far either side of the route"),
    "rock_min": dict(
        value=0.10, unit="m", tag="assumed",
        source="smallest rock width built; anything smaller is left out"),
    "rock_max": dict(
        value=10.0, unit="m", tag="assumed",
        source="largest rock width built; the NASA rock laws are only stated below 2 m"),
    "h_over_d": dict(
        value=0.60, unit="-", tag="spec",
        source="mean rock height / width, Apollo and Lunokhod sites (SLS-SPEC-159 3.4.1.4)"),
    "h_over_d_sd": dict(
        value=0.28, unit="-", tag="spec",
        source="spread of rock height / width (SLS-SPEC-159 3.4.1.4)"),
    "crater_min": dict(
        value=1.0, unit="m", tag="assumed",
        source="smallest crater built; smaller ones are only about 10 cm deep"),
    "crater_max": dict(
        value=20.0, unit="m", tag="assumed", sweep=(10.0, 40.0),
        source="largest crater built; bigger ones already show in the 5 m elevation map"),
    "rocky_crater_min": dict(
        value=10.0, unit="m", tag="assumed",
        source="only fresh craters this wide dig deep enough to throw out extra rocks"),
    "rocky_boost": dict(
        value=5.0, unit="-", tag="assumed", sweep=(1.0, 10.0),
        source="rock density at the rim of a fresh crater compared with open ground"),
    "rocky_share": dict(
        value=0.2, unit="-", tag="assumed", sweep=(0.1, 0.3),
        source="share of patchy ground inside rocky areas; boulders near Shackleton are uneven, no share published"),
    "patch_min": dict(
        value=30.0, unit="m", tag="assumed", source="radius of the smallest rocky area"),
    "rocky_min": dict(
        value=0.2, unit="-", tag="assumed",
        source="rocks in the mildest rocky area compared with blocky ground; the worst has all of them"),
    "patch_max": dict(
        value=100.0, unit="m", tag="assumed", source="radius of the largest rocky area"),
    "rocky_decay": dict(
        value=0.7, unit="crater radii", tag="assumed",
        source="how fast the extra rocks thin out; same decay as NASA synthterrain"),
}

# N(>=D) = A * D^-b, rocks per m2, D in m (NASA synthterrain, rock/functions.py)
ROCK_LAWS = {
    "typical": dict(A=0.0003, b=2.482, source="VIPER-MSE-SPEC-001, via NASA synthterrain"),
    "blocky": dict(A=0.002, b=2.6607, source="'Haworth' law in NASA synthterrain, no citation given"),
}
# craters per m2, D up to 80 m
CRATER_LAW = dict(A=29174.0 / 1e6, b=1.92, source="VIPER-MSE-SPEC-001, via NASA synthterrain")

# SLS-SPEC-159 table 3.4.1.2-2: share of craters, steepest wall (deg), depth / width
CRATER_CLASSES = [
    dict(share=0.005, wall=(35.0, 40.0), depth=(0.12, 0.20)),
    dict(share=0.025, wall=(25.0, 35.0), depth=(0.12, 0.20)),
    dict(share=0.17, wall=(15.0, 25.0), depth=(0.10, 0.15)),
    dict(share=0.30, wall=(10.0, 15.0), depth=(0.07, 0.10)),
    dict(share=0.50, wall=(3.0, 10.0), depth=(0.00, 0.07)),
]
FRESH_DEPTH = ((10.0, 0.10), (np.inf, 0.11))   # fresh depth / width below 10 m, and above

FREE, ROCK, CRATER, STEEP, CAUTION, OUTSIDE = 0, 1, 2, 3, 4, 255
PROFILE_R = 3.0      # crater shapes are built out to 3 radii
PROFILE_N = 151
TILE, BLOCK, SHIFT = 40.0, 200.0, 10 ** 6

LIMITATIONS = [
    "Rocks and craters are generated from published size laws; they are not the real ones at Site04.",
    "Rock counts below about 1 m are extended from the laws, not measured at this site.",
    "The Shackleton boulder survey covers sunlit ground only; the same laws are used inside permanent shadow.",
    "The typical rock law gives several times more rocks than a 0.25 m image survey counted on a nearby ridge.",
    "The NASA rock laws are stated for rocks under 2 m and are extended to 10 m here.",
    "The blocky rock law carries no citation in NASA's code.",
    "Crater wall steepness follows NASA's class shares for all craters under 1 km. Small fresh craters "
    "are shallower than the same table says, so wall slope and depth cannot both match; slope is matched.",
    "Craters over 20 m are taken from the 5 m elevation map, which may smooth them.",
    "Size, shape, share and rockiness of the rocky areas on patchy ground are assumed, not measured at this site.",
    "Soft soil that looks normal is not modelled.",
    "Rocks up to the height limit are marked caution whatever their shape; how sharp they are is not modelled.",
    "Rocks narrower than 10 cm are not built.",
]


def p(name):
    return PARAMS[name]["value"]


def count_law(d, law, factor=1.0):
    return factor * law["A"] * np.asarray(d, dtype=float) ** -law["b"]


def draw_sizes(n, law, lo, hi, rng):
    # small ones common, big ones rare, following the law between lo and hi
    top, bottom = count_law(lo, law), count_law(hi, law)
    u = bottom + (top - bottom) * rng.random(n)
    return (u / law["A"]) ** (-1.0 / law["b"])


def draw_height_ratio(n, rng):
    out = rng.normal(p("h_over_d"), p("h_over_d_sd"), n)
    while True:
        bad = (out < 0.1) | (out > 1.2)
        if not bad.any():
            return out
        out[bad] = rng.normal(p("h_over_d"), p("h_over_d_sd"), int(bad.sum()))


def fresh_profile(r, depth):
    # Fassett & Thomson (2014) eq. 4 with a flat floor, as in NASA synthterrain; units of crater width
    inner = -0.228809953 + 0.227533882 * r + 0.083116795 * r ** 2 - 0.039499407 * r ** 3
    outer = 0.188253307 - 0.187050452 * r + 0.01844746 * r ** 2 + 0.01505647 * r ** 3
    rim = 0.036822095
    z = np.where(r <= 0.98, inner, np.where(r <= 1.02, rim, np.where(r <= 1.5, outer, 0.0)))
    return np.maximum(z, rim - depth)


def wall_slope(z):
    dr = PROFILE_R / (PROFILE_N - 1)
    return np.degrees(np.arctan(2.0 * np.abs(np.diff(z)).max() / dr))


@lru_cache(maxsize=None)
def crater_shapes(depth):
    """Wear a fresh crater down step by step; keep one shape per half degree of wall slope."""
    r = np.linspace(0.0, PROFILE_R, PROFILE_N)
    dr = r[1]
    z = fresh_profile(r, depth)
    slopes, shapes = [wall_slope(z)], [z.copy()]
    dt = 0.2 * dr ** 2
    while slopes[-1] > 2.5:
        lap = np.zeros_like(z)
        lap[1:-1] = ((z[2:] - 2 * z[1:-1] + z[:-2]) / dr ** 2
                     + (z[2:] - z[:-2]) / (2 * dr * r[1:-1]))
        lap[0] = 4.0 * (z[1] - z[0]) / dr ** 2
        z = z + dt * lap
        s = wall_slope(z)
        if s <= slopes[-1] - 0.5:
            slopes.append(s)
            shapes.append(z.copy())
    return np.array(slopes), np.array(shapes)


def draw_craters(xy, D, rng):
    n = len(D)
    cls = rng.choice(len(CRATER_CLASSES), size=n, p=[c["share"] for c in CRATER_CLASSES])
    lo = np.array([c["wall"][0] for c in CRATER_CLASSES])[cls]
    hi = np.array([c["wall"][1] for c in CRATER_CLASSES])[cls]
    want = lo + (hi - lo) * rng.random(n)
    kind = (D >= FRESH_DEPTH[0][0]).astype(int)
    shape, wall, depth = np.zeros(n, int), np.zeros(n), np.zeros(n)
    for k, (_, dd) in enumerate(FRESH_DEPTH):
        slopes, shapes = crater_shapes(dd)
        m = kind == k
        shape[m] = np.abs(slopes[None, :] - want[m, None]).argmin(axis=1)
        wall[m] = slopes[shape[m]]
        depth[m] = (shapes.max(axis=1) - shapes[:, 0])[shape[m]] * D[m]
    return dict(x=xy[0], y=xy[1], D=D, cls=cls, kind=kind, shape=shape, wall=wall, depth=depth)


@njit(cache=True)
def _stamp_craters(z, x0, y0, res, cx, cy, D, table):
    h, w = z.shape
    nr = table.shape[1]
    for i in range(len(D)):
        R = D[i] / 2.0
        reach = PROFILE_R * R
        c0, c1 = int((cx[i] - reach - x0) / res), int((cx[i] + reach - x0) / res) + 1
        r0, r1 = int((y0 - cy[i] - reach) / res), int((y0 - cy[i] + reach) / res) + 1
        for r in range(max(r0, 0), min(r1 + 1, h)):
            for c in range(max(c0, 0), min(c1 + 1, w)):
                d = np.hypot(x0 + c * res - cx[i], y0 - r * res - cy[i]) / R
                f = d / PROFILE_R * (nr - 1)
                k = int(f)
                if k < nr - 1:
                    z[r, c] += D[i] * (table[i, k] * (1.0 - f + k) + table[i, k + 1] * (f - k))


@njit(cache=True)
def _stamp_rocks(haz, x0, y0, res, rx, ry, D, code, outside, only_free):
    h, w = haz.shape
    for i in range(len(D)):
        reach = max(D[i] / 2.0 + res / 2.0, 0.71 * res)      # count a cell as soon as the rock touches it
        c0, c1 = int((rx[i] - reach - x0) / res), int((rx[i] + reach - x0) / res) + 1
        r0, r1 = int((y0 - ry[i] - reach) / res), int((y0 - ry[i] + reach) / res) + 1
        for r in range(max(r0, 0), min(r1 + 1, h)):
            for c in range(max(c0, 0), min(c1 + 1, w)):
                if haz[r, c] == outside or (only_free and haz[r, c] != 0):
                    continue
                if np.hypot(x0 + c * res - rx[i], y0 - r * res - ry[i]) <= reach:
                    haz[r, c] = code


def slope_deg(z, res):
    gy, gx = np.gradient(z, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def distance_to_route(shape, x0, y0, res, route):
    away = np.ones(shape, dtype=bool)
    for (xa, ya), (xb, yb) in zip(route[:-1], route[1:]):
        n = max(int(np.hypot(xb - xa, yb - ya) / res * 2), 1) + 1
        c = np.rint((np.linspace(xa, xb, n) - x0) / res).astype(int)
        r = np.rint((y0 - np.linspace(ya, yb, n)) / res).astype(int)
        away[r, c] = False
    return (distance_transform_edt(away) * res).astype(np.float32)


def rng_at(seed, kind, factor, i, j):
    return np.random.default_rng([seed, kind, int(round(factor * 100)), i + SHIFT, j + SHIFT])


def tiles(x, y, size):
    a = np.stack([np.floor(x / size), np.floor(y / size)], axis=1).astype(int)
    return [tuple(int(v) for v in t) for t in np.unique(a, axis=0)]


def rim_ring():
    s = np.linspace(1.0, PROFILE_R, 200)
    w = np.exp(-(s - 1.0) / p("rocky_decay")) * s
    return s, w / w.sum(), 2.0 * np.pi * w.sum() * (s[1] - s[0])


def rim_share(factor):
    # extra rock area per m2 of ground
    D = np.linspace(p("rocky_crater_min"), p("crater_max"), 400)
    density = -np.gradient(count_law(D, CRATER_LAW, factor), D)
    fresh = CRATER_CLASSES[0]["share"] + CRATER_CLASSES[1]["share"]
    return fresh * (p("rocky_boost") - 1.0) * rim_ring()[2] * np.trapezoid(density * (D / 2.0) ** 2, D)


def tile_craters(i, j, factor, seed):
    rng = rng_at(seed, 0, factor, i, j)
    lo, hi = p("crater_min"), p("crater_max")
    n = rng.poisson((count_law(lo, CRATER_LAW, factor) - count_law(hi, CRATER_LAW, factor)) * TILE ** 2)
    xy = ((i + rng.random(n)) * TILE, (j + rng.random(n)) * TILE)
    return draw_craters(xy, draw_sizes(n, CRATER_LAW, lo, hi, rng), rng)


def tile_rocks(i, j, name, craters, factor, seed):
    rng = rng_at(seed, 1 + sorted(ROCK_LAWS).index(name), factor, i, j)
    law, lo, hi = ROCK_LAWS[name], p("rock_min"), p("rock_max")
    rate = (count_law(lo, law) - count_law(hi, law)) / (1.0 + rim_share(factor))
    n = rng.poisson(rate * TILE ** 2)
    x, y = [(i + rng.random(n)) * TILE], [(j + rng.random(n)) * TILE]
    s, w, ring = rim_ring()
    for k in np.flatnonzero((craters["cls"] <= 1) & (craters["D"] >= p("rocky_crater_min"))):
        R = craters["D"][k] / 2.0
        m = rng.poisson(rate * (p("rocky_boost") - 1.0) * ring * R ** 2)
        d, a = rng.choice(s, size=m, p=w) * R, rng.random(m) * 2.0 * np.pi
        x.append(craters["x"][k] + d * np.cos(a))
        y.append(craters["y"][k] + d * np.sin(a))
    x, y = np.concatenate(x), np.concatenate(y)
    D = draw_sizes(x.size, law, lo, hi, rng)
    h = D * draw_height_ratio(x.size, rng)
    return dict(x=x, y=y, D=D, h=h, near=np.arange(x.size) >= n, luck=rng.random(x.size))


def join(parts, keep):
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    m = keep(out["x"], out["y"])
    return {k: v[m] for k, v in out.items()}


def rocky_areas(x, y, seed, share):
    lo, hi = p("patch_min"), p("patch_max")
    rate = -np.log(1.0 - share) / (np.pi * (hi ** 3 - lo ** 3) / (3.0 * (hi - lo)))
    near = {(i + a, j + b) for i, j in tiles(x, y, BLOCK) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    out = []
    for i, j in sorted(near):
        rng = rng_at(seed, 9, share, i, j)
        n = rng.poisson(rate * BLOCK ** 2)
        out.append(np.stack([(i + rng.random(n)) * BLOCK, (j + rng.random(n)) * BLOCK,
                             lo + (hi - lo) * rng.random(n),
                             p("rocky_min") + (1.0 - p("rocky_min")) * rng.random(n)], axis=1))
    return np.concatenate(out)


def rockiness(x, y, areas):
    # 0 = typical, 1 = blocky
    out = np.zeros(np.broadcast(x, y).shape, dtype=np.float32)
    for cx, cy, R, level in areas:
        m = np.hypot(x - cx, y - cy) <= R
        out[m] = np.maximum(out[m], level)
    return out


def build(route, ground="typical", crater_factor=1.0, seed=1, base_fn=None, share=None):
    res, half = p("res"), p("strip_half")
    margin = half + PROFILE_R * p("crater_max") / 2.0
    route = np.asarray(route, dtype=float)
    x0 = np.floor((route[:, 0].min() - margin) / res) * res
    y0 = np.ceil((route[:, 1].max() + margin) / res) * res
    w = int(np.ceil((route[:, 0].max() + margin - x0) / res)) + 1
    h = int(np.ceil((y0 - route[:, 1].min() + margin) / res)) + 1
    dist = distance_to_route((h, w), x0, y0, res, route)
    r, c = np.nonzero(dist <= margin)
    area = r.size * res ** 2
    cx, cy = x0 + c * res, y0 - r * res
    here = tiles(cx, cy, TILE)

    def inside(x, y):
        a, b = np.rint((y0 - y) / res).astype(int), np.rint((x - x0) / res).astype(int)
        ok = (a >= 0) & (b >= 0) & (a < h) & (b < w)
        ok[ok] = dist[a[ok], b[ok]] <= margin
        return ok

    raw = {t: tile_craters(*t, crater_factor, seed) for t in here}
    craters = join(list(raw.values()), inside)
    share = p("rocky_share") if share is None else share
    areas = rocky_areas(cx, cy, seed, share) if ground == "patchy" else np.zeros((0, 4))

    def rocks_of(name):
        return join([tile_rocks(*t, name, raw[t], crater_factor, seed) for t in here], inside)

    yy, xx = np.ogrid[:h, :w]
    if ground == "patchy":
        easy, hard = rocks_of("typical"), rocks_of("blocky")
        a = rockiness(easy["x"], easy["y"], areas) == 0
        b = hard["luck"] < rockiness(hard["x"], hard["y"], areas)
        rocks = {k: np.concatenate([easy[k][a], hard[k][b]]) for k in easy}
        rocky = rockiness(x0 + xx * res, y0 - yy * res, areas)
    else:
        rocks = rocks_of(ground)
        rocky = np.full((h, w), float(ground == "blocky"), dtype=np.float32)

    relief = np.zeros((h, w), dtype=np.float32)
    for k, (_, dd) in enumerate(FRESH_DEPTH):
        m = craters["kind"] == k
        if m.any():
            _stamp_craters(relief, x0, y0, res, craters["x"][m], craters["y"][m], craters["D"][m],
                           crater_shapes(dd)[1][craters["shape"][m]])

    base = np.zeros_like(relief) if base_fn is None else base_fn(x0, y0, res, (h, w))
    lim = p("slope_limit")
    steep_known = slope_deg(base, res) > lim
    steep_now = slope_deg(base + relief, res) > lim
    haz = np.zeros((h, w), dtype=np.uint8)
    haz[steep_now] = CRATER
    haz[steep_known] = STEEP
    haz[~np.isfinite(base)] = STEEP
    haz[dist > half] = OUTSIDE
    tall = rocks["h"] > p("rock_limit")
    _stamp_rocks(haz, x0, y0, res, rocks["x"][tall], rocks["y"][tall], rocks["D"][tall], ROCK, OUTSIDE, False)
    _stamp_rocks(haz, x0, y0, res, rocks["x"][~tall], rocks["y"][~tall], rocks["D"][~tall], CAUTION, OUTSIDE, True)
    return dict(x0=x0, y0=y0, res=res, route=route, area=area, hazard=haz, known=steep_known,
                base=base, relief=relief, rocks=rocks, craters=craters, dist=dist,
                ground=ground, crater_factor=crater_factor, seed=seed, rocky=rocky, areas=areas, share=share)


def blocked_for_rover(hazard, res):
    # cells where the rover's centre may not go, caution cells are allowed
    reach = p("rover_half_width") + p("clearance")
    return distance_transform_edt((hazard == FREE) | (hazard == CAUTION)) * res <= reach


def to_cell(g, x, y):
    return int(round((g["y0"] - y) / g["res"])), int(round((x - g["x0"]) / g["res"]))


def way_through(g, hazard):
    """Is there any path for the rover's body from the first route cell to the last?"""
    ok = ~blocked_for_rover(hazard, g["res"])
    lab, _ = label(ok, np.ones((3, 3)))

    def near(pt, reach=20.0):
        # the rover has reached a 40 m planner cell once it is inside it
        r, c = to_cell(g, *pt)
        k = int(reach / g["res"])
        a = lab[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1]
        return set(np.unique(a)) - {0}
    return bool(near(g["route"][0]) & near(g["route"][-1]))


def route_length(route):
    return float(np.hypot(*np.diff(route, axis=0).T).sum())


def distance_to_line(route, x, y):
    best = np.full(len(x), np.inf)
    for (xa, ya), (xb, yb) in zip(route[:-1], route[1:]):
        L2 = (xb - xa) ** 2 + (yb - ya) ** 2
        t = np.clip(((x - xa) * (xb - xa) + (y - ya) * (yb - ya)) / max(L2, 1e-9), 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - xa - t * (xb - xa), y - ya - t * (yb - ya)))
    return best


def summary(g):
    ro, cr = g["rocks"], g["craters"]
    km = route_length(g["route"]) / 1000.0
    half = p("rover_half_width")
    tall = ro["h"] > p("rock_limit")
    under = distance_to_line(g["route"], ro["x"], ro["y"]) <= half + ro["D"] / 2.0
    hit, small = tall & under, ~tall & under
    steep = cr["wall"] > p("slope_limit")
    hit_c = steep & (distance_to_line(g["route"], cr["x"], cr["y"]) <= half + cr["D"] / 2.0)
    inside = g["hazard"] != OUTSIDE
    known_only = np.where(g["hazard"] == OUTSIDE, OUTSIDE,
                          np.where(g["known"], STEEP, FREE)).astype(np.uint8)
    return dict(
        route_km=km, strip_km2=float(inside.sum() * g["res"] ** 2 / 1e6),
        rocks=int(tall.size), rocks_tall=int(tall.sum()),
        rocks_tall_per_cell=float(tall.sum() / g["area"] * 1600.0),
        craters=int(steep.size), craters_steep=int(steep.sum()),
        rock_hits_per_km=float(hit.sum() / km), small_per_km=float(small.sum() / km),
        crater_hits_per_km=float(hit_c.sum() / km),
        share_rock=float((g["hazard"][inside] == ROCK).mean()),
        share_caution=float((g["hazard"][inside] == CAUTION).mean()),
        share_crater=float((g["hazard"][inside] == CRATER).mean()),
        share_steep=float((g["hazard"][inside] == STEEP).mean()),
        share_rocky=float((g["rocky"][inside] > 0).mean()),
        share_blocked=float(blocked_for_rover(g["hazard"], g["res"])[inside].mean()),
        way_known=way_through(g, known_only), way_all=way_through(g, g["hazard"]))


def save(g, path, extra=None):
    meta = dict(ground=g["ground"], crater_factor=g["crater_factor"], seed=g["seed"],
                params={k: v["value"] for k, v in PARAMS.items()},
                rock_law=ROCK_LAWS.get(g["ground"], ROCK_LAWS), rocky_share=g["share"], crater_law=CRATER_LAW,
                codes=dict(free=FREE, rock=ROCK, crater=CRATER, steep_known=STEEP, caution=CAUTION, outside=OUTSIDE),
                summary=summary(g), limitations=LIMITATIONS, **(extra or {}))
    ro, cr = g["rocks"], g["craters"]
    out = g["hazard"] == OUTSIDE

    def trim(z):
        # heights to the nearest mm, nothing stored outside the strip
        return np.where(out, 0.0, np.round(z, 3)).astype(np.float32)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, meta=json.dumps(meta), x0=g["x0"], y0=g["y0"], res=g["res"], route=g["route"],
        rocky=trim(g["rocky"]), areas=g["areas"],
        hazard=g["hazard"], known=g["known"] & ~out, base=trim(g["base"]), relief=trim(g["relief"]),
        rocks=np.stack([ro["x"], ro["y"], ro["D"], ro["h"]], axis=1),
        craters=np.stack([cr["x"], cr["y"], cr["D"], cr["depth"], cr["wall"]], axis=1))
    return meta


def base_from_dem(crs):
    """Ground shape between the generated craters: the 5 m elevation map, smoothly interpolated."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    from horizon_field import TILE

    def base(x0, y0, res, shape):
        out = np.full(shape, np.nan, dtype=np.float32)
        with rasterio.open(TILE) as s:
            reproject(rasterio.band(s, 1), out, src_nodata=s.nodata, dst_nodata=np.nan,
                      dst_transform=from_origin(x0 - res / 2, y0 + res / 2, res, res),
                      dst_crs=crs, resampling=Resampling.cubic_spline)
        return out
    return base


def planner_route(hour=360.0, target=None, kappa=1.0, rate="2023"):
    """Outbound route of the coupling-aware planner; by default a middle-length one."""
    import rasterio
    import montecarlo as mc
    from horizon_field import WIDE
    from planner import Planner, outbound_path

    inp = mc.load_inputs()
    terr = inp["terr"]
    pl = Planner("aware", terr, inp["H"], inp["q"], kappa, rate)
    dep = pl.departure(hour)
    w = terr["passable"].shape[1]

    def points(t):
        rc = np.array([divmod(i, w) for i in outbound_path(dep, t)])
        return np.stack([terr["xs"][rc[:, 1]], terr["ys"][rc[:, 0]]], axis=1)

    if target is None:
        cand = np.flatnonzero(terr["passable"].ravel() & ~dep["lit"].ravel() & pl.accepts(dep))
        if cand.size == 0:
            raise SystemExit(f"no shadow target within budget at t = {hour:.0f} h, try another --hour")
        pick = np.random.default_rng([mc.SEED, int(hour)]).choice(cand, min(60, cand.size), replace=False)
        pick = sorted((route_length(points(t)), int(t)) for t in pick)
        target = pick[len(pick) // 2][1]
    with rasterio.open(WIDE) as s:
        crs = s.crs
    info = dict(hour=float(hour), target=int(target), kappa=kappa, rate=rate, planner="aware")
    return points(target), base_from_dem(crs), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", type=float, default=360.0)
    ap.add_argument("--target", type=int, help="planner cell number; default is a middle-length route")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    route, base_fn, info = planner_route(a.hour, a.target)
    print(f"\nroute: t = {info['hour']:.0f} h, target cell {info['target']}, "
          f"{route_length(route) / 1000:.2f} km out, {len(route)} planner cells")
    print(f"rock limit {p('rock_limit') * 100:.0f} cm, crater wall limit {p('slope_limit'):.0f} deg, "
          f"strip {2 * p('strip_half'):.0f} m wide at {p('res')} m\n")
    print(f"  {'ground':<9s} {'craters':>7s} {'tall rocks':>11s} {'per cell':>9s} {'rock hits':>10s} "
          f"{'crater hits':>12s} {'small rocks':>12s} {'rock':>6s} {'caution':>8s} {'crater':>7s} "
          f"{'steep':>6s} {'no-go':>6s} {'way through':>12s}")
    s = None
    cases = [(k, f, None) for k in ROCK_LAWS for f in (1.0, 2.0)] + [("patchy", 1.0, q) for q in (0.1, 0.2, 0.3)]
    for ground, factor, share in cases:
        t0 = time.time()
        g = build(route, ground, factor, a.seed, base_fn, share)
        name = ground if share is None else f"{ground}{100 * share:.0f}"
        path = f"results/ground/{name}_c{factor:.0f}_s{a.seed}.npz"
        s = save(g, path, dict(route_info=info))["summary"]
        print(f"  {name:<9s} {factor:6.0f}x {s['rocks_tall']:11d} {s['rocks_tall_per_cell']:9.1f} "
              f"{s['rock_hits_per_km']:7.1f}/km {s['crater_hits_per_km']:9.1f}/km "
              f"{s['small_per_km']:9.0f}/km "
              f"{s['share_rock']:6.1%} {s['share_caution']:8.1%} {s['share_crater']:7.2%} "
              f"{s['share_steep']:6.1%} "
              f"{s['share_blocked']:6.1%} {'yes' if s['way_all'] else 'NO':>12s}"
              f"   {time.time() - t0:.0f} s", flush=True)
    print(f"\n  way through using only the known steep ground: {'yes' if s['way_known'] else 'NO'}")
    print("  hits   : obstacles the rover would touch if it drove the planned line without looking")
    print(f"  small  : rocks up to {p('rock_limit') * 100:.0f} cm tall that pass under the rover on that line (caution)")
    print("  no-go  : share of the strip where the rover's centre may not go")
    print("  saved in results/ground/\n")


if __name__ == "__main__":
    main()