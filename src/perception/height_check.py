# second look with two cameras: how high does it stand? sorts what the rover sees into blocked, caution and free

import argparse
import csv
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import rasterio
from scipy import ndimage

from extract_binned import (BASELINE_MM, CX, CY, FOLDERS, FX, GT_ROOT, POLAR, build_maps, phase_angle, photos, read,
                            read_calibration, to8)
from prepare_rocks import GROUPS, H, W
from prepare_rocks import read_calibration as left_calibration, to_rectified
from rock_data import add_boxes, load_rows
from check_rocks import load_sizes, rock_areas
from train_rocks import model_path, score, split

SCALE = 0.5                  # stereo runs at half size, as in Phase 1
DISPARITIES = 160            # sees from about 1.9 m outwards
FAR = 9.0                    # m
HIGHEST = 1.0                # m, matches higher up are the black sky; a big boulder is still seen by its sides
CELL = 0.05                  # m, size of one map square
NX, NY = 180, 190            # 9 m wide, 9.5 m ahead
WINDOW = 1.2                 # m, wider than any rock here, used to find the ground under and around things
ROCK_LIMIT = 0.15            # m, tallest thing the rover must handle (src/hazards/ground.py)
SLOPES, SLOPE_BASE = (10.0, 15.0, 20.0), 0.5        # deg; VIPER was required to climb 15; read over one wheel diameter
TEXTURE, BRIGHT = 3.0, (5.0, 252.0)       # stereo is trusted only where the ground has detail and is not black or white
MARGIN_SHARE = 90            # the safety margin covers this share of the height errors, in percent
MIN_CELLS, MIN_POINTS = 3, 25
SEEN = 0.3                   # share of a box that needs a measured height
TRIES = (0.06, 0.08, 0.10, 0.12, 0.15)
LOW = 0.06                   # m, anything standing this high without a box is "caution"
RINGS = np.arange(2.0, 9.01, 1.0)         # m along the ground
LIGHTS = {"sunlit": "Sun behind or side", "low_sun": "facing the Sun", "headlights": "headlights", "dark": "dark"}

U, V = np.meshgrid(np.arange(int(W * SCALE)) / SCALE + 0.5, np.arange(int(H * SCALE)) / SCALE + 0.5)
RAYS = np.stack([(U - CX) / FX, (V - CY) / FX, np.ones_like(U)]).astype(np.float32)


def light_of(r):
    """The same four kinds of light as in Phase 1. Facing the Sun depends on where the camera stands."""
    if r["state"] != "sun":
        return r["state"]
    return "low_sun" if phase_angle("Pos" + r["pos"], "Sun_" + r["sun"]) >= 170 else "sunlit"


def matcher():
    # faster and calmer than the Phase 1 settings, which stay as they are for the coverage numbers
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=DISPARITIES, blockSize=7, P1=392, P2=1568,
                                 uniquenessRatio=10, speckleWindowSize=300, speckleRange=2, disp12MaxDiff=1,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def trusted(im):
    """Where one camera sees enough detail for two cameras to agree on."""
    f = im.astype(np.float32)
    mean = cv2.blur(f, (11, 11))
    detail = np.sqrt(np.maximum(cv2.blur(f * f, (11, 11)) - mean * mean, 0))
    return (detail >= TEXTURE) & (mean >= BRIGHT[0]) & (mean <= BRIGHT[1])


def stereo_points(left, right, maps):
    """Points in metres seen by the left camera, one for each half-size pixel."""
    l8, r8 = to8(left), to8(right)
    if l8 is None or r8 is None:
        return np.full(RAYS.shape, np.nan, np.float32)
    small = lambda im, x, y: cv2.resize(cv2.remap(im, x, y, cv2.INTER_LINEAR), None, fx=SCALE, fy=SCALE,
                                        interpolation=cv2.INTER_AREA)
    left_small = small(l8, *maps[:2])
    # extra columns on the left, because the matcher never fills the first ones
    wide = lambda im: cv2.copyMakeBorder(im, 0, 0, DISPARITIES, 0, cv2.BORDER_CONSTANT)
    d = matcher().compute(wide(left_small), wide(small(r8, *maps[2:])))[:, DISPARITIES:].astype(np.float32) / 16 / SCALE
    d[~trusted(left_small) | (np.arange(d.shape[1]) < d * SCALE)] = -1
    z = np.where(d > 1, FX * BASELINE_MM / 1000 / np.maximum(d, 1), np.nan)
    z[z > FAR] = np.nan
    return RAYS * z


def camera_frame(xyz):
    """Tilt and height of the camera. A rover knows its tilt from its own sensors, here it comes from the laser."""
    P = xyz.reshape(3, -1).T
    P = P[np.isfinite(P).all(axis=1) & (P[:, 2] < 7)]
    P = P[np.random.default_rng(0).choice(len(P), min(20000, len(P)), replace=False)]
    rng, best = np.random.default_rng(1), (0, None)
    for _ in range(400):
        a = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(a[1] - a[0], a[2] - a[0])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        n = n if n[1] < 0 else -n                     # image y points down, so up is negative
        good = np.abs((P - a[0]) @ n) < 0.03
        if n[1] < -0.5 and good.sum() > best[0]:
            best = (good.sum(), good)
    Q = P[best[1]]
    mid = Q.mean(axis=0)
    n = np.linalg.svd(Q - mid, full_matrices=False)[2][2]
    up = n if n[1] < 0 else -n
    ahead = np.array([0, 0, 1.0]) - up[2] * up
    ahead /= np.linalg.norm(ahead)
    return np.stack([np.cross(ahead, up), ahead, up]).astype(np.float32), float(-mid @ up)


def to_ground(xyz, frame):
    """Camera points turned into right, ahead and up, in metres."""
    turn, high = frame
    p = np.tensordot(turn, xyz, 1)
    p[2] += high
    return p


def cells_of(p):
    i, j = np.floor(p[1] / CELL), np.floor(p[0] / CELL) + NX // 2
    ok = np.isfinite(p[2]) & (i >= 0) & (i < NY) & (j >= 0) & (j < NX) & (np.abs(p[2]) < HIGHEST)
    return np.where(ok, i * NX + j, -1).astype(np.int64)


def height_map(p):
    """Map squares: top of what stands there, the ground below it, and how many points were seen."""
    cell = cells_of(p).ravel()
    keep = cell >= 0
    # square number and height (mm) packed into one whole number, which sorts much faster
    key = (cell[keep].astype(np.int32) << 11) | np.round((p[2].ravel()[keep] + HIGHEST) * 1000).astype(np.int32)
    key.sort()
    n = np.bincount(key >> 11, minlength=NX * NY)
    h = (key & 2047) / 1000 - HIGHEST
    start = np.cumsum(n) - n
    use = np.flatnonzero(n >= 4)
    low, top = np.full(NX * NY, np.nan), np.full(NX * NY, np.nan)
    low[use] = h[start[use] + (n[use] * 0.2).astype(int)]
    top[use] = h[start[use] + (n[use] * 0.9).astype(int)]
    low, top = low.reshape(NY, NX), top.reshape(NY, NX)

    # ground: the surface left after removing everything narrower than the window
    size = int(round(WINDOW / CELL)) | 1
    disc = np.hypot(*np.mgrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1]) <= size / 2
    disc = disc.astype(np.uint8)
    hole = np.isnan(low)
    calm = cv2.medianBlur(np.where(hole, 9, low).astype(np.float32), 3)
    calm[hole] = 9
    under = cv2.erode(calm, disc, borderValue=9)
    under[under > 5] = -9
    ground = cv2.dilate(under, disc, borderValue=-9)
    ground = np.where(hole | (ground < -5), np.nan, ground)
    return top, ground, n.reshape(NY, NX)


def pixel_heights(p, ground):
    cell = cells_of(p)
    g = np.append(ground.ravel(), np.nan)
    return p[2] - g[cell], cell


def standing(top, ground, limit):
    """Groups of map squares that stand at least this high above the ground around them."""
    with np.errstate(invalid="ignore"):
        lab, n = ndimage.label(top - ground >= limit, np.ones((3, 3)))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    lab[size[lab] < MIN_CELLS] = 0
    return lab


def steep(ground):
    """Map squares where the ground itself is too steep, such as a crater wall."""
    k = int(round(SLOPE_BASE / CELL / 2))
    g = np.pad(ground, k, constant_values=np.nan)
    dx = (g[k:-k, 2 * k:] - g[k:-k, :-2 * k]) / (2 * k * CELL)
    dy = (g[2 * k:, k:-k] - g[:-2 * k, k:-k]) / (2 * k * CELL)
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def box_pixels(b):
    x0, y0 = np.floor(np.maximum(b[:2], 0) * SCALE).astype(int)
    x1, y1 = np.ceil(b[2:] * SCALE).astype(int)
    return slice(y0, max(y1, y0 + 1)), slice(x0, max(x1, x0 + 1))


def box_height(high, b):
    """How high the thing in this box stands, or nothing if too little of it could be measured."""
    part = high[box_pixels(b)].astype(np.float32)
    ok = np.isfinite(part)
    if not part.size or ok.mean() < SEEN or ok.sum() < MIN_POINTS:
        return np.nan
    return float(np.percentile(part[ok], 95))


def prepare(folder, rows, areas):
    """Everything about one terrain that does not change from photo to photo."""
    t = folder[7:9]
    cal = os.path.join(POLAR, folder, "stereo.calibration")
    maps, left = build_maps(read_calibration(cal)), left_calibration(cal)
    pairs = {(p["folder"][3], p["folder"].split("_")[2][1:], p["cond"].replace("Sun_", "").replace("NoSun", "no"),
              p["exp"]): p for p in photos(folder)}
    places = {}
    for pos in sorted({r["pos"] for r in rows if r["terrain"] == t}):
        with rasterio.open(os.path.join(GT_ROOT, folder[:9], f"Pos{pos}_org-XYZ.tif")) as s:
            xyz = s.read((1, 2, 3)).astype(np.float32) / 1000
        xyz[:, ~(np.isfinite(xyz).all(axis=0) & (xyz[2] > 0.5) & (xyz[2] < FAR))] = np.nan
        frame = camera_frame(xyz)
        p = to_ground(xyz, frame)
        top, ground, _ = height_map(p)
        hull = to_rectified(np.c_[areas[pos][:, 0], areas[pos][:, 0]].astype(float), *left)[:, :2]
        inside = np.zeros((int(H * SCALE), int(W * SCALE)), np.uint8)
        cv2.fillPoly(inside, [np.round(hull * SCALE).astype(np.int32)], 1)
        small = p[:, ::2, ::2]
        cell = cells_of(small)
        area = np.bincount(np.append(cell[(cell >= 0) & (inside > 0)], 0), minlength=NX * NY) > 0
        places[pos] = dict(frame=frame, top=top, ground=ground, area=area.reshape(NY, NX), slope=steep(ground),
                           inside=inside > 0, laser=pixel_heights(small, ground)[0].astype(np.float32),
                           away=np.hypot(small[0], small[1]).astype(np.float32))
    return dict(maps=maps, left=left, pairs=pairs, places=places)


def look(r, world):
    """Stereo for one photo: heights for every pixel and for the map."""
    pair = world["pairs"][(r["pos"], r["folder_light"], r["sun"], r["exposure_ms"])]
    place = world["places"][r["pos"]]
    p = to_ground(stereo_points(read(pair["left"]), read(pair["right"]), world["maps"]), place["frame"])
    top, ground, n = height_map(p)
    high, cell = pixel_heights(p, ground)
    boxes = to_rectified(r["all"], *world["left"]) if len(r["all"]) else np.zeros((0, 4))
    # small number types, because all photos are kept in memory
    cell = np.where(cell < 0, NX * NY, cell).astype(np.uint16)
    return dict(row=r, top=top, ground=ground, high=high.astype(np.float16), cell=cell, slope=steep(ground),
                rocks=boxes, rock_high=np.array([box_height(high, b) for b in boxes]))


def detect(group, rows, limits):
    """Boxes of the 8-bit detector that never saw this group."""
    from export_rocks import Runner
    net = Runner(model_path(group, "mobile").replace(".pt", "_8bit.onnx"))
    out = []
    for q in score(net, rows, "cpu")[0]:
        sure = q["scores"] >= limits[group][q["row"]["state"]]
        out.append(q["boxes"][sure])
    return out


def touches(b, rocks):
    """Share of each rock that this box covers, and share of the box that lies on each rock."""
    if not len(rocks):
        return np.zeros(0), np.zeros(0)
    lo, hi = np.maximum(b[:2], rocks[:, :2]), np.minimum(b[2:], rocks[:, 2:])
    a = np.prod(np.clip(hi - lo, 0, None), axis=1)
    return a / np.prod(rocks[:, 2:] - rocks[:, :2], axis=1), a / max(np.prod(b[2:] - b[:2]), 1e-6)


def sort_out(v, boxes, place, limit):
    """What the rover would do with this photo, and whether the laser agrees."""
    rocks = v["rocks"]
    lab = standing(v["top"], v["ground"], limit)
    flag = np.append(lab.ravel(), 0)[v["cell"]] * (v["high"] >= limit * 0.6)
    boxed, tall_box = np.zeros(len(rocks), bool), np.zeros(len(rocks), bool)
    cover = [np.zeros(tuple(s.stop - s.start for s in box_pixels(b)), bool) for b in rocks]
    count = dict(caution=0, box_blocked=0, ground=0, ground_blocked=0, unknown=0, ground_away=[])
    for b in boxes:
        h = box_height(v["high"], b)
        on, mine = touches(b, rocks)
        count["box_blocked" if h >= limit else "caution"] += 1
        count["unknown"] += np.isnan(h)
        if not (mine >= 0.5).any() and not (on >= 0.5).any():
            count["ground"] += 1
            count["ground_blocked"] += h >= limit
            part = place["away"][box_pixels(b)]
            count["ground_away"].append(float(np.nanmedian(part)) if np.isfinite(part).any() else np.nan)
        for i in np.flatnonzero(mine >= 0.5):
            (ry, rx), (by, bx) = box_pixels(rocks[i]), box_pixels(b)
            cover[i][max(by.start - ry.start, 0):max(by.stop - ry.start, 0),
                     max(bx.start - rx.start, 0):max(bx.stop - rx.start, 0)] = True
            tall_box[i] |= h >= limit
        both = (on >= 0.5) & (mine >= 0.3)
        boxed |= both
        tall_box |= both & (h >= limit)
    boxed |= np.array([c.mean() >= 0.5 for c in cover], bool)
    seen_tall = np.zeros(len(rocks), bool)
    for i, b in enumerate(rocks):
        part = flag[box_pixels(b)]
        ok = np.isfinite(v["high"][box_pixels(b)])
        seen_tall[i] = (part > 0).sum() >= max(MIN_POINTS, 0.1 * ok.sum())

    # tall things on the test ground: does the laser see something standing in the same part of the photo?
    false = []
    for k in np.unique(flag[place["inside"] & (flag > 0)]):
        here = flag == k
        real = place["laser"][here & place["inside"]]
        real = real[np.isfinite(real)]
        if real.size >= 0.5 * here.sum():
            if np.percentile(real, 90) < limit / 2:
                false.append(float(np.nanmedian(place["away"][here])))
    return dict(boxed=boxed, blocked=(boxed & tall_box) | seen_tall, by_height=seen_tall, false=false,
                false_tall=len(false), **count)


def margin_for(views, sizes, group):
    """How much too low stereo can read a rock, from the terrains that are not being tested."""
    gap = []
    for v in views:
        r = v["row"]
        if r["group"] in (group, "none") or r["state"] == "dark":
            continue
        for i, h in enumerate(v["rock_high"]):
            true = sizes[r["terrain"], r["pos"], i]
            if true >= 0.05 and np.isfinite(h):
                gap.append(true - h)
    return float(max(np.percentile(gap, MARGIN_SHARE), 0)) if gap else 0.05


def picture(items, path):
    tiles = []
    for v, boxes, place, limit in items:
        r = v["row"]
        im = to8(read(v["world"]["pairs"][(r["pos"], r["folder_light"], r["sun"], r["exposure_ms"])]["left"]))
        im = cv2.remap(im, *v["world"]["maps"][:2], cv2.INTER_LINEAR)
        im = cv2.cvtColor(cv2.resize(im, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        tone = np.clip(np.nan_to_num(v["high"].astype(np.float32)) / 0.25, 0, 1)
        hue = cv2.applyColorMap(np.uint8(tone * 255), cv2.COLORMAP_TURBO)
        hue[~np.isfinite(v["high"])] = 40
        flag = np.append(standing(v["top"], v["ground"], limit).ravel(), 0)[v["cell"]] > 0
        flag &= v["high"] >= limit * 0.6
        blind = ~np.isfinite(v["high"]) & place["inside"]
        im[blind] = (0.6 * im[blind] + np.array([80, 20, 55])).astype(np.uint8)
        im[flag] = (0.45 * im[flag] + 0.55 * np.array([40, 40, 230])).astype(np.uint8)
        for b in boxes:
            h = box_height(v["high"], b)
            c = (40, 40, 230) if h >= limit else (0, 200, 255)
            q = np.round(b * SCALE).astype(int)
            cv2.rectangle(im, (int(q[0]), int(q[1])), (int(q[2]), int(q[3])), c, 2)
            cv2.putText(im, "?" if np.isnan(h) else f"{h * 100:.0f}", (int(q[0]), int(q[1]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        light = dict(sun=f"Sun {r['sun']}", headlights="headlights", dark="dark")[r["state"]]
        cv2.putText(im, f"Terrain {int(r['terrain'])}{r['pos']}, {light}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(np.hstack([im, hue]))
    os.makedirs("figures", exist_ok=True)
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - len(tiles) % 2, 2)]
    cv2.imwrite(path, cv2.resize(np.vstack(rows), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    print(f"\n  wrote {path}")
    print("  left: red = blocked, yellow = caution, number = height in cm, ? = not measured, purple = blind.  "
          "right: height, 0 to 25 cm")


def share(a, b):
    return f"{a:4d} of {b:<4d} {a / b:6.1%}" if b else "       -"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobile, 8-bit", help="whose score limits to take from rock_model.json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    with open("results/rock_model.json") as f:
        limits = json.load(f)["models"][a.model]["limits"]

    rows = add_boxes(load_rows())
    areas = rock_areas(rows)
    sizes = {k: float(v["height_m"]) for k, v in load_sizes().items()}
    test = [r for r in rows if r["test"] and r["best_exposure"]]

    views, worlds = [], {}
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        for folder in FOLDERS:
            t = folder[7:9]
            mine = [r for r in test if r["terrain"] == t]
            if not mine or not os.path.isdir(os.path.join(POLAR, folder)):
                continue
            worlds[t] = prepare(folder, mine, areas)
            got = list(pool.map(lambda r: look(r, worlds[t]), mine))
            for v in got:
                v["world"] = worlds[t]
            views += got
            print(f"  terrain {int(t):2d}: heights for {len(got)} photos", flush=True)
    by_name = {v["row"]["name"]: v for v in views}

    print("\nHOW GOOD ARE THE HEIGHTS, against NASA's laser")
    print(f"  {'':<22s}{'rocks measured':>22s}{'typical error':>15s}{'9 of 10 within':>16s}{'reads low by':>14s}"
          f"{'ground measured':>18s}")
    quality = {}
    for kind, name in LIGHTS.items():
        pick = lambda r: light_of(r) == kind
        pairs = [(sizes[v["row"]["terrain"], v["row"]["pos"], i], h) for v in views if pick(v["row"])
                 for i, h in enumerate(v["rock_high"])]
        x = np.array([p for p in pairs if np.isfinite(p[0])], float).reshape(-1, 2)
        ok = np.isfinite(x[:, 1])
        e = x[ok, 0] - x[ok, 1]
        ground = float(np.mean([np.isfinite(v["high"][v["world"]["places"][v["row"]["pos"]]["inside"]]).mean()
                                for v in views if pick(v["row"])]))
        quality[name] = dict(measured=int(ok.sum()), rocks=len(x), ground=ground)
        text = f"{'-':>15s}{'-':>16s}{'-':>14s}"
        if ok.any():
            q = dict(median_error_m=float(np.median(np.abs(e))), p90_error_m=float(np.percentile(np.abs(e), 90)),
                     median_low_m=float(np.median(e)))
            quality[name].update(q)
            text = (f"{q['median_error_m'] * 100:12.1f} cm{q['p90_error_m'] * 100:13.1f} cm"
                    f"{q['median_low_m'] * 100:11.1f} cm")
        print(f"  {name:<22s}{share(int(ok.sum()), len(x)):>22s}{text}{ground:18.0%}")

    block = {g: max(ROCK_LIMIT - margin_for(views, sizes, g), 0.05) for g in GROUPS}
    print("\n  a thing counts as blocked from this height, with the safety margin taken from the other groups:")
    print("   " + "   ".join(f"{g}: {h * 100:.1f} cm" for g, h in block.items()))

    lines, photo_lines, shown = [], [], {}
    rings = defaultdict(lambda: {k: np.zeros(len(RINGS) - 1) for k in ("ground_m2", "seen_m2", "false_boxes",
                                                                       "false_blocked", "false_low")})
    tries = {T: dict(rocks=0, tall=0, false=0, photos=0) for T in TRIES}
    for g in GROUPS:
        _, mine, empty = split(rows, g)
        found = detect(g, mine + empty, limits)
        for r, raw in zip(mine + empty, found):
            v = by_name[r["name"]]
            place = v["world"]["places"][r["pos"]]
            boxes = to_rectified(raw, *v["world"]["left"]) if len(raw) else np.zeros((0, 4))
            s = sort_out(v, boxes, place, block[g])
            low = sort_out(v, boxes, place, LOW)
            ring, count = rings[light_of(r)], lambda x: np.histogram(np.asarray(x, float), RINGS)[0]
            jj, ii = np.meshgrid((np.arange(NX) - NX // 2 + 0.5) * CELL, (np.arange(NY) + 0.5) * CELL)
            ring["ground_m2"] += count(np.hypot(ii, jj)[place["area"]]) * CELL ** 2
            ring["seen_m2"] += count(np.hypot(ii, jj)[place["area"] & np.isfinite(v["top"])]) * CELL ** 2
            ring["false_boxes"] += count(s["ground_away"])
            ring["false_blocked"] += count(s["false"])
            ring["false_low"] += count(low["false"])
            photo_lines.append(dict(group=g, terrain=r["terrain"], state=r["state"], sun=r["sun"], boxes=len(boxes),
                                    **{k: int(s[k]) for k in ("caution", "box_blocked", "unknown", "ground",
                                                             "ground_blocked", "false_tall")}))
            for i, b in enumerate(v["rocks"]):
                noticed = s["boxed"][i] or s["blocked"][i] or low["by_height"][i]
                level = ("missed" if not noticed else "blocked" if s["blocked"][i] else
                         "caution" if np.isfinite(v["rock_high"][i]) else "not measured")
                lines.append(dict(group=g, terrain=r["terrain"], pos=r["pos"], rock=i, state=r["state"], sun=r["sun"],
                                  light=light_of(r), lamps=r["light"],
                                  ground_m=round(float(np.nanmedian(place["away"][box_pixels(b)])), 3),
                                  laser_m=sizes[r["terrain"], r["pos"], i],
                                  stereo_m=round(float(v["rock_high"][i]), 4), box=int(s["boxed"][i]),
                                  blocked=int(s["blocked"][i]), stands=int(low["by_height"][i]),
                                  level=level))
            if r["state"] == "sun" and r["terrain"] != "06":
                for T in TRIES:
                    u = sort_out(v, boxes, place, T)
                    new = u["by_height"] & ~u["boxed"]
                    high = np.array([sizes[r["terrain"], r["pos"], i] >= ROCK_LIMIT for i in range(len(new))], bool)
                    tries[T]["rocks"] += int(new.sum())
                    tries[T]["tall"] += int((new & high).sum())
                    tries[T]["false"] += u["false_tall"]
                    tries[T]["photos"] += 1
            want = {("12", "C", "270"): 0, ("08", "A", "180"): 1, ("04", "B", "270"): 2, ("08", "A", "no"): 3,
                    ("12", "A", "30"): 4, ("06", "A", "30"): 5}.get((r["terrain"], r["pos"], r["sun"]))
            if want is not None and r["state"] != "dark" and want not in shown:
                shown[want] = (v, boxes, place, block[g])

    out = dict(limits=limits, block_from_m=block, height_quality=quality, tall={}, all={}, photos={})
    print("\nTALL ROCKS, 15 cm or more")
    print(f"  {'':<14s}{'detector alone':>22s}{'with the height check':>24s}{'marked as blocked':>22s}")
    for s in ("sun", "headlights", "dark"):
        x = [q for q in lines if q["state"] == s and q["laser_m"] >= ROCK_LIMIT]
        n = [sum(q["box"] for q in x), sum(q["box"] or q["blocked"] for q in x), sum(q["blocked"] for q in x)]
        out["tall"][s] = dict(cases=len(x), detector=n[0], both=n[1], blocked=n[2])
        print(f"  {s:<14s}{share(n[0], len(x)):>22s}{share(n[1], len(x)):>24s}{share(n[2], len(x)):>22s}")
    print("\nALL REAL ROCKS, noticed as blocked or caution")
    for s in ("sun", "headlights", "dark"):
        x = [q for q in lines if q["state"] == s]
        n = [sum(q["box"] for q in x), sum(q["box"] or q["blocked"] for q in x)]
        out["all"][s] = dict(cases=len(x), detector=n[0], both=n[1])
        print(f"  {s:<14s}{share(n[0], len(x)):>22s}{share(n[1], len(x)):>24s}")

    print(f"\nFINAL RULE: boxes, things over the blocked height, and anything standing {LOW * 100:.0f} cm or more")
    print(f"  {'':<22s}{'all rocks noticed':>22s}{'15 cm or more':>22s}{'of these: blocked':>19s}{'caution':>9s}"
          f"{'not measured':>14s}")
    out["final"] = {}
    for kind, name in LIGHTS.items():
        x = [q for q in lines if q["light"] == kind]
        tall = [q for q in x if q["laser_m"] >= ROCK_LIMIT]
        n = {k: sum(q["level"] == k for q in tall) for k in ("blocked", "caution", "not measured", "missed")}
        got = sum(q["level"] != "missed" for q in x)
        out["final"][kind] = dict(cases=len(x), noticed=got, tall_cases=len(tall), **n)
        print(f"  {name:<22s}{share(got, len(x)):>22s}{share(len(tall) - n['missed'], len(tall)):>22s}"
              f"{n['blocked']:19d}{n['caution']:9d}{n['not measured']:14d}")
    out["rings"] = dict(edges_m=RINGS.tolist(), **{k: {n: a.tolist() for n, a in v.items()} for k, v in rings.items()})

    print("\nFOR EACH PHOTO")
    print(f"  {'':<22s}{'boxes':>7s}{'caution':>9s}{'blocked':>9s}{'no height':>11s}{'boxes on ground':>17s}"
          f"{'of them blocked':>17s}{'false tall things':>19s}")
    for name, pick in (("sun", lambda p: p["state"] == "sun" and p["terrain"] != "06"),
                       ("headlights", lambda p: p["state"] == "headlights" and p["terrain"] != "06"),
                       ("dark", lambda p: p["state"] == "dark" and p["terrain"] != "06"),
                       ("terrain 6, sun", lambda p: p["state"] == "sun" and p["terrain"] == "06")):
        x = [p for p in photo_lines if pick(p)]
        if x:
            m = {k: float(np.mean([p[k] for p in x])) for k in ("boxes", "caution", "box_blocked", "unknown", "ground",
                                                                "ground_blocked", "false_tall")}
            out["photos"][name] = m
            print(f"  {name:<22s}{m['boxes']:7.1f}{m['caution']:9.1f}{m['box_blocked']:9.1f}{m['unknown']:11.1f}"
                  f"{m['ground']:17.2f}{m['ground_blocked']:17.2f}{m['false_tall']:19.2f}")

    print("\nTHINGS THAT STAND UP WITHOUT A BOX, sunlight, if we marked them from this height")
    print(f"  {'':<8s}{'missed rocks caught':>21s}{'of them 15 cm or more':>24s}{'false ones per photo':>23s}")
    for T, x in tries.items():
        print(f"  {T * 100:4.0f} cm {x['rocks']:21d}{x['tall']:24d}{x['false'] / max(x['photos'], 1):23.2f}")
    out["without_box"] = {f"{T:.2f}": x for T, x in tries.items()}

    print("\nSLOPE OF THE GROUND, against NASA's laser, sunlight and headlights")
    print(f"  {'':<14s}{'typical error':>14s}" + "".join(f"{f'over {L:.0f} deg found':>20s}{'flat called so':>16s}" for L in SLOPES))
    out["slope"] = {}
    for name, ts in (("terrain 11", ("11",)), ("terrain 12", ("12",)),
                     ("all others", tuple(t for t in worlds if t not in ("11", "12")))):
        pairs = []
        for v in views:
            r, place = v["row"], v["world"]["places"][v["row"]["pos"]]
            if r["terrain"] in ts and r["state"] != "dark":
                ok = place["area"] & np.isfinite(place["slope"]) & np.isfinite(v["slope"])
                pairs.append(np.c_[place["slope"][ok], v["slope"][ok]])
        if not pairs:
            continue
        x, text = np.concatenate(pairs), ""
        out["slope"][name] = dict(error_deg=float(np.median(np.abs(x[:, 0] - x[:, 1]))))
        for L in SLOPES:
            steeper, flat = x[:, 0] >= L, x[:, 0] < L - 5          # found: within 3 degrees of the limit
            hit, wrong = int((x[steeper, 1] >= L - 3).sum()), float((x[flat, 1] >= L).mean())
            out["slope"][name][f"{L:.0f}"] = dict(found=hit, squares=int(steeper.sum()), flat_wrong=wrong)
            text += f"{(f'{hit / steeper.sum():.0%} of {steeper.sum()}' if steeper.sum() >= 50 else 'too few'):>20s}{wrong:>16.1%}"
        print(f"  {name:<14s}{out['slope'][name]['error_deg']:10.1f} deg{text}")

    some = [r for r in test if r["state"] == "sun"][:6]
    ms = []
    for r in some:
        world = worlds[r["terrain"]]
        pair = world["pairs"][(r["pos"], r["folder_light"], r["sun"], r["exposure_ms"])]
        left, right = read(pair["left"]), read(pair["right"])
        t0 = time.perf_counter()
        p = stereo_points(left, right, world["maps"])
        t1 = time.perf_counter()
        height_map(to_ground(p, world["places"][r["pos"]]["frame"]))
        ms.append(((t1 - t0) * 1000, (time.perf_counter() - t1) * 1000))
    m = np.median(ms, axis=0)
    out["one_core_ms"] = dict(stereo=float(m[0]), map=float(m[1]))
    print(f"\n  time for one photo pair on one CPU core: stereo {m[0]:.0f} ms, height map {m[1]:.0f} ms")

    if shown:
        picture([shown[k] for k in sorted(shown)], "figures/height_check.png")
    with open("results/height_check.json", "w") as f:
        json.dump(out, f, indent=1)
    with open("results/height_rocks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lines[0].keys())
        w.writeheader()
        w.writerows(lines)
    print("  wrote results/height_check.json and results/height_rocks.csv\n")


if __name__ == "__main__":
    main()