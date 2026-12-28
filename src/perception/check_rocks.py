# shows which rocks the trained detector misses, and where its false alarms are

import argparse
import csv
import os
from collections import defaultdict
import numpy as np
import cv2
import torch

from prepare_rocks import OUT, W, H, GROUPS
from rock_net import NETS
from rock_data import add_boxes, load_rows, read_image
from train_rocks import load_model, score, split

STATES = ("sun", "headlights", "dark")
SUN_NAME = {"30": "30 deg", "350": "350 deg", "270": "270 deg", "180": "180 deg"}


def load_sizes():
    with open(os.path.join(OUT, "rocks.csv")) as f:
        return {(r["terrain"], r["pos"], int(r["rock"])): r for r in csv.DictReader(f)}


def inside(box, others):
    """Share of this box that lies on each of the others."""
    if not len(others):
        return np.zeros(0)
    lo, hi = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    return np.prod(np.clip(hi - lo, 0, None), axis=1) / max(np.prod(box[2:] - box[:2]), 1e-6)


def rock_areas(rows):
    # the part of the picture where rocks are ever placed, for each camera position
    pts = defaultdict(list)
    for r in rows:
        if r["cam"] == "L":
            for b in r["all"]:
                pts[r["pos"]] += [b[[0, 1]], b[[2, 1]], b[[2, 3]], b[[0, 3]]]
    return {k: cv2.convexHull(np.array(v, np.float32)) for k, v in pts.items()}


def collect(res, sizes, areas, limit):
    rocks, false = [], []
    for q in res:
        r, sure = q["row"], q["scores"] >= limit
        boxes = q["boxes"][sure]
        part = np.zeros(len(r["all"]), bool)
        for b in boxes:
            part |= inside(b, r["all"]) >= 0.6
        for i, box in enumerate(r["all"]):
            s = sizes[(r["terrain"], r["pos"], i)]
            if abs(float(s["x0"]) - box[0]) > 0.2 or abs(float(s["y0"]) - box[1]) > 0.2:
                raise SystemExit("rocks.csv does not match the labels, run prepare_rocks.py again")
            f = q["found"][i]
            how = "found" if f >= limit else "part" if part[i] else "unsure" if f > 0 else "missed"
            rocks.append(dict(state=r["state"], sun=r["sun"], light=r["light"], terrain=r["terrain"], pos=r["pos"],
                              rock=i, how=how, box=box, name=r["name"], row=r, exp=r["exposure_ms"],
                              px=box[3] - box[1], height=float(s["height_m"]), dist=float(s["distance_m"]),
                              edge=box[0] < 8 or box[1] < 8 or box[2] > W - 8 or box[3] > H - 8))
        for b, sc in zip(boxes, q["scores"][sure]):
            if sc not in q["false"]:
                continue
            on = inside(b, r["all"])
            mid = (float(b[0] + b[2]) / 2, float(b[1] + b[3]) / 2)
            where = ("second box on a real rock" if on.max(initial=0) >= 0.5 else
                     "outside the rock area" if cv2.pointPolygonTest(areas[r["pos"]], mid, True) < -20 else
                     "bare ground")
            false.append(dict(state=r["state"], terrain=r["terrain"], where=where, box=b, score=sc, row=r))
    return rocks, false


def line(name, part, width=26):
    if not part:
        return
    n = len(part)
    c = lambda *k: sum(q["how"] in k for q in part) / n
    ids = len({(q["terrain"], q["pos"], q["rock"]) for q in part})
    print(f"  {name:<{width}s} {n:6d} {ids:7d} {c('found'):8.1%} {c('part'):8.1%} {c('unsure'):8.1%} {c('missed'):8.1%}")


def head(text, width=26):
    print("\n" + text)
    print(f"  {'':<{width}s} {'cases':>6s} {'rocks':>7s} {'found':>8s} {'partly':>8s} {'unsure':>8s} {'nothing':>8s}")


def crops(items, path, title, cols=6, size=230):
    tiles = []
    for q in items[:cols * 4]:
        im = cv2.cvtColor(read_image(q["row"]), cv2.COLOR_GRAY2BGR)
        x0, y0, x1, y1 = q["box"]
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(70, 1.1 * max(x1 - x0, y1 - y0))
        cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), (40, 40, 230), max(2, int(half / 50)))
        s = size / (2 * half)
        t = cv2.warpAffine(im, np.array([[s, 0, size / 2 - cx * s], [0, s, size / 2 - cy * s]]), (size, size),
                           flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        for k, text in enumerate(title(q)):
            cv2.putText(t, text, (6, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, text, (6, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    os.makedirs("figures", exist_ok=True)
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="pilot", choices=["pilot", *GROUPS])
    ap.add_argument("--net", default="heavy", choices=NETS)
    ap.add_argument("--limit", type=float, default=0.4)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"

    rows = add_boxes(load_rows())
    sizes, areas = load_sizes(), rock_areas(rows)
    net = load_model(a.group, a.net, dev)
    end = "" if a.net == "heavy" else f"_{a.net}"
    _, best, empty = split(rows, a.group)
    check = {r["group"] for r in best}
    every = [r for r in rows if r["test"] and r["group"] in check]
    res_all, _ = score(net, every, dev)
    res = [q for q in res_all if q["row"]["best_exposure"]]
    rocks, false = collect(res, sizes, areas, a.limit)
    rocks_all, _ = collect(res_all, sizes, areas, a.limit)
    none, _ = score(net, empty, dev)
    _, false6 = collect(none, sizes, areas, a.limit)

    print(f"\nmodel {a.group}, score limit {a.limit}")
    print("  cases: a rock in one photo.  rocks: different rock views behind them")
    print("  partly: a box sits on the rock but is the wrong size.  unsure: right place, score too low")

    head("BY LIGHT")
    for s in STATES:
        line(s, [q for q in rocks if q["state"] == s])
    head("SUNLIGHT, BY SUN DIRECTION AND HEADLIGHTS")
    for sun in ("30", "350", "270", "180"):
        for light in ("off", "on"):
            line(f"sun {SUN_NAME[sun]}, lights {light}", [q for q in rocks if q["sun"] == sun and q["light"] == light])
    head("BY REAL ROCK HEIGHT")
    bins = ((0, .05), (.05, .10), (.10, .13), (.13, .15), (.15, 9))
    for s in STATES:
        for lo, hi in bins:
            line(f"{s}, " + (f"{lo * 100:.0f}-{hi * 100:.0f} cm" if hi < 9 else "15 cm and taller"),
                 [q for q in rocks if q["state"] == s and lo <= q["height"] < hi])
    head("BY SIZE IN THE PHOTO (pixels high)")
    for s in STATES:
        for lo, hi in ((0, 20), (20, 30), (30, 50), (50, 100), (100, 2000)):
            line(f"{s}, " + (f"{lo}-{hi} px" if hi < 2000 else "over 100 px"),
                 [q for q in rocks if q["state"] == s and lo <= q["px"] < hi])
    head("BY DISTANCE")
    for s in STATES:
        for lo, hi in ((0, 3), (3, 4), (4, 5), (5, 6), (6, 20)):
            line(f"{s}, " + (f"{lo}-{hi} m" if hi < 20 else "over 6 m"),
                 [q for q in rocks if q["state"] == s and lo <= q["dist"] < hi])
    head("AT THE EDGE OF THE PHOTO")
    for s in STATES:
        line(f"{s}, at the edge", [q for q in rocks if q["state"] == s and q["edge"]])
    head("BY EXPOSURE TIME")
    for s in STATES:
        for e in sorted({q["exp"] for q in rocks_all if q["state"] == s}):
            line(f"{s}, {e} ms", [q for q in rocks_all if q["state"] == s and q["exp"] == e])
    head("BY TERRAIN")
    for s in STATES:
        for t in sorted({q["terrain"] for q in rocks}):
            line(f"{s}, terrain {int(t)}", [q for q in rocks if q["state"] == s and q["terrain"] == t])

    print("\nFALSE ALARMS")
    places = ("second box on a real rock", "bare ground", "outside the rock area")
    print(f"  {'':<26s} {'photos':>7s} " + " ".join(f"{w:>26s}" for w in places))
    for s in STATES:
        n = sum(q["row"]["state"] == s for q in res)
        print(f"  {s:<26s} {n:7d} " + " ".join(f"{sum(f['state'] == s and f['where'] == w for f in false):26d}" for w in places))
    print(f"  {'terrain 6 (no rocks)':<26s} {len(none):7d} " + " ".join(f"{sum(f['where'] == w for f in false6):26d}" for w in places))
    print()

    bad = sorted((q for q in rocks if q["how"] != "found" and q["state"] != "dark"), key=lambda q: -q["height"])
    pick, seen = [], set()
    for q in bad:                               # the tallest ones, each rock shown once per light
        k = (q["terrain"], q["pos"], q["rock"], q["state"])
        if k not in seen:
            seen.add(k)
            pick.append(q)
    crops(pick, f"figures/rocks_missed{end}.png", lambda q: (
        f"T{int(q['terrain'])}{q['pos']} {q['height'] * 100:.0f} cm, {q['dist']:.1f} m",
        f"{q['state']} {q['sun'] if q['state'] == 'sun' else ''} {q['how']}"))
    crops(sorted(false + false6, key=lambda f: -f["score"]), f"figures/rocks_false{end}.png", lambda f: (
        f"T{int(f['terrain'])} {f['state']} {f['score']:.2f}", f["where"]))
    print()


if __name__ == "__main__":
    main()