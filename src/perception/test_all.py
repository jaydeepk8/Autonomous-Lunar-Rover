# joins the four groups into one final result

import argparse
import csv
import json
import logging
import os
import sys
import warnings
import numpy as np
import torch

from prepare_rocks import GROUPS
from rock_net import NETS, pad_photo
from rock_data import add_boxes, full_image, load_rows
from check_rocks import inside, load_sizes
from train_rocks import load_model, model_path, score, split

STATES = ("sun", "headlights", "dark")
STEPS = np.round(np.arange(0.20, 0.71, 0.01), 2)      # score limits to choose from
ALLOWED = 1.0                                         # false alarms on empty ground per photo
COVER = 0.5                                           # share of a rock that boxes must cover
DRAWS = 4000


def cover_score(box, boxes, scores):
    """Highest score limit at which the boxes lying on this rock cover half of it."""
    x0, y0, x1, y1 = box
    grid = np.zeros((40, 40), bool)
    sx, sy = 40 / max(x1 - x0, 1), 40 / max(y1 - y0, 1)
    for i in np.argsort(-scores):
        b = boxes[i]
        if inside(b, box[None])[0] < 0.5:
            continue
        a = [(b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy]
        a = np.clip(np.round(a), 0, 40).astype(int)
        grid[a[1]:a[3], a[0]:a[2]] = True
        if grid.mean() >= COVER:
            return float(scores[i])
    return 0.0


def read_out(res, group, sizes):
    """One entry per rock and one per photo, with nothing decided yet about the score limit."""
    rocks, photos = [], []
    for q in res:
        r = q["row"]
        for i, box in enumerate(r["all"]):
            s, found = sizes[(r["terrain"], r["pos"], i)], float(q["found"][i])
            rocks.append(dict(group=group, terrain=r["terrain"], pos=r["pos"], rock=i, state=r["state"],
                              sun=r["sun"], light=r["light"], person_sees=bool(q["seen"][i]),
                              height_m=float(s["height_m"]), distance_m=float(s["distance_m"]), found=found,
                              covered=max(found, cover_score(box, q["boxes"], q["scores"]))))
        extra = np.isin(q["scores"], q["false"])
        on_rock = np.array([inside(b, r["all"]).max(initial=0) >= 0.5 for b in q["boxes"]], bool)
        photos.append(dict(group=group, terrain=r["terrain"], state=r["state"],
                           ground=q["scores"][extra & ~on_rock], second=q["scores"][extra & on_rock]))
    return rocks, photos


def pick_limit(photos, state):
    """The lowest limit that keeps the false alarms within what we allow."""
    part = [p["ground"] for p in photos if p["state"] == state and p["terrain"] != "06"]
    ok = [t for t in STEPS if np.mean([(g >= t).sum() for g in part]) <= ALLOWED]
    return float(ok[0] if ok else STEPS[-1])


def choose(photos):
    """Limits for each group come only from the other three groups."""
    out = {}
    for g in GROUPS:
        others = [p for p in photos if p["group"] != g]
        out[g] = {s: pick_limit(others, s) for s in ("sun", "headlights")}
        out[g]["dark"] = out[g]["headlights"]
    return out


def hits(rocks, limits, state, key, only_seen=False):
    """Rocks found and rocks in total for each terrain."""
    t = {}
    for r in rocks:
        if r["state"] == state and (r["person_sees"] or not only_seen):
            a = t.setdefault(r["terrain"], [0, 0])
            a[0] += r[key] >= limits[r["group"]][state]
            a[1] += 1
    return t


def alarms(photos, limits, state, key, empty=False):
    t = {}
    for p in photos:
        if p["state"] == state and (p["terrain"] == "06") == empty:
            a = t.setdefault((p["group"], p["terrain"]), [0, 0])
            a[0] += int((p[key] >= limits[p["group"]][state]).sum())
            a[1] += 1
    return t


def rate(t):
    """Rate over all terrains, and its 95 % range when the terrains are drawn again and again."""
    a = np.array(list(t.values()), float)
    if not len(a):
        return None
    rng = np.random.default_rng(0)
    d = a[rng.integers(0, len(a), (DRAWS, len(a)))].sum(axis=1)
    lo, hi = np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5])
    return dict(value=float(a[:, 0].sum() / a[:, 1].sum()), low=float(lo), high=float(hi), n=int(a[:, 1].sum()))


def show(v, percent=True):
    if v is None:
        return "-"
    return (f"{v['value']:.1%} ({v['low']:.0%} to {v['high']:.0%})" if percent else
            f"{v['value']:.1f} ({v['low']:.1f} to {v['high']:.1f})")


def report(name, rocks, photos):
    limits = choose(photos)
    print(f"\n{name.upper()}")
    print("  score limits, chosen from the other three groups:")
    for g, v in limits.items():
        print(f"    tested on {g}:  sunlight {v['sun']:.2f}   headlights and dark {v['headlights']:.2f}")

    out = dict(limits=limits, states={}, groups={}, tall={})
    print(f"\n  {'':<11s}{'rocks a person sees':>22s}{'all real rocks':>22s}{'all, or covered':>22s}"
          f"{'alarms on ground':>20s}{'second boxes':>20s}")
    for s in STATES:
        v = dict(person=rate(hits(rocks, limits, s, "found", True)) if s != "dark" else None,
                 all=rate(hits(rocks, limits, s, "found")), covered=rate(hits(rocks, limits, s, "covered")),
                 ground=rate(alarms(photos, limits, s, "ground")), second=rate(alarms(photos, limits, s, "second")))
        out["states"][s] = v
        print(f"  {s:<11s}{show(v['person']):>22s}{show(v['all']):>22s}{show(v['covered']):>22s}"
              f"{show(v['ground'], False):>20s}{show(v['second'], False):>20s}")
    e = rate(alarms(photos, limits, "sun", "ground", empty=True))
    out["terrain06_sun"] = e
    print(f"  no rocks at all, terrain 6, sunlight: {e['value']:.1f} false alarms a photo")

    print("\n  each group in sunlight:")
    for g in GROUPS:
        rr, pp = [r for r in rocks if r["group"] == g], [p for p in photos if p["group"] == g]
        v = dict(person=rate(hits(rr, limits, "sun", "found", True)), covered=rate(hits(rr, limits, "sun", "covered")),
                 ground=rate(alarms(pp, limits, "sun", "ground")), second=rate(alarms(pp, limits, "sun", "second")))
        out["groups"][g] = v
        print(f"    {g}:  person sees {v['person']['value']:6.1%}   all, or covered {v['covered']['value']:6.1%}   "
              f"alarms on ground {v['ground']['value']:4.1f}   second boxes {v['second']['value']:4.1f}")

    print("\n  tall rocks, found or covered:")
    for s in ("sun", "headlights"):
        for lo, hi, text in ((0.13, 0.15, "13 to 15 cm"), (0.15, 9, "15 cm and taller")):
            rr = [r for r in rocks if lo <= r["height_m"] < hi and r["state"] == s]
            if rr:
                hit = int(sum(r["covered"] >= limits[r["group"]][s] for r in rr))
                views = len({(r["terrain"], r["pos"], r["rock"]) for r in rr})
                out["tall"][f"{s}, {text}"] = dict(found=hit, cases=len(rr), rock_views=views)
                print(f"    {s:<11s} {text:<17s} {hit} of {len(rr)}  ({hit / len(rr):.0%}), {views} different rock views")
    print(flush=True)
    return out, limits


def eight_bit(group, kind, train):
    """The 8-bit version for this group, made again if the model is newer."""
    from export_rocks import Runner, make_files, merge_norm
    path = model_path(group, kind)
    p32, p8 = path.replace(".pt", ".onnx"), path.replace(".pt", "_8bit.onnx")
    if not os.path.exists(p8) or os.path.getmtime(p8) < os.path.getmtime(path):
        print(f"  making the 8-bit file for group {group}", flush=True)
        make_files(merge_norm(load_model(group, kind, "cpu")), pad_photo(full_image(train[0])), train, p32, p8)
    return Runner(p8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=["heavy", "mobile"], choices=NETS)
    ap.add_argument("--no8bit", action="store_true", help="skip the 8-bit test of the light ones")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    missing = [model_path(g, k) for k in a.nets for g in GROUPS if not os.path.exists(model_path(g, k))]
    if missing:
        sys.exit("train these first: " + ", ".join(missing))

    rows, sizes = add_boxes(load_rows()), load_sizes()
    final, lines = {}, []
    for kind in a.nets:
        for bits in (32,) if kind == "heavy" or a.no8bit else (32, 8):
            name = f"{kind}, {bits}-bit"
            rocks, photos = [], []
            for g in GROUPS:
                train, test, empty = split(rows, g)
                net, where = (load_model(g, kind, dev), dev) if bits == 32 else (eight_bit(g, kind, train), "cpu")
                rr, pp = read_out(score(net, test + empty, where)[0], g, sizes)
                rocks += rr
                photos += pp
                print(f"  {name}: group {g} done", flush=True)
            final[name], limits = report(name, rocks, photos)
            lines += [dict(model=kind, bits=bits, limit=limits[r["group"]][r["state"]], **r) for r in rocks]

    print("  person sees: boxes that people drew on that photo.  covered: at least half of the rock lies under boxes")
    print("  second boxes: extra boxes on a real rock.  brackets: 95 % range over the terrains")
    os.makedirs("results", exist_ok=True)
    with open("results/rock_model.json", "w") as f:
        json.dump(dict(rule=f"lowest limit with at most {ALLOWED} false alarm on empty ground per photo, "
                            "chosen on the three groups that are not tested",
                       covered="found, or at least half covered by boxes that lie on it",
                       range="95 %, terrains drawn again with replacement", models=final), f, indent=1)
    with open("results/rock_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lines[0].keys())
        w.writeheader()
        w.writerows(lines)
    print("\n  wrote results/rock_model.json and results/rock_tests.csv\n")


if __name__ == "__main__":
    main()