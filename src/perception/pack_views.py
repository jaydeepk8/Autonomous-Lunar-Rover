# finds the photos where the two cameras see tall things that are not there, and packs a few of them in one small file

import io
import json
import os
import warnings
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

from extract_binned import FOLDERS, POLAR, read, to8
from rock_data import add_boxes, load_rows
from check_rocks import load_sizes, rock_areas
import height_check as hc

LIMIT = 0.14
WORST, OTHERS = 16, 10
BIGGEST = 24e6              # bytes
OUT = os.path.join("results", "views_for_check.zip")


def small_pair(v):
    r, world = v["row"], v["world"]
    pair = world["pairs"][(r["pos"], r["folder_light"], r["sun"], r["exposure_ms"])]
    out, info = [], {}
    for side, m in (("left", world["maps"][:2]), ("right", world["maps"][2:])):
        raw = read(pair[side])
        im = cv2.remap(to8(raw), *m, cv2.INTER_LINEAR)
        out.append(cv2.resize(im, None, fx=hc.SCALE, fy=hc.SCALE, interpolation=cv2.INTER_AREA))
        info[side] = [float(np.percentile(raw, q)) for q in (1, 25, 50, 75, 99)]
    return out, info


def main():
    warnings.filterwarnings("ignore")
    cv2.setNumThreads(1)
    rows = add_boxes(load_rows())
    areas = rock_areas(rows)
    sizes = {k: float(v["height_m"]) for k, v in load_sizes().items()}
    test = [r for r in rows if r["test"] and r["best_exposure"] and r["state"] != "dark"]

    views = []
    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        for folder in FOLDERS:
            mine = [r for r in test if r["terrain"] == folder[7:9]]
            if not mine or not os.path.isdir(os.path.join(POLAR, folder)):
                continue
            world = hc.prepare(folder, mine, areas)
            for v in pool.map(lambda r: hc.look(r, world), mine):
                v["world"], v["place"] = world, world["places"][v["row"]["pos"]]
                v["false"] = hc.sort_out(v, np.zeros((0, 4)), v["place"], LIMIT)["false_tall"]
                views.append(v)
            print(f"  terrain {int(folder[7:9])} done", flush=True)

    table = defaultdict(list)
    for v in views:
        r = v["row"]
        table[r["terrain"], r["pos"]].append((r["sun"], v["false"]))
    lights = ("30", "350", "270", "180", "no")
    print(f"\nfalse tall things per photo\n  {'terrain':<10s}" + "".join(f"{s:>9s}" for s in
          ("Sun 30", "Sun 350", "Sun 270", "Sun 180", "lights")))
    for (t, pos), x in sorted(table.items()):
        m = [[f for s, f in x if s == want] for want in lights]
        print(f"  {int(t):2d}{pos:<8s}" + "".join(f"{np.mean(q):9.1f}" if q else f"{'-':>9s}" for q in m))

    order = sorted(views, key=lambda v: -v["false"])
    rest = order[WORST:]
    pick = order[:WORST] + [rest[i] for i in np.random.default_rng(0).permutation(len(rest))[:OTHERS]]
    os.makedirs("results", exist_ok=True)
    size, used = 0, 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:
        for v in pick:
            r, place = v["row"], v["place"]
            (left, right), bright = small_pair(v)
            files = {"left.png": cv2.imencode(".png", left, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes(),
                     "right.png": cv2.imencode(".png", right, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()}
            buf = io.BytesIO()
            np.savez_compressed(buf, turn=place["frame"][0], high=place["frame"][1], area=place["area"],
                                top=place["top"].astype(np.float32), ground=place["ground"].astype(np.float32),
                                rocks=v["rocks"], laser=np.array([sizes[r["terrain"], r["pos"], i]
                                                                  for i in range(len(v["rocks"]))]))
            files["laser.npz"] = buf.getvalue()
            files["info.json"] = json.dumps(dict(name=r["name"], terrain=r["terrain"], pos=r["pos"], sun=r["sun"],
                                                 light=r["light"], state=r["state"], exposure_ms=r["exposure_ms"],
                                                 false=v["false"], brightness=bright)).encode()
            size += sum(map(len, files.values()))
            if size > BIGGEST:
                break
            for name, data in files.items():
                z.writestr(f"{r['name']}/{name}", data)
            used += 1
    print(f"\n  wrote {OUT}: {used} photo pairs, {os.path.getsize(OUT) / 1e6:.0f} MB\n")


if __name__ == "__main__":
    main()