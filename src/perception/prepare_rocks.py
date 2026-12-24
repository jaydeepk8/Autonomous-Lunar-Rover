# turns the POLAR images and POLAR-Sim rock labels into a training set for the rock detector

import csv
import glob
import os
import re
import subprocess
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import rasterio

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

POLAR = os.path.realpath("data/polar")
STORE = os.path.dirname(POLAR)                  # next to the images, so it follows them to C:
SIM = os.path.join(STORE, "polar_sim")
OUT = os.path.join(STORE, "rocks")
SIM_URL = "https://github.com/uwsbel/POLAR-digital"
SIM_COMMIT = "593ed65c901bb53a05dc0a7363f5192d1171b85d"

W, H = 1936, 1216
BLACK = 16
KNEW = np.array([[1991.49, 0, 966.256], [0, 1991.49, 600.347], [0, 0, 1]])

# same exposures as Phase 1, plus shorter ones without sun to see how quickly the rover could look
EXP_SUN = (128, 256, 512, 1024)
EXP_NOSUN = (512, 1024, 2048, 4096, 8192)
DARK_MAX_DN = 20.0
LAMP_RATE = 0.01       # brightness per ms: lamps give 0.03 or more, darkness 0.003 or less
USABLE = (40, 4000)

# terrains that share rocks stay together; each group is tested by a model trained on the others
GROUPS = {
    "A": ("01", "02", "11"),
    "B": ("03", "04", "05"),
    "C": ("09", "10", "12"),
    "D": ("07", "08"),
}
NO_ROCKS = ("06",)                              # only used to count false alarms
GROUP_OF = {t: g for g, ts in GROUPS.items() for t in ts}

# median rock height (m) in the POLAR-Sim 3D meshes, to check our own measurement
MESH_HEIGHT = {"01": 0.119, "02": 0.126, "03": 0.081, "04": 0.078, "05": 0.057, "07": 0.053,
               "08": 0.050, "09": 0.063, "10": 0.067, "11": 0.056, "12": 0.072}

SAME_ROCK = 0.15       # overlap for two boxes to be the same rock under different light
WRONG_FILE = 0.5       # a label file must agree with this share of the camera view's rocks
LABEL = re.compile(r"(\d\d)_([A-C])_(on|off)_(30|180|270|350|no)_([LR])_(\d{4})(.*)$")


def get_labels():
    if not os.path.isdir(os.path.join(SIM, "Labels")):
        print("downloading the rock labels")
        run = lambda *a: subprocess.run(["git", *a], check=True)
        run("clone", "--depth", "1", "--filter=blob:none", "--sparse", SIM_URL, SIM)
        run("-C", SIM, "sparse-checkout", "set", "Labels")
    head = subprocess.run(["git", "-C", SIM, "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != SIM_COMMIT:
        print(f"  note: labels are from commit {head.stdout.strip()[:7]}, this was written for {SIM_COMMIT[:7]}")


def read_boxes(path):
    # class 0 is rock, class 1 is shadow; returns x0, y0, x1, y1 in pixels
    rows = []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) == 5 and v[0] == "0":
                rows.append([float(x) for x in v[1:]])
    a = np.array(rows, dtype=float).reshape(-1, 4)
    b = np.c_[a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2]
    b = np.clip(b * [W, H, W, H], 0, [W, H, W, H])
    return b[(b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)]


def overlap(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=2)
    area = lambda q: np.prod(q[:, 2:] - q[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def load_labels():
    found = defaultdict(list)
    for path in glob.glob(os.path.join(SIM, "Labels", "*", "*.txt")):
        m = LABEL.match(os.path.basename(path)[:-4])
        if m:
            t, pos, light, sun, cam, exp, tail = m.groups()
            found[(t, pos, cam, sun, light, int(exp))].append((tail, path))
    # the file with the clean name wins, copies are dropped
    labels = {k: read_boxes(min(v)[1]) for k, v in found.items()}
    return labels, sum(len(v) for v in found.values()) - len(found)


def rocks_in_view(sets):
    """One list of rocks for a fixed camera, from the boxes drawn under every light."""
    groups = []
    for sun, boxes in sets:
        ref = np.array([np.median([b for _, b in g], axis=0) for g in groups]).reshape(-1, 4)
        ov = overlap(boxes, ref)
        used = set()
        for i in np.argsort(-ov.max(axis=1)) if ov.size else range(len(boxes)):
            j = int(ov[i].argmax()) if ov.size else -1
            if j >= 0 and ov[i, j] >= SAME_ROCK and j not in used:
                groups[j].append((sun, boxes[i]))
                used.add(j)
            else:
                groups.append([(sun, boxes[i])])
    rocks = []
    for g in groups:
        if len({s for s, _ in g}) >= 2:         # drawn under at least two lights
            b = np.array([b for _, b in g])
            rocks.append(np.r_[np.percentile(b[:, :2], 25, axis=0), np.percentile(b[:, 2:], 75, axis=0)])
    return np.array(rocks).reshape(-1, 4)


def build_truth(labels):
    views = defaultdict(dict)
    for (t, pos, cam, sun, light, exp), b in labels.items():
        views[(t, pos, cam)][(sun, light, exp)] = b
    truth, wrong = {}, []
    for view, files in views.items():
        def light_sets(skip=()):
            sets = []
            for sun in ("30", "350", "180", "270", "no"):
                same = [b for k, b in files.items() if k[0] == sun and k not in skip and len(b)]
                if same:                        # labels were copied across exposures, take the commonest
                    n = np.median([len(b) for b in same])
                    sets.append((sun, min(same, key=lambda b: abs(len(b) - n))))
            return sets

        def bad(rocks):
            return {k for k, b in files.items()
                    if len(b) and (overlap(b, rocks).max(axis=1) > SAME_ROCK).mean() < WRONG_FILE} if len(rocks) else set()
        skip = bad(rocks_in_view(light_sets()))
        truth[view] = rocks_in_view(light_sets(skip))
        for k in bad(truth[view]) | skip:
            wrong.append((view[0], view[1], view[2], *k))
            labels.pop((*view, *k), None)
    return truth, wrong


def read_calibration(path):
    v = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                key, rest = line.split(":", 1)
                v[key.strip()] = np.array([float(x) for x in rest.split()])
    K1, K2 = v["CAMERA_MATRIX_LEFT"].reshape(3, 3), v["CAMERA_MATRIX_RIGHT"].reshape(3, 3)
    d1, d2 = v["DISTORTION_COEFFICIENTS_LEFT"], v["DISTORTION_COEFFICIENTS_RIGHT"]
    R1 = cv2.stereoRectify(K1, d1, K2, d2, (W, H), v["ROTATION_MATRIX"].reshape(3, 3),
                           v["TRANSLATION_VECTOR"].reshape(3, 1), alpha=1.0)[0]
    return K1, d1, R1


def to_rectified(boxes, K, d, R):
    # label boxes sit on the raw image, NASA's laser map on the rectified one
    c = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 1, 2)
    q = cv2.undistortPoints(c, K, d, R=R, P=KNEW).reshape(-1, 4, 2)
    return np.c_[q.min(axis=1), q.max(axis=1)]


def measure(xyz, boxes):
    """Distance (m) and height above the nearby ground (m) of each rock, from the laser map."""
    ok = np.isfinite(xyz).all(axis=0) & (xyz[2] > 500)
    taken = np.zeros((H, W), bool)
    clip = lambda b: (int(max(b[0], 0)), int(max(b[1], 0)), int(min(b[2], W)) + 1, int(min(b[3], H)) + 1)
    for b in boxes:
        x0, y0, x1, y1 = clip(b)
        taken[y0:y1, x0:x1] = True
    out = []
    for b in boxes:
        x0, y0, x1, y1 = clip(b)
        g = max(12, 0.6 * max(b[2] - b[0], b[3] - b[1]))
        X0, Y0, X1, Y1 = clip((b[0] - g, b[1] - g, b[2] + g, b[3] + g))
        ring = ok[Y0:Y1, X0:X1] & ~taken[Y0:Y1, X0:X1]
        P = xyz[:, Y0:Y1, X0:X1][:, ring].T
        Q = xyz[:, y0:y1, x0:x1][:, ok[y0:y1, x0:x1]].T
        if len(P) < 60 or len(Q) < 30:
            out.append((np.nan, np.nan))
            continue
        for _ in range(3):                      # fit the ground, drop outliers, fit again
            mid = P.mean(axis=0)
            n = np.linalg.svd(P - mid, full_matrices=False)[2][2]
            n = n if n @ mid < 0 else -n        # point the normal towards the camera
            r = (P - mid) @ n
            keep = np.abs(r) <= max(2.5 * np.median(np.abs(r)), 3.0)
            if keep.all() or keep.sum() < 60:
                break
            P = P[keep]
        out.append((np.median(Q[:, 2]) / 1000.0, max(np.percentile((Q - mid) @ n, 98), 0.0) / 1000.0))
    return np.array(out).reshape(-1, 2)


def convert(job):
    # stretch each frame to its own brightness, then lift the dark parts
    a = cv2.imread(job["src"], cv2.IMREAD_UNCHANGED)
    if a is None or a.shape[:2] != (H, W):
        return None
    a = np.clip(a.astype(np.float32) - BLACK, 0, None)
    top = max(float(np.percentile(a[::4, ::4], 99.7)), 1.0)
    g = (np.clip(a / top, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "images", job["name"] + ".jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 95])
    # brightness is read on the same part of the frame as Phase 1
    roi = a[int(H * 0.1):int(H * 0.7), int(W * 0.1):int(W * 0.9)]
    job["mean_dn"] = round(float(roi.mean()), 2)
    job["usable"] = round(float(((roi > USABLE[0]) & (roi < USABLE[1])).mean()), 4)
    return job


def fix_lamps(jobs):
    """Two NASA folders have lights on and off swapped. Trust the photos, not the folder names."""
    rate = defaultdict(list)
    sun = defaultdict(list)
    for j in jobs:
        k = (j["terrain"], j["pos"])
        if j["sun"] == "no":
            rate[(*k, j["folder_light"])].append(j["mean_dn"] / j["exposure_ms"])
        elif j["exposure_ms"] == 512:
            sun[(*k, j["folder_light"])].append(j["mean_dn"])
    lit = {k: np.median(v) > LAMP_RATE for k, v in rate.items()}
    print("  no-sun brightness per second of exposure (lights on folder, lights off folder)")
    swapped = set()
    for t, pos in sorted({k[:2] for k in rate}):
        on, off = (t, pos, "on"), (t, pos, "off")
        show = lambda k: f"{np.median(rate[k]) * 1000:6.1f}" if k in rate else "     -"
        note = ""
        if lit.get(off) and not lit.get(on, False):
            swapped.add((t, pos))
            gap = np.median(sun[on]) - np.median(sun[off]) if sun[on] and sun[off] else np.nan
            note = "  <- SWAPPED"
            if np.isfinite(gap):
                note += f" (in sunlight the 'on' folder is also {abs(gap):.0f} {'darker' if gap < 0 else 'brighter'})"
        elif on in lit and not lit[on]:
            note = "  <- lights on folder is dark, left out"
        print(f"   terrain {int(t):2d} {pos}: {show(on)} {show(off)}{note}")
    out = []
    for j in jobs:
        k = (j["terrain"], j["pos"])
        if k in swapped:
            j["light"] = "off" if j["light"] == "on" else "on"
        if j["sun"] == "no":
            j["state"] = "headlights" if j["light"] == "on" else "dark"
            if j["state"] == "headlights" and j["mean_dn"] / j["exposure_ms"] <= LAMP_RATE:
                continue
        out.append(j)
    print()
    return out


def label_key(j):
    # label files are named after the folder, so they keep the folder's light
    return j["terrain"], j["pos"], j["cam"], j["sun"], j["folder_light"], j["exposure_ms"]


def list_images(labels):
    jobs = []
    for folder in sorted(os.listdir(POLAR)):
        m = re.match(r"Terrain(\d\d)_", folder)
        if not m or (m[1] not in GROUP_OF and m[1] not in NO_ROCKS):
            continue
        t = m[1]
        for d in sorted(glob.glob(os.path.join(POLAR, folder, "Pos[ABC]_*_L*", "*"))):
            pos_dir, cond = os.path.split(d)[0], os.path.basename(d)
            pos, light = os.path.basename(pos_dir)[3], os.path.basename(pos_dir).split("_")[2][1:]
            sun = "no" if cond == "NoSun" else cond.replace("Sun_", "")
            for src in sorted(glob.glob(os.path.join(d, "Cam[LR]_*.png"))):
                cam = os.path.basename(src)[3]
                exp = int(re.search(r"_(\d+)\.png$", src)[1])
                if exp not in (EXP_NOSUN if sun == "no" else EXP_SUN):
                    continue
                state = "sun" if sun != "no" else "headlights" if light == "on" else "dark"
                key = (t, pos, cam, sun, light, exp)
                jobs.append(dict(name=f"{t}_{pos}_{light}_{sun}_{cam}_{exp:04d}", src=src, terrain=t,
                                 group=GROUP_OF.get(t, "none"), pos=pos, cam=cam, sun=sun, light=light,
                                 folder_light=light, exposure_ms=exp, state=state, labelled=int(key in labels)))
    return jobs


def write_yolo(path, boxes):
    with open(path, "w") as f:
        for x0, y0, x1, y1 in boxes:
            f.write(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def preview(jobs, truth, labels, path="figures/rock_labels.png"):
    shows = [("30", "off", "Sun"), ("180", "off", "Sun, other side"),
             ("no", "on", "Headlights only"), ("no", "off", "Dark")]
    rows = []
    for t in ("02", "04", "08", "12"):
        row = []
        for sun, light, text in shows:
            c = [j for j in jobs if (j["terrain"], j["pos"], j["cam"], j["sun"], j["light"]) == (t, "A", "L", sun, light)]
            im = np.zeros((H, W, 3), np.uint8)
            if c:
                j = max(c, key=lambda j: j["usable"])
                im = cv2.cvtColor(cv2.imread(os.path.join(OUT, "images", j["name"] + ".jpg"), 0), cv2.COLOR_GRAY2BGR)
                own = labels.get(label_key(j), [])
                for b in truth.get((t, "A", "L"), []):
                    cv2.rectangle(im, *[(int(b[k]), int(b[k + 1])) for k in (0, 2)], (0, 200, 90), 5)
                for b in own:
                    cv2.rectangle(im, *[(int(b[k]), int(b[k + 1])) for k in (0, 2)], (30, 120, 255), 2)
            im = cv2.resize(im, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"Terrain {int(t)}: {text}" + ("" if c else " (no image)"), (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            row.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        rows.append(np.hstack(row))
    os.makedirs("figures", exist_ok=True)
    cv2.imwrite(path, np.vstack(rows))
    print(f"  wrote {path}   (green: every rock, orange: what a person marked in that light)\n")


def main():
    if not os.path.isdir(POLAR):
        sys.exit("data/polar not found, run this from the project folder")
    get_labels()
    for d in ("images", "labels"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)

    labels, copies = load_labels()
    truth, wrong = build_truth(labels)
    print(f"\nlabel files: {len(labels) + len(wrong)} used, {copies} copies dropped, "
          f"{len(wrong)} belong to another image and were dropped")
    for w in sorted(wrong):
        print("   dropped", "_".join(str(x) for x in w))

    jobs = list_images(labels)
    print(f"\nconverting {len(jobs)} images to {OUT}")
    done = []
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as pool:
        for i, j in enumerate(pool.map(convert, jobs), 1):
            if j:
                done.append(j)
            if i % 100 == 0 or i == len(jobs):
                print(f"\r  {i} of {len(jobs)}", end="", flush=True)
    print(f"\n  {len(jobs) - len(done)} could not be read\n")
    if not done:
        sys.exit("no images converted")

    done = fix_lamps(done)

    # a dark frame that is not dark had stray light in it (same rule as Phase 1)
    for j in done:
        j["stray_light"] = int(j["state"] == "dark" and j["mean_dn"] > DARK_MAX_DN)
    best = {}
    for j in done:
        k = (j["terrain"], j["pos"], j["cam"], j["sun"], j["light"])
        if k not in best or j["usable"] > best[k]["usable"]:
            best[k] = j
    for j in done:
        k = (j["terrain"], j["pos"], j["cam"], j["sun"], j["light"])
        j["best_exposure"] = int(best[k] is j)
        # train only on frames that a person labelled, never on dark ones
        j["train"] = int(j["labelled"] and j["state"] != "dark" and j["group"] != "none")
        j["test"] = int(j["cam"] == "L" and not j["stray_light"])
        if j["train"]:
            write_yolo(os.path.join(OUT, "labels", j["name"] + ".txt"),
                       labels[label_key(j)])

    # every rock seen by the left camera, with its distance and height from NASA's laser map
    rocks = []
    for folder in sorted(os.listdir(POLAR)):
        t = folder[7:9]
        if t not in GROUP_OF or not re.match(r"Terrain\d\d_", folder):
            continue
        cal = read_calibration(os.path.join(POLAR, folder, "stereo.calibration"))
        for pos in "ABC":
            b = truth.get((t, pos, "L"), np.zeros((0, 4)))
            tif = os.path.join(POLAR, "GroundTruth_RectifiedRangeMaps", f"Terrain{t}", f"Pos{pos}_org-XYZ.tif")
            size = np.full((len(b), 2), np.nan)
            if len(b) and os.path.exists(tif):
                with rasterio.open(tif) as s:
                    size = measure(s.read((1, 2, 3)).astype(float), to_rectified(b, *cal))
            for i, (box, (dist, height)) in enumerate(zip(b, size)):
                rocks.append(dict(terrain=t, group=GROUP_OF[t], pos=pos, rock=i,
                                  x0=round(box[0], 1), y0=round(box[1], 1), x1=round(box[2], 1), y1=round(box[3], 1),
                                  distance_m=round(float(dist), 3), height_m=round(float(height), 4)))

    for j in done:
        j.pop("src")
    write_csv(os.path.join(OUT, "images.csv"), done)
    write_csv(os.path.join(OUT, "rocks.csv"), rocks)

    print(f"  {'group':<6s} {'terrains':<12s} {'train on':>9s} {'boxes':>7s} | tested on: {'sun':>5s} {'headlights':>11s} {'dark':>5s} {'rocks':>6s}")
    for g, ts in GROUPS.items():
        tr = [j for j in done if j["train"] and j["group"] != g]
        n = sum(len(labels[label_key(j)]) for j in tr)
        te = [j for j in done if j["test"] and j["best_exposure"] and j["group"] == g]
        c = [sum(j["state"] == s for j in te) for s in ("sun", "headlights", "dark")]
        print(f"  {g:<6s} {', '.join(str(int(t)) for t in ts):<12s} {len(tr):9d} {n:7d} |            "
              f"{c[0]:5d} {c[1]:11d} {c[2]:5d} {sum(r['group'] == g for r in rocks):6d}")
    te = [j for j in done if j["test"] and j["best_exposure"] and j["group"] == "none"]
    print(f"  terrain 6 has no rocks: {len(te)} test images, only used to count false alarms")
    print(f"  dark frames left out for stray light: {sum(j['stray_light'] for j in done)}\n")

    print("  rock heights measured from the laser map, against the POLAR-Sim 3D models (median, cm)")
    for t in sorted(GROUP_OF):
        h = np.array([r["height_m"] for r in rocks if r["terrain"] == t], float)
        good = h[np.isfinite(h)]
        if good.size:
            print(f"   terrain {int(t):2d}: ours {np.median(good) * 100:5.1f}   3D models {MESH_HEIGHT[t] * 100:5.1f}"
                  f"   tallest {good.max() * 100:5.1f}   measured {good.size} of {h.size}")
    h = np.array([r["height_m"] for r in rocks], float)
    d = np.array([r["distance_m"] for r in rocks], float)
    if np.isfinite(h).any():
        print(f"\n  15 cm or taller: {int((h >= 0.15).sum())} of {np.isfinite(h).sum()} rock views, "
              f"distances {np.nanmin(d):.1f} to {np.nanmax(d):.1f} m\n")
    preview(done, truth, labels)


if __name__ == "__main__":
    main()