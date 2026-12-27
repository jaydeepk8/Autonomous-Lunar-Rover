# how much of the ground classic stereo can measure, per photo and distance, on all POLAR terrains

import csv
import glob
import os
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import rasterio
from PIL import Image
import pandas as pd

POLAR = os.path.join("data", "polar")
GT_ROOT = os.path.join(POLAR, "GroundTruth_RectifiedRangeMaps")
OUT = os.path.join("results", "perception_binned.csv")

FOLDERS = ("Terrain01_LargeOnly", "Terrain02_1BigRock", "Terrain03_MeanDistr", "Terrain04_MeanDistr",
           "Terrain05_MeanDistr", "Terrain06_Smooth", "Terrain07_LargeSmallRocksSide",
           "Terrain08_1BigRock", "Terrain09_MediumOnly", "Terrain10_MediumOnly",
           "Terrain11_FreshCrater", "Terrain12_OldCrater")

EXP_SUNLIT = (128, 256, 512, 1024)
EXP_NOSUN = (512, 1024, 2048, 4096, 8192)

SCALE = 0.5

FX, CX, CY = 1991.49, 966.256, 600.347
BASELINE_MM = 301.556
W, H = 1936, 1216
SIZE = (W, H)

BLACK = 16
Z_MIN, Z_MAX = 1500.0, 7000.0
LAMP_RATE = 0.01       # brightness per ms: lamps give 0.02 or more, darkness 0.003 or less

MASK_TOP, MASK_BOTTOM = 0.10, 0.30
MASK_SIDE = 0.10

BIN_EDGES = np.arange(2000.0, 6001.0, 500.0)
MIN_GT_PIXELS = 5000

SUN_XY = {
    "Sun_30": (1.422, -3.594),
    "Sun_180": (0.475, 3.544),
    "Sun_270": (-4.109, 0.271),
    "Sun_350": (-0.896, -4.026),
    "NoSun": None,
}
CAM_XY = {"PosA": (-0.15, -3.54), "PosB": (-0.15, -5.50), "PosC": (-3.51, -0.46)}

KNEW = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1]], np.float64)

ROI = np.zeros((H, W), bool)
ROI[int(H * MASK_TOP):int(H * (1 - MASK_BOTTOM)),
    int(W * MASK_SIDE):int(W * (1 - MASK_SIDE))] = True

_local = threading.local()


def matcher():
    # one stereo matcher per thread, same settings as before
    if not hasattr(_local, "sgbm"):
        _local.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=128, blockSize=5,
            P1=200, P2=800, uniquenessRatio=10,
            speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)
    return _local.sgbm


def read_calibration(path):
    vals = {}
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            vals[key.strip()] = [float(x) for x in rest.split()]
    return dict(
        K1=np.array(vals["CAMERA_MATRIX_LEFT"], np.float64).reshape(3, 3),
        d1=np.array(vals["DISTORTION_COEFFICIENTS_LEFT"], np.float64).reshape(1, -1),
        K2=np.array(vals["CAMERA_MATRIX_RIGHT"], np.float64).reshape(3, 3),
        d2=np.array(vals["DISTORTION_COEFFICIENTS_RIGHT"], np.float64).reshape(1, -1),
        R=np.array(vals["ROTATION_MATRIX"], np.float64).reshape(3, 3),
        T=np.array(vals["TRANSLATION_VECTOR"], np.float64).reshape(3, 1),
    )


def build_maps(c):
    R1, R2, _, _, _, _, _ = cv2.stereoRectify(
        c["K1"], c["d1"], c["K2"], c["d2"], SIZE, c["R"], c["T"], alpha=1.0)
    m1x, m1y = cv2.initUndistortRectifyMap(c["K1"], c["d1"], R1, KNEW, SIZE, cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(c["K2"], c["d2"], R2, KNEW, SIZE, cv2.CV_32FC1)
    return m1x, m1y, m2x, m2y


def phase_angle(pos_key, cond):
    sun = SUN_XY.get(cond)
    if sun is None:
        return ""
    c = np.array(CAM_XY[pos_key], float)
    s = np.array(sun, float)
    c /= np.linalg.norm(c)
    s /= np.linalg.norm(s)
    return round(float(np.degrees(np.arccos(np.clip(c @ s, -1, 1)))), 2)


def to8(a):
    lo, hi = np.percentile(a[ROI], [1, 99])
    if hi - lo < 1e-6:
        return None
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def photos(folder):
    """Every left / right pair of one terrain, with the folder it came from."""
    out = []
    root = os.path.join(POLAR, folder)
    for pos in sorted(p for p in os.listdir(root) if re.match(r"Pos[ABC]_\d+_L(on|off)$", p)):
        for cond in sorted(os.listdir(os.path.join(root, pos))):
            if cond not in SUN_XY:
                continue
            for lp in sorted(glob.glob(os.path.join(root, pos, cond, "CamL_*.png"))):
                exp = int(re.search(r"_(\d+)\.png$", lp).group(1))
                if exp not in (EXP_NOSUN if cond == "NoSun" else EXP_SUNLIT):
                    continue
                rp = glob.glob(os.path.join(root, pos, cond, f"CamR_*_{exp:04d}.png"))
                if rp:
                    out.append(dict(folder=pos, cond=cond, exp=exp, left=lp, right=rp[0]))
    return out


def read(path):
    return np.array(Image.open(path)).astype(np.float32) - BLACK


def real_lights(folder, items):
    """Three NASA folders have lights on and off swapped. Trust the photos, not the names."""
    rate, sun = defaultdict(list), defaultdict(list)
    for it in items:
        key = (it["folder"][:4], it["folder"].split("_")[2])
        if it["cond"] == "NoSun":
            rate[key].append(float(read(it["left"])[ROI].mean()) / it["exp"])
        elif it["exp"] == 512:
            sun[key].append(float(read(it["left"])[ROI].mean()))
    lit = {k: np.median(v) > LAMP_RATE for k, v in rate.items()}
    lights = {}
    for pos in sorted({it["folder"][:4] for it in items}):
        on, off = (pos, "Lon"), (pos, "Loff")
        swap = bool(lit.get(off)) and not lit.get(on, False)
        if swap:
            gap = np.median(sun[on]) - np.median(sun[off]) if sun[on] and sun[off] else np.nan
            print(f"  {folder} {pos}: lights on and off are SWAPPED in the source folders "
                  f"(sunlit 'on' minus 'off': {gap:+.0f}, should be positive)")
        for name in ("Lon", "Loff"):
            lights[(pos, name)] = ({"Lon": "Loff", "Loff": "Lon"}[name]) if swap else name
        for name in ("Lon", "Loff"):
            if (pos, name) in lit and lit[(pos, name)] != (lights[(pos, name)] == "Lon"):
                raise SystemExit(f"{folder} {pos} {name}: brightness does not fit either reading, stopping")
    return lights


def measure(it, terrain, maps, truth, lights):
    pos_key, mm, name = it["folder"].split("_")
    gtZ, gtok, binidx, rr = truth[pos_key]
    la, ra = read(it["left"]), read(it["right"])
    if la.shape != (H, W) or ra.shape != (H, W):
        return []
    l8, r8 = to8(la), to8(ra)
    if l8 is None or r8 is None:
        return []
    m1x, m1y, m2x, m2y = maps
    L = cv2.remap(l8, m1x, m1y, cv2.INTER_LINEAR)
    R = cv2.remap(r8, m2x, m2y, cv2.INTER_LINEAR)
    Lh = cv2.resize(L, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    Rh = cv2.resize(R, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    disp = matcher().compute(Lh, Rh).astype(np.float32) / 16.0
    disp = cv2.resize(disp, (W, H), interpolation=cv2.INTER_NEAREST) / SCALE

    depth = np.full_like(disp, np.nan)
    ok = disp > 1.0
    depth[ok] = FX * BASELINE_MM / disp[ok]
    valid = ok & gtok & (depth > Z_MIN) & (depth < Z_MAX)

    real = lights[(pos_key, name)]
    base = dict(
        terrain=terrain, position=f"{pos_key}_{mm}_{real}", folder=it["folder"], pos_key=pos_key,
        cam_dist_mm=int(mm), lights=real, lighting=it["cond"], exposure_ms=it["exp"],
        phase_deg=phase_angle(pos_key, it["cond"]),
        frame_mean_dn=round(float(la[ROI].mean()), 2),
        frame_frac_dark=round(float((la[ROI] <= 40).mean()), 4),
        frame_frac_sat=round(float((la[ROI] >= 4000).mean()), 4))
    rows = []
    for b in range(len(BIN_EDGES) - 1):
        inbin = gtok & (binidx == b)
        n_gt = int(inbin.sum())
        if n_gt < MIN_GT_PIXELS:
            continue
        v = valid & inbin
        cov = float(v.sum() / n_gt)
        rec = dict(base, depth_bin_mm=int((BIN_EDGES[b] + BIN_EDGES[b + 1]) / 2),
                   range_m=round((BIN_EDGES[b] + BIN_EDGES[b + 1]) / 2000.0, 3),
                   n_gt=n_gt, n_valid=int(v.sum()), coverage=round(cov, 4),
                   row_centroid=round(float(rr[inbin].mean()), 1),
                   bin_mean_dn=round(float(la[inbin].mean()), 2),
                   med_err_mm="", p75_err_mm="", p95_err_mm="")
        if v.sum() >= 1000 and cov >= 0.20:
            ae = np.abs(depth[v] - gtZ[v])
            for q, k in ((50, "med_err_mm"), (75, "p75_err_mm"), (95, "p95_err_mm")):
                rec[k] = round(float(np.percentile(ae, q)), 2)
        rows.append(rec)
    return rows


def compare(new):
    """Photos measured before must give the same coverage now."""
    if not os.path.exists(OUT):
        return
    old = pd.read_csv(OUT)
    if "folder" not in old:
        old["folder"] = old.position
    k = ["terrain", "folder", "lighting", "exposure_ms", "depth_bin_mm"]
    m = old.merge(new, on=k, suffixes=("_old", "_new"))
    gap = (m.coverage_old - m.coverage_new).abs()
    print(f"\nagainst the saved file: {len(m)} of {len(old)} old rows measured again, "
          f"largest change in coverage {gap.max():.4f}, rows changed by over 0.001: {int((gap > 0.001).sum())}")


def main():
    os.makedirs("results", exist_ok=True)
    print(f"ROI keeps {ROI.mean():.1%} of the frame; stereo at {SCALE:.0%} resolution")
    rows = []
    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        for folder in FOLDERS:
            root = os.path.join(POLAR, folder)
            if not os.path.isdir(root):
                print(f"{folder}: folder not found, skipped")
                continue
            maps = build_maps(read_calibration(os.path.join(root, "stereo.calibration")))
            truth = {}
            for pos_key in ("PosA", "PosB", "PosC"):
                with rasterio.open(os.path.join(GT_ROOT, folder[:9], f"{pos_key}_org-XYZ.tif")) as src:
                    gtZ = src.read(3)
                gtok = np.isfinite(gtZ) & (gtZ > Z_MIN) & (gtZ < Z_MAX) & ROI
                truth[pos_key] = (gtZ, gtok, np.digitize(gtZ, BIN_EDGES) - 1,
                                  np.arange(H)[:, None] * np.ones((1, W)))
            items = photos(folder)
            lights = real_lights(folder, items)
            for r in pool.map(lambda it: measure(it, folder, maps, truth, lights), items):
                rows += r
            print(f"{folder}: {len(items)} photo pairs, {len(rows)} rows so far", flush=True)
    new = pd.DataFrame(rows)
    compare(new)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}: {len(rows)} rows, {new.terrain.nunique()} terrains")


if __name__ == "__main__":
    main()