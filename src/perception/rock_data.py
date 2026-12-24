# feeds the prepared POLAR images to the rock detector

import csv
import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from prepare_rocks import OUT, W, H, load_labels, build_truth, overlap, SAME_ROCK
from rock_net import STRIDE

SCALE = 2 / 3            # the detector works at 1291 x 811
CROP = 640               # training looks at random pieces of this size


def load_rows():
    with open(os.path.join(OUT, "images.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("exposure_ms", "labelled", "stray_light", "best_exposure", "train", "test"):
            r[k] = int(r[k])
    return rows


def key(r):
    return r["terrain"], r["pos"], r["cam"], r["sun"], r["folder_light"], r["exposure_ms"]


def add_boxes(rows):
    """own: rocks a person marked in this light. unseen: real rocks that nobody marked here."""
    labels, _ = load_labels()
    truth, _ = build_truth(labels)
    none = np.zeros((0, 4))
    for r in rows:
        r["own"] = labels.get(key(r), none)
        r["all"] = truth.get((r["terrain"], r["pos"], r["cam"]), none)
        ov = overlap(r["all"], r["own"])
        r["unseen"] = r["all"][ov.max(axis=1) < SAME_ROCK] if ov.size else r["all"]
    return rows


def read_image(r):
    im = cv2.imread(os.path.join(OUT, "images", r["name"] + ".jpg"), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(r["name"])
    return im


def make_target(own, unseen, size):
    n = size // STRIDE
    heat, ignore = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    has, box = np.zeros((n, n), np.float32), np.zeros((4, n, n), np.float32)
    gy, gx = np.mgrid[:n, :n]
    for x0, y0, x1, y1 in unseen:
        # a real rock that nobody marked: neither right nor wrong, so do not learn from it
        ignore[int(y0 // STRIDE):int(y1 // STRIDE) + 1, int(x0 // STRIDE):int(x1 // STRIDE) + 1] = 1
    for x0, y0, x1, y1 in own:
        cx, cy, w, h = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE, (x1 - x0) / STRIDE, (y1 - y0) / STRIDE
        i, j = min(int(cy), n - 1), min(int(cx), n - 1)
        blob = np.exp(-((gx - j) ** 2 / (2 * max(w / 6, 0.7) ** 2) + (gy - i) ** 2 / (2 * max(h / 6, 0.7) ** 2)))
        heat = np.maximum(heat, blob.astype(np.float32))
        has[i, j] = 1
        box[:, i, j] = cx - j - 0.5, cy - i - 0.5, np.log(max(w, 0.2)), np.log(max(h, 0.2))
    return dict(heat=heat[None], ignore=ignore[None], has=has[None], box=box)


class RockCrops(Dataset):
    def __init__(self, rows, crop=CROP):
        self.rows, self.crop = rows, crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r, n = self.rows[idx], self.crop
        rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,))))
        im = read_image(r)
        s = SCALE * float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))
        # aim most pieces at a rock, the rest anywhere
        if len(r["own"]) and rng.random() < 0.8:
            b = r["own"][rng.integers(len(r["own"]))]
            cx, cy = (b[0] + b[2]) / 2 * s, (b[1] + b[3]) / 2 * s
            ox, oy = cx - rng.uniform(0.1, 0.9) * n, cy - rng.uniform(0.1, 0.9) * n
        else:
            ox, oy = rng.uniform(-0.1, 1) * (W * s - n), rng.uniform(-0.1, 1) * (H * s - n)
        flip = rng.random() < 0.5
        M = np.array([[-s, 0, n - 1 + ox], [0, s, -oy]]) if flip else np.array([[s, 0, -ox], [0, s, -oy]])
        a = cv2.warpAffine(im, M, (n, n), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        a = a.astype(np.float32) / 255

        # different brightness, contrast and camera noise, so it does not learn one lamp
        a = a ** float(np.exp(rng.uniform(-0.5, 0.5)))
        a = (a - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1)
        if rng.random() < 0.5:
            a = a + rng.normal(0, rng.uniform(0.01, 0.08), a.shape)
        a = np.clip(a, 0, 1).astype(np.float32)

        def place(b):
            if not len(b):
                return b, b
            q = b * s - [ox, oy, ox, oy]
            if flip:
                q = np.c_[n - 1 - q[:, 2], q[:, 1], n - 1 - q[:, 0], q[:, 3]]
            c = np.clip(q, 0, n - 1)
            part = np.prod(c[:, 2:] - c[:, :2], axis=1) / np.prod(q[:, 2:] - q[:, :2], axis=1)
            return c[part >= 0.4], c[(part > 0) & (part < 0.4)]     # mostly cut off: do not learn from it
        own, cut = place(r["own"])
        unseen, cut2 = place(r["unseen"])
        t = make_target(own, np.concatenate([cut, unseen, cut2]), n)
        return torch.from_numpy(a[None]), {k: torch.from_numpy(v) for k, v in t.items()}


def full_image(r):
    im = cv2.resize(read_image(r), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(im.astype(np.float32) / 255)[None, None]