# trains our rock detector and scores it on terrains it has never seen

import argparse
import os
import sys
import time
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from prepare_rocks import STORE, GROUPS, overlap
from rock_net import NETS, make_net, loss_fn, teacher_loss, find_rocks
from rock_data import SCALE, RockCrops, add_boxes, full_image, load_rows

MODELS = os.path.join(STORE, "models")
HEADLIGHT_SHARE = 0.25       # headlight photos are few, so they are shown more often
MATCH = 0.3                  # overlap needed to say a box is on the rock
LIMITS = (0.2, 0.3, 0.4, 0.5, 0.6)


def split(rows, group):
    # pilot: groups C and D teach, B checks, A stays untouched while we are still changing things
    teach = ("C", "D") if group == "pilot" else [g for g in GROUPS if g != group]
    check = "B" if group == "pilot" else group
    train = [r for r in rows if r["train"] and r["group"] in teach]
    test = [r for r in rows if r["test"] and r["best_exposure"] and r["group"] == check]
    empty = [r for r in rows if r["test"] and r["best_exposure"] and r["group"] == "none"]
    return train, test, empty


def make_loader(rows, batch, workers, steps=None, crop=None):
    head = np.array([r["state"] == "headlights" for r in rows])
    w = np.where(head, HEADLIGHT_SHARE / max(head.sum(), 1), (1 - HEADLIGHT_SHARE) / max((~head).sum(), 1))
    n = steps * batch if steps else len(rows)
    data = RockCrops(rows, crop) if crop else RockCrops(rows)
    return DataLoader(data, batch, sampler=WeightedRandomSampler(w.tolist(), n), num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0, drop_last=True)


def model_path(group, kind):
    return os.path.join(MODELS, f"rocks_{group}.pt" if kind == "heavy" else f"rocks_{group}_{kind}.pt")


def load_model(group, kind, dev):
    path = model_path(group, kind)
    if not os.path.exists(path):
        sys.exit(f"{path} not found, train it first")
    net = make_net(kind, pretrained=False)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(dev).eval()


def one_step(net, opt, scaler, batch, dev, teacher=None):
    x, t = batch
    x = x.to(dev, non_blocking=True)
    t = {k: v.to(dev, non_blocking=True) for k, v in t.items()}
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        centre, box = net(x)
        if teacher is not None:
            with torch.no_grad():
                t_centre, t_box = teacher(x)
    find, size = loss_fn(centre, box, t)
    total = find + size
    if teacher is not None:
        total = total + sum(teacher_loss(centre, box, t_centre, t_box))
    opt.zero_grad(set_to_none=True)
    scaler.scale(total).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    scaler.step(opt)
    scaler.update()
    return float(find.detach()), float(size.detach())


def make_training(kind, pretrained, dev, lr, total):
    net = make_net(kind, pretrained).to(dev)
    ids = {id(q) for q in net.eyes()}
    new = [q for q in net.parameters() if id(q) not in ids]
    parts, rates = [dict(params=new, lr=lr)], [lr]
    if ids:                                      # the ready-made part learns ten times slower than ours
        parts, rates = [dict(params=net.eyes(), lr=lr / 10), *parts], [lr / 10, lr]
    opt = torch.optim.AdamW(parts, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rates, total_steps=total + 1, pct_start=0.1)
    return net, opt, plan, torch.amp.GradScaler(dev, enabled=dev == "cuda")


def judge(boxes, scores, r):
    """Which real rocks were found, and how many boxes are on no rock at all."""
    rocks = r["all"]
    found = np.zeros(len(rocks))                 # best score that landed on each rock
    ov = overlap(boxes, rocks)
    on_label = overlap(boxes, r["own"]).max(axis=1, initial=0) >= MATCH if len(boxes) else np.zeros(0, bool)
    false = []
    for i in np.argsort(-scores):
        free = np.where(found == 0, ov[i], 0) if len(rocks) else np.zeros(0)
        if free.size and free.max() >= MATCH:
            found[free.argmax()] = scores[i]
        elif not on_label[i]:
            false.append(scores[i])
    seen = np.ones(len(rocks), bool)
    if len(r["unseen"]):
        seen = ~(rocks[:, None] == r["unseen"][None]).all(axis=2).any(axis=1)
    return found, seen, np.array(false)


def score(net, rows, dev, scale=SCALE):
    net.eval()
    res, ms = [], []
    for r in rows:
        x = full_image(r).to(dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            boxes, scores = find_rocks(net, x, scale)[0]
        ms.append((time.perf_counter() - t0) * 1000)
        found, seen, false = judge(boxes, scores, r)
        res.append(dict(row=r, boxes=boxes, scores=scores, found=found, seen=seen, false=false))
    return res, ms


def pct(a, limit):
    return f"{(a >= limit).mean():6.1%}" if a.size else "     -"


def table(res, empty):
    print(f"\n  {'':<11s} {'rocks a person could see':^26s} {'all real rocks':^20s} {'false alarms':>13s}")
    for state in ("sun", "headlights", "dark"):
        part = [q for q in res if q["row"]["state"] == state]
        if not part:
            continue
        f = np.concatenate([q["found"] for q in part])
        s = np.concatenate([q["seen"] for q in part])
        print(f"  {state} ({len(part)} photos)")
        for lim in LIMITS:
            bad = np.mean([(q["false"] >= lim).sum() for q in part])
            left = f"{pct(f[s], lim)} of {s.sum():4d}" if state != "dark" else "-"
            print(f"    score {lim:.1f}  {left:^26s} {pct(f, lim) + f' of {f.size:4d}':^20s} {bad:6.1f} a photo")
    if empty:
        print(f"  no rocks at all, terrain 6 ({len(empty)} photos)")
        for lim in LIMITS:
            bad = np.mean([(q["false"] >= lim).sum() for q in empty])
            print(f"    score {lim:.1f}  {'':^26s} {'':^20s} {bad:6.1f} a photo")
    print()


def picture(res, path, limit=0.3):
    tiles = []
    for state in ("sun", "headlights", "dark"):
        part = [q for q in res if q["row"]["state"] == state]
        picks = {}
        for q in part:
            picks.setdefault(q["row"]["terrain"], q)
        row = []
        for q in list(picks.values())[:3]:
            im = cv2.cvtColor((full_image(q["row"])[0, 0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            for b, f in zip(q["row"]["all"] * SCALE, q["found"]):
                c = (0, 200, 90) if f >= limit else (40, 40, 230)
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 3)
            for b, s in zip(q["boxes"] * SCALE, q["scores"]):
                if s >= limit:
                    cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 255), 1)
            cv2.putText(im, f"Terrain {int(q['row']['terrain'])}: {state}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2, cv2.LINE_AA)
            row.append(cv2.resize(im, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
        while row and len(row) < 3:
            row.append(np.zeros_like(row[0]))
        if row:
            tiles.append(np.hstack(row))
    os.makedirs("figures", exist_ok=True)
    cv2.imwrite(path, np.vstack(tiles))
    print(f"  wrote {path}   (green: found, red: missed, yellow: the detector's own boxes)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="pilot", choices=["pilot", *GROUPS])
    ap.add_argument("--net", default="heavy", choices=NETS, help="mobile and slim are the light ones")
    ap.add_argument("--alone", action="store_true", help="train a light one without the heavy one as teacher")
    ap.add_argument("--time", action="store_true", help="short run that only measures speed")
    ap.add_argument("--score", action="store_true", help="score a finished model again, no training")
    ap.add_argument("--epochs", type=int, help="30 for heavy, 60 for the light ones")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=min(6, max((os.cpu_count() or 4) - 2, 0)))
    ap.add_argument("--scratch", action="store_true", help="do not load the ready-made backbone")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    a.epochs = a.epochs or (30 if a.net == "heavy" else 60)

    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cpu" and not a.cpu:
        sys.exit("no GPU found")
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = True
    os.makedirs(MODELS, exist_ok=True)
    final = model_path(a.group, a.net)
    saved = final.replace(".pt", "_unfinished.pt")
    teacher = None
    if a.net != "heavy" and not a.alone and not a.score:
        teacher = load_model(a.group, "heavy", dev).requires_grad_(False)

    rows = add_boxes(load_rows())
    train, test, empty = split(rows, a.group)
    print(f"\n{a.group}, {a.net}{' with the heavy one as teacher' if teacher is not None else ''}: "
          f"{len(train)} photos to learn from (terrains "
          f"{', '.join(sorted({str(int(r['terrain'])) for r in train}, key=int))}), tested on terrains "
          f"{', '.join(sorted({str(int(r['terrain'])) for r in test}, key=int))}")

    if a.time:
        steps = 60
        net, opt, plan, scaler = make_training(a.net, not a.scratch, dev, a.lr, steps)
        net.train()
        t0 = None
        for i, batch in enumerate(make_loader(train, a.batch, a.workers, steps, a.crop)):
            one_step(net, opt, scaler, batch, dev, teacher)
            if i == 19:
                t0 = time.perf_counter()
        step = (time.perf_counter() - t0) / (steps - 20)
        run = step * (len(train) // a.batch) * a.epochs / 60
        _, ms = score(net, test[:20], dev)
        print(f"\n  one training step : {step * 1000:.0f} ms")
        print(f"  this run, {a.epochs} epochs : about {run:.0f} minutes")
        if dev == "cuda":
            print(f"  GPU memory used   : {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
        print(f"  one full photo    : {np.median(ms[3:]):.0f} ms\n")
        return

    if not a.score:
        loader = make_loader(train, a.batch, a.workers, crop=a.crop)
        net, opt, plan, scaler = make_training(a.net, not a.scratch, dev, a.lr, len(loader) * a.epochs)
        begin = 0
        if os.path.exists(saved):
            c = torch.load(saved, map_location=dev, weights_only=True)
            if c["epochs"] == a.epochs and c["batch"] == a.batch:
                net.load_state_dict(c["net"])
                opt.load_state_dict(c["opt"])
                plan.load_state_dict(c["plan"])
                scaler.load_state_dict(c["scaler"])
                begin = c["done"]
                print(f"continuing after epoch {begin}")
        for e in range(begin, a.epochs):
            net.train()
            t0, log = time.time(), []
            for batch in loader:
                log.append(one_step(net, opt, scaler, batch, dev, teacher))
                plan.step()
            find, size = np.mean(log, axis=0)
            print(f"  epoch {e + 1:2d} of {a.epochs}   finding error {find:6.3f}   box error {size:6.3f}   "
                  f"{time.time() - t0:4.0f} s", flush=True)
            if not np.isfinite(find + size):
                sys.exit("training broke (error is not a number), please send me this output")
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(),
                            scaler=scaler.state_dict(), done=e + 1, epochs=a.epochs, batch=a.batch), saved)
        torch.save(net.state_dict(), final)
        if os.path.exists(saved):
            os.remove(saved)
        print(f"  saved {final}")
    else:
        net = load_model(a.group, a.net, dev)

    res, ms = score(net, test, dev)
    res0, _ = score(net, empty, dev)
    table(res, res0)
    print(f"  time for one full photo: {np.median(ms):.0f} ms, slowest {max(ms[1:]):.0f} ms")
    picture(res, f"figures/rock_detector_{a.group}{'' if a.net == 'heavy' else '_' + a.net}.png")


if __name__ == "__main__":
    main()