# turns the trained rock detectors into files that other chips can run, and checks what that costs

import argparse
import os
import sys
import time
import warnings
import logging
import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

from prepare_rocks import GROUPS
from rock_net import NETS, pad_photo
from rock_data import add_boxes, full_image, load_rows
from train_rocks import load_model, model_path, score, split

LEARN_RANGE = 60             # training photos used to choose the 8-bit number ranges
SPEED_RUNS = 8

# layers that nearly every AI chip and its converter support
COMMON = {"Conv", "Relu", "Clip", "Add", "MaxPool", "Resize", "Sub", "Div", "Mul"}


class Runner:
    """Lets the scoring code use an ONNX file as if it was the original network."""

    def __init__(self, path, threads=0):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.log_severity_level = 3
        self.run = ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"])

    def eval(self):
        return self

    def __call__(self, x):
        return [torch.from_numpy(v) for v in self.run.run(None, {"photo": x.numpy()})]


class Photos(CalibrationDataReader):
    def __init__(self, rows):
        self.left = iter(rows)

    def get_next(self):
        r = next(self.left, None)
        return None if r is None else {"photo": pad_photo(full_image(r)).numpy()}


def merge_norm(net):
    """Batch norm is only a scale and a shift once training is over, so fold it into the layer before it."""
    for part in net.modules():
        kids = list(part.named_children())
        for (_, a), (name, b) in zip(kids, kids[1:]):
            if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                f = fuse_conv_bn_eval(a, b)
                a.weight, a.bias = f.weight, f.bias
                setattr(part, name, nn.Identity())
        # inside the ready-made ResNet blocks the pairs are named conv1 and bn1
        for i in (1, 2):
            a, b = getattr(part, f"conv{i}", None), getattr(part, f"bn{i}", None)
            if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                f = fuse_conv_bn_eval(a, b)
                a.weight, a.bias = f.weight, f.bias
                setattr(part, f"bn{i}", nn.Identity())
    return net


def work(net, x):
    """Multiply-and-add steps, counted as two operations each, in billions."""
    total, hooks = [0], []

    def count(m, _, out):
        total[0] += 2 * out.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(count))
    with torch.no_grad():
        net(x)
    for h in hooks:
        h.remove()
    return total[0] / 1e9


def make_files(net, x, train, path32, path8):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(net, (x,), path32, input_names=["photo"], output_names=["centre", "box"],
                          opset_version=18, dynamo=True, external_data=False, verbose=False)
    onnx.checker.check_model(path32)
    # an even mix of sunlit and headlight photos sets the number ranges
    pick = []
    for lit in ("sun", "headlights"):
        part = [r for r in train if r["state"] == lit]
        pick += [part[i] for i in np.linspace(0, len(part) - 1, min(LEARN_RANGE // 2, len(part))).astype(int)]
    quantize_static(path32, path8, Photos(pick), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, reduce_range=False,
                    calibrate_method=CalibrationMethod.MinMax,
                    extra_options=dict(CalibMovingAverage=True))


def one_core(path, x):
    run = Runner(path, threads=1)
    run(x)
    t = []
    for _ in range(SPEED_RUNS):
        t0 = time.perf_counter()
        run(x)
        t.append(time.perf_counter() - t0)
    return float(np.median(t)) * 1000


def summary(res, state, limit):
    part = [q for q in res if q["row"]["state"] == state]
    found, seen = np.concatenate([q["found"] for q in part]), np.concatenate([q["seen"] for q in part])
    hit = (found[seen] >= limit).mean() if seen.any() else np.nan
    return hit, np.mean([(q["false"] >= limit).sum() for q in part])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="pilot", choices=["pilot", *GROUPS])
    ap.add_argument("--nets", nargs="+", default=list(NETS), choices=NETS)
    ap.add_argument("--limit", type=float, default=0.4)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")     # the exporter may print symbols Windows cannot show
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train, test, _ = split(add_boxes(load_rows()), a.group)
    test = [r for r in test if r["state"] != "dark"]
    x = pad_photo(full_image(test[0]))
    print(f"\nphoto given to the network: {x.shape[-1]} x {x.shape[-2]}, one grey channel")
    print(f"tested on {len(test)} photos from terrains the network never saw, rocks a person could see, "
          f"score {a.limit}\n")
    print(f"  {'':<22s}{'numbers':>9s}{'work':>9s}{'file':>9s}{'one core':>10s}"
          f"{'sunlight':>18s}{'headlights':>18s}")
    print(f"  {'':<22s}{'million':>9s}{'billion':>9s}{'MB':>9s}{'ms':>10s}"
          f"{'found   false':>18s}{'found   false':>18s}")

    odd = {}
    for kind in a.nets:
        path = model_path(a.group, kind)
        if not os.path.exists(path):
            print(f"  {kind}: not trained yet, skipped")
            continue
        net = load_model(a.group, kind, "cpu")
        params, ops = sum(p.numel() for p in net.parameters()) / 1e6, work(net, x)
        res, _ = score(net.to(dev), test, dev)
        net = merge_norm(net.cpu())
        path32, path8 = path.replace(".pt", ".onnx"), path.replace(".pt", "_8bit.onnx")
        make_files(net, x, train, path32, path8)
        odd[kind] = {n.op_type for n in onnx.load(path32).graph.node} - COMMON - {"Constant"}

        lines = [("PyTorch", None, res)]
        lines += [(name, p, score(Runner(p), test, "cpu")[0]) for name, p in (("32-bit", path32), ("8-bit", path8))]
        for name, p, r in lines:
            size = f"{os.path.getsize(p) / 1e6:9.1f}{one_core(p, x):10.0f}" if p else f"{'':>9s}{'':>10s}"
            cells = "".join(f"{h:10.1%}{f:8.1f}" for h, f in (summary(r, s, a.limit) for s in ("sun", "headlights")))
            first = f"{params:9.2f}{ops:9.1f}" if p is None else f"{'':>18s}"
            print(f"  {kind + ' ' + name:<22s}{first}{size}{cells}", flush=True)
        print()

    for kind, layers in odd.items():
        print(f"  {kind}: " + ("only common layers" if not layers else f"check these layers: {', '.join(sorted(layers))}"))
    print(f"\n  files are in {os.path.dirname(model_path(a.group, 'heavy'))}")
    print("  false = false alarms per photo\n")


if __name__ == "__main__":
    main()