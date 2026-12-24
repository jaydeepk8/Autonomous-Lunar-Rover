import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.ops import nms

STRIDE = 4               # one map cell covers 4 x 4 pixels, fine enough for small rocks
MEAN, STD = 0.449, 0.226 # brightness statistics the backbone was trained with


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class RockNet(nn.Module):
    def __init__(self, width=128, pretrained=True):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.stages = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.side = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512)])
        self.mix = nn.ModuleList([block(width, width) for _ in range(3)])
        self.centre = nn.Sequential(block(width, 64), nn.Conv2d(64, 1, 1))
        self.box = nn.Sequential(block(width, 64), nn.Conv2d(64, 4, 1))
        nn.init.constant_(self.centre[-1].bias, -4.6)   # start by saying "no rock" almost everywhere
        self.freeze_norm = pretrained

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_norm:                   # keep the backbone's own statistics
            for part in (self.stem, self.stages):
                for m in part.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
        return self

    def forward(self, x):
        x = self.stem(((x - MEAN) / STD).expand(-1, 3, -1, -1))
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        # coarse layers see big rocks and context, fine layers see edges; add them together
        y = self.side[3](feats[3])
        for i in (2, 1, 0):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="nearest") + self.side[i](feats[i])
            y = self.mix[i](y)
        return self.centre(y), self.box(y)


def loss_fn(centre, box, target):
    """target: heat (B,1,h,w), ignore (B,1,h,w), box (B,4,h,w), has (B,1,h,w)"""
    p = torch.sigmoid(centre.float()).clamp(1e-4, 1 - 1e-4)
    heat, has = target["heat"], target["has"]
    n = has.sum().clamp(min=1)
    # wrong cells count more than easy ones; cells next to a centre are punished less
    hit = -((1 - p) ** 2 * torch.log(p) * has).sum()
    miss = -((1 - heat) ** 4 * p ** 2 * torch.log(1 - p) * (1 - has) * (1 - target["ignore"])).sum()
    size = (F.smooth_l1_loss(box.float(), target["box"], reduction="none", beta=0.1) * has).sum()
    return (hit + miss) / n, size / n


@torch.no_grad()
def find_rocks(net, images, scale, limit=0.05, top=200, same=0.55):
    """images (B,1,H,W) in 0..1. Returns boxes in full-size pixels and scores for each image."""
    h, w = images.shape[-2:]
    pad = (0, -w % 32, 0, -h % 32)
    centre, box = net(F.pad(images, pad))
    heat = torch.sigmoid(centre.float())
    heat = heat * (heat == F.max_pool2d(heat, 3, 1, 1))      # keep only the peaks
    out = []
    for k in range(len(images)):
        s, i = heat[k, 0].flatten().topk(min(top, heat[k, 0].numel()))
        i = i[s > limit]
        s = s[s > limit]
        gy, gx = i // heat.shape[-1], i % heat.shape[-1]
        dx, dy, lw, lh = box[k].float()[:, gy, gx]
        cx, cy = (gx + 0.5 + dx) * STRIDE, (gy + 0.5 + dy) * STRIDE
        bw, bh = lw.clamp(-2, 6).exp() * STRIDE, lh.clamp(-2, 6).exp() * STRIDE
        b = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)
        b[:, 0::2] = b[:, 0::2].clamp(0, w)
        b[:, 1::2] = b[:, 1::2].clamp(0, h)
        keep = nms(b, s, same)
        out.append(((b[keep] / scale).cpu().numpy(), s[keep].cpu().numpy()))
    return out