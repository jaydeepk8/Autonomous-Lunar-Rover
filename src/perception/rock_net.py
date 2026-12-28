import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v2, MobileNet_V2_Weights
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

    def eyes(self):
        return [*self.stem.parameters(), *self.stages.parameters()]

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


def light_block(a, b):
    # look around in each channel, then mix the channels; much cheaper than a full 3 x 3 layer
    return nn.Sequential(
        nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(inplace=True),
        nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class PlainBlock(nn.Module):
    """The ResNet building block: two 3 x 3 layers and a shortcut."""

    def __init__(self, a, b, step):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(a, b, 3, step, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.short = nn.Identity() if a == b and step == 1 else nn.Sequential(
            nn.Conv2d(a, b, 1, step, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.relu(self.body(x) + self.short(x))


def mobile_eyes(pretrained):
    f = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None).features
    # our photos have one channel, so add up the three colour filters of the first layer
    old, new = f[0][0], nn.Conv2d(1, 32, 3, 2, 1, bias=False)
    new.weight.data = old.weight.data.sum(dim=1, keepdim=True)
    f[0][0] = new
    return nn.ModuleList([f[:4], f[4:7], f[7:14], f[14:17]]), (24, 32, 96, 160)


def slim_eyes(c=32):
    stem = nn.Sequential(nn.Conv2d(1, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                         nn.MaxPool2d(3, 2, 1), PlainBlock(c, c, 1))
    return nn.ModuleList([
        stem,
        nn.Sequential(PlainBlock(c, 2 * c, 2), PlainBlock(2 * c, 2 * c, 1)),
        nn.Sequential(PlainBlock(2 * c, 4 * c, 2), PlainBlock(4 * c, 4 * c, 1)),
        PlainBlock(4 * c, 6 * c, 2)]), (c, 2 * c, 4 * c, 6 * c)


class LightRockNet(nn.Module):
    """Same idea as RockNet, small enough for a rover, and only layers that most AI chips support."""

    def __init__(self, kind, width=48, pretrained=True):
        super().__init__()
        self.ready_made = kind == "mobile" and pretrained
        self.stages, sizes = mobile_eyes(pretrained) if kind == "mobile" else slim_eyes()
        self.side = nn.ModuleList([nn.Conv2d(c, width, 1) for c in sizes])
        self.mix = nn.ModuleList([light_block(width, width) for _ in range(3)])
        self.centre = nn.Sequential(light_block(width, width), nn.Conv2d(width, 1, 1))
        self.box = nn.Sequential(light_block(width, width), nn.Conv2d(width, 4, 1))
        nn.init.constant_(self.centre[-1].bias, -4.6)

    def eyes(self):
        return list(self.stages.parameters()) if self.ready_made else []

    def train(self, mode=True):
        super().train(mode)
        if mode and self.ready_made:
            for m in self.stages.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        x = (x - MEAN) / STD
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        y = self.side[3](feats[3])
        for i in (2, 1, 0):
            y = self.mix[i](F.interpolate(y, scale_factor=2.0, mode="nearest") + self.side[i](feats[i]))
        return self.centre(y), self.box(y)


NETS = ("heavy", "mobile", "slim")


def make_net(kind, pretrained=True):
    return RockNet(pretrained=pretrained) if kind == "heavy" else LightRockNet(kind, pretrained=pretrained)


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


def teacher_loss(centre, box, t_centre, t_box):
    """Copy the teacher: how sure it is in every cell, and its boxes where it is fairly sure."""
    want = torch.sigmoid(t_centre.float())
    n = want.sum().clamp(min=1)
    gap = (torch.sigmoid(centre.float()) - want).abs()
    find = (gap ** 2 * F.binary_cross_entropy_with_logits(centre.float(), want, reduction="none")).sum()
    sure = want * (want > 0.3)
    size = (F.smooth_l1_loss(box.float(), t_box.float(), reduction="none", beta=0.1) * sure).sum()
    return find / n, size / sure.sum().clamp(min=1)


def pad_photo(images):
    h, w = images.shape[-2:]
    return F.pad(images, (0, -w % 32, 0, -h % 32))


@torch.no_grad()
def find_rocks(net, images, scale, **options):
    """images (B,1,H,W) in 0..1. Returns boxes in full-size pixels and scores for each image."""
    centre, box = net(pad_photo(images))
    return read_map(centre, box, images.shape[-2:], scale, **options)


def read_map(centre, box, size, scale, limit=0.05, top=200, same=0.55):
    """Turns the network's two maps into boxes. Plain arithmetic, so it can run on any small CPU."""
    h, w = size
    heat = torch.sigmoid(centre.float())
    heat = heat * (heat == F.max_pool2d(heat, 3, 1, 1))      # keep only the peaks
    out = []
    for k in range(len(heat)):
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