import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv


class GroupAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.groups = 32
        width = channels // self.groups
        self.agp = nn.AdaptiveAvgPool2d(1)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(width, width)
        self.conv1x1 = nn.Conv2d(width, width, 1)
        self.conv3x3 = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        n, c, h, w = x.shape
        groups = x.reshape(n * self.groups, -1, h, w)
        axes = torch.cat((self.pool_h(groups), self.pool_w(groups).transpose(2, 3)), 2)
        rows, cols = self.conv1x1(axes).split((h, w), 2)
        a = self.gn(groups * rows.sigmoid() * cols.transpose(2, 3).sigmoid())
        b = self.conv3x3(groups)

        def cross(u, v):
            scores = self.agp(u).flatten(2).transpose(1, 2).softmax(-1)
            return scores @ v.flatten(2)

        mask = (cross(a, b) + cross(b, a)).reshape(-1, 1, h, w)
        return (groups * mask.sigmoid()).reshape(n, c, h, w)


class ResponseMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        features = torch.cat((x.mean(1, keepdim=True), x.max(1, keepdim=True).values), 1)
        return self.conv1(features).sigmoid()


class Coordinates(nn.Module):
    def forward(self, x):
        n, _, h, w = x.shape
        row = (torch.arange(h).float() / (h - 1) * 2 - 1).view(1, 1, h, 1)
        col = (torch.arange(w).float() / (w - 1) * 2 - 1).view(1, 1, 1, w)
        return torch.cat((x, row.expand(n, 1, h, w).to(x), col.expand(n, 1, h, w).to(x)), 1)


class HDown(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.sp = ResponseMask()
        self.sq = nn.Conv2d(c2, 1, 1)
        self.max = nn.MaxPool2d(3, 2, 1)
        self.addcoords = Coordinates()
        self.cv1 = Conv(c1 + 2, c2, 1)
        self.conv = Conv(c2 // 2, c2 // 2, 3, 2)
        self.ema = GroupAttention(c2)


class ShallowAlignment(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depth_conv = nn.Conv2d(channels, channels, 3, 2, 1, groups=channels, bias=False)
        self.point_conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


def build_alignment(c1, c2, c3):
    for width in (c1, c2, c3):
        nn.Conv2d(width, 1, 1)
    nn.Conv1d(1, 1, 3, padding=1, bias=False)
    ResponseMask()
    down = ShallowAlignment(c3)
    nn.Conv2d(c1, c2, 1)
    nn.Conv2d(c3, c2, 1)
    return down
