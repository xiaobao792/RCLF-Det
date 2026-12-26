import torch
import torch.nn.functional as F
from torch import nn

from .layers import HDown


class FP32ControlConv(nn.Conv2d):
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.conv2d(x.float(), self.weight.float(), self.bias.float(), padding=1)


class AdaptiveSupportPool(nn.Module):
    def __init__(self, pool, channels):
        super().__init__()
        self.pool = pool
        self.center_weight = nn.Parameter(torch.zeros(channels))
        self.support_weight = nn.Parameter(torch.zeros(channels))
        with torch.random.fork_rng(devices=[]):
            self.readout_head = FP32ControlConv(4, 2, 3, padding=1)
            nn.init.zeros_(self.readout_head.weight)
            nn.init.zeros_(self.readout_head.bias)

    def forward(self, x):
        peak = self.pool(x)
        center = x[:, :, ::2, ::2]
        avg = F.avg_pool2d(x, 3, 2, 1, count_include_pad=False)
        dc = self.center_weight.view(1, -1, 1, 1) * (center - peak)
        da = self.support_weight.view(1, -1, 1, 1) * (avg - peak)
        gap_c, gap_a = peak.float() - center.float(), peak.float() - avg.float()
        scale = peak.float().abs().mean((1, 2, 3), keepdim=True).clamp_min(1e-5)
        features = torch.cat((gap_c.mean(1, True), gap_c.amax(1, True),
                              gap_a.mean(1, True), gap_a.amax(1, True)), 1) / scale
        gates = (2 * self.readout_head(features).sigmoid()).to(x.dtype)
        gc, ga = gates.split(1, 1)
        return peak + (dc * gc + da * ga)


class PolyChannelMix(nn.Module):
    def __init__(self, channels):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.proj_in = nn.Conv2d(channels, 2 * channels, 1, bias=False)
            self.norm = nn.LayerNorm(channels, bias=False)
            self.proj_out = nn.Conv2d(channels, channels, 1, bias=False)
            for conv in (self.proj_in, self.proj_out):
                nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")

    def forward(self, x):
        a, b = self.proj_in(x).chunk(2, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            product = a.float() * b.float()
            mean = product.mean(1, keepdim=True)
            var = (product.square().mean(1, keepdim=True) - mean.square()).clamp_min(0)
            y = (product - mean) * torch.rsqrt(var + self.norm.eps)
            y = y * self.norm.weight.float().view(1, -1, 1, 1)
        return self.proj_out(y.to(self.proj_out.weight.dtype))


class NAPDown(HDown):
    route_left = 0.75
    route_right = 0.25

    def forward(self, x):
        x = self.cv1(self.addcoords(x))
        response = self.sq(x)
        response = response * self.sp(response)
        avg_s = F.avg_pool2d(response, 2, 1)
        max_s = F.max_pool2d(response, 2, 1)
        weight = (max_s.sigmoid() - avg_s.sigmoid()).relu().sigmoid()
        mixed = F.avg_pool2d(x, 2, 1) + F.max_pool2d(x, 2, 1) * weight
        left, right = mixed.chunk(2, 1)
        return self.ema(torch.cat((self.conv(left * self.route_left),
                                   self.max(right * self.route_right)), 1))


def apply_support(model):
    for idx in (3, 5, 7):
        block = model.model[idx]
        block.max = AdaptiveSupportPool(block.max, block.conv.conv.in_channels)


def apply_poly_left(model):
    for idx in (3, 5, 7):
        block = model.model[idx]
        block.conv.act = PolyChannelMix(block.conv.conv.out_channels)
        block.np = sum(p.numel() for p in block.parameters())
