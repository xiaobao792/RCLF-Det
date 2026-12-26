import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class ChannelScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1, width, 1, 1))

    def forward(self, x):
        return x * self.scale


class ChannelNorm(nn.LayerNorm):
    def __init__(self, width):
        super().__init__(width, bias=False)

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = ((x * x).mean(1, keepdim=True) - mean * mean).clamp_min(0)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * self.weight.view(1, -1, 1, 1)


class PolynomialCell(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.preprocess0 = ChannelScale(width)
        self.preprocess1 = ChannelScale(width)
        self.postprocess = ChannelNorm(width)
        self.ops = nn.ModuleList()

        def spatial(dilation=1):
            return nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation,
                             groups=width, bias=False)

        def pointwise():
            return nn.Conv2d(width, width, 1, bias=False)

        for _ in range(3):
            first, left, right = pointwise(), spatial(2), spatial()
            merge = nn.Sequential(spatial(), pointwise(), ChannelNorm(width))
            for layer in (merge[0], merge[1], first, left, right):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            expand = nn.Conv2d(width, width * 2, 1, bias=False)
            reduce = pointwise()
            for layer in (reduce, expand):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            self.ops.extend([first, left, right, merge, expand,
                             nn.Sequential(ChannelNorm(width), reduce)])
        ratios = torch.tensor([0.5, 0.5, 0.25, 0.125, 0.0625, 0.03125])
        self.skip_weight = nn.Parameter((-ratios / (ratios - 1)).log())

    def _evaluate(self, a, b):
        state = self.postprocess(self.preprocess0(a) + self.preprocess1(b))
        ratios = self.skip_weight.sigmoid()
        for i in range(3):
            k = i * 6
            x = self.ops[k](state)
            product = self.ops[k + 1](x) * self.ops[k + 2](x).flip(1)
            state = self.ops[k + 3](product) * ratios[i] + state
            high, low = self.ops[k + 4](state).chunk(2, 1)
            state = self.ops[k + 5](high * low) * ratios[i + 1] + state
        return state

    def forward(self, a, b, *, retry=False):
        out = self._evaluate(a, b)
        if retry or torch.isfinite(out).all():
            return out
        dtype = out.dtype
        del out
        if not all(torch.isfinite(x).all() for x in (a, b, *self.parameters())):
            raise FloatingPointError("Nonfinite APF input or parameter")
        with torch.autocast(device_type=a.device.type, enabled=False):
            params = {name: p.float() for name, p in self.named_parameters()}
            out = torch.func.functional_call(self, params, (a.float(), b.float()),
                                             {"retry": True}).to(dtype)
        if not torch.isfinite(out).all():
            raise FloatingPointError("APF output still nonfinite after one FP32 retry")
        return out


class PostConcatCell(nn.Module):
    def __init__(self, channels, width, spatial):
        super().__init__()
        self.proj_in = nn.Conv2d(channels, 2 * width, 1, bias=False)
        self.cell = PolynomialCell(width)
        self.proj_out = nn.Conv2d(width, channels, 1, bias=False)
        self.checkpoint = False

    def _branch(self, value):
        a, b = self.proj_in(value).chunk(2, 1)
        return self.proj_out(self.cell(a, b))

    def forward(self, value):
        if self.checkpoint and self.training and torch.is_grad_enabled():
            return value + checkpoint(self._branch, value, use_reentrant=False)
        return value + self._branch(value)
