import torch
from torch import nn


class ConcatCellAligned(nn.Module):
    def __init__(self, down):
        super().__init__()
        self.down = down
        self.poly_refine = nn.Identity()

    def forward(self, sources):
        deep, current, shallow = sources
        features = torch.cat((deep, current, self.down(shallow)), dim=1)
        return self.poly_refine(features)
