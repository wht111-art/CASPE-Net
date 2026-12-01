import torch
import torch.nn as nn


class StripPooling(nn.Module):
    """Strip Pooling: captures long-range context along horizontal and vertical strips."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        n, c, h, w = x.shape
        pool_h = nn.AdaptiveAvgPool2d((h, 1))(x)
        pool_w = nn.AdaptiveAvgPool2d((1, w))(x)
        out = self.sigmoid(self.conv(pool_h + pool_w))
        return x * out
