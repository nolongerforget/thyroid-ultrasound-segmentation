"""Small U-Net adapted from haifangong/TRFE-Net's MIT-licensed model/unet.py.

The encoder/decoder topology and DoubleConv are adapted from that repository.
Changes: configurable base width (16 rather than 64), optional additive skip
attention gates, and device-independent operation. This is not an exact
reproduction of the original Attention U-Net training protocol.
Upstream code and its complete MIT license are retained under reference/.
"""
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """Additive spatial gate conditioned on the decoder and encoder features.

    Inspired by Oktay et al., https://arxiv.org/abs/1804.03999.
    Both tensors are already at the same resolution after transposed convolution.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 2)
        self.skip = nn.Conv2d(channels, hidden, 1)
        self.gate = nn.Conv2d(channels, hidden, 1)
        self.score = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, skip, decoder):
        return skip * self.score(self.skip(skip) + self.gate(decoder))


class SmallUNet(nn.Module):
    def __init__(self, base=16, attention=False):
        super().__init__()
        widths = [base * 2 ** i for i in range(5)]
        self.encoder = nn.ModuleList([DoubleConv(3, widths[0])] +
                                     [DoubleConv(widths[i - 1], widths[i]) for i in range(1, 5)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)
                                 for i in range(4, 0, -1)])
        self.decoder = nn.ModuleList([DoubleConv(2 * widths[i], widths[i]) for i in range(3, -1, -1)])
        self.output = nn.Conv2d(base, 1, 1)
        # Initialize shared layers before allocating attention, so the same seed
        # gives the baseline and attention models identical common-layer weights.
        self.apply(self.initialize)
        self.attention = attention
        self.gates = nn.ModuleList([AttentionGate(widths[i]) for i in range(3, -1, -1)]) if attention else None

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError('Height and width must be divisible by 16.')
        features = []
        for index, block in enumerate(self.encoder):
            x = block(x if index == 0 else self.pool(x))
            features.append(x)
        for index, (up, block) in enumerate(zip(self.up, self.decoder)):
            x = up(x)
            skip = features[-2 - index]
            if self.attention:
                skip = self.gates[index](skip, x)
            x = block(torch.cat([x, skip], dim=1))
        return self.output(x)
