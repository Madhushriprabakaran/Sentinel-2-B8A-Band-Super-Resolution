
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attention(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x)


class SuperResolutionModelV3(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = SpectralAttention(5)

        self.entry = nn.Sequential(
            nn.Conv2d(5, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.features = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64)
        )

        self.upsample = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 4, 3, padding=1),
            nn.PixelShuffle(2)
        )

        nn.init.zeros_(self.upsample[2].weight)
        nn.init.zeros_(self.upsample[2].bias)

    def forward(self, x):

        baseline = F.interpolate(
            x[:, 4:5],
            scale_factor=2,
            mode="bicubic",
            align_corners=False
        )

        features = self.attention(x)
        features = self.entry(features)
        features = self.features(features)

        residual = self.upsample(features)

        return baseline + residual
