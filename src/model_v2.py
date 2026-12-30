
import torch
import torch.nn as nn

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


class SuperResolutionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = SpectralAttention(5)

        self.features = nn.Sequential(
            nn.Conv2d(5, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )

        self.upsample = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.PixelShuffle(2)
        )

        self.output = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x):
        x = self.attention(x)
        x = self.features(x)
        x = self.upsample(x)
        return self.output(x)
