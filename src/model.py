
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
        weights = self.attention(x)
        return x * weights


class SuperResolutionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.spectral_attention = SpectralAttention(10)

        self.features = nn.Sequential(
            nn.Conv2d(10, 32, 3, padding=1),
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
        x = self.spectral_attention(x)
        x = self.features(x)
        x = self.upsample(x)
        return self.output(x)


if __name__ == "__main__":
    model = SuperResolutionModel()

    image = torch.rand(1, 10, 32, 32)
    result = model(image)

    print("Spectral Attention Model working!")
    print("Input shape:", image.shape)
    print("Output shape:", result.shape)
