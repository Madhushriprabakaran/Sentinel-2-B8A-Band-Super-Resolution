
import torch
import torch.nn.functional as F
import numpy as np

from model import SuperResolutionModel
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

# Load patches
inputs = []
targets = []

for i in range(204):
    inputs.append(np.load(f"dataset/patches/input_{i}.npy"))
    targets.append(np.load(f"dataset/patches/target_{i}.npy"))

inputs = torch.tensor(np.array(inputs), dtype=torch.float32) / 20000
targets = torch.tensor(np.array(targets), dtype=torch.float32) / 20000

inputs = F.interpolate(inputs, size=(32, 32), mode="area")
targets = targets.unsqueeze(1)

# Recreate validation split
dataset = torch.utils.data.TensorDataset(inputs, targets)

train_data, val_data = torch.utils.data.random_split(
    dataset, [183, 21],
    generator=torch.Generator().manual_seed(42)
)

# Load trained model
model = SuperResolutionModel()
model.load_state_dict(
    torch.load("models/b8a_model.pth", map_location="cpu")
)
model.eval()

psnr_model = []
ssim_model = []
psnr_baseline = []
ssim_baseline = []

with torch.no_grad():
    for x, y in val_data:
        x = x.unsqueeze(0)
        y = y.squeeze().numpy()

        # Model reconstruction
        output = model(x).clamp(0, 1)
        result = output.squeeze().numpy()

        # Bicubic baseline using B8A input channel
        baseline = F.interpolate(
            x[:, 9:10],
            size=(64, 64),
            mode="bicubic",
            align_corners=False
        ).clamp(0, 1).squeeze().numpy()

        psnr_model.append(
            peak_signal_noise_ratio(y, result, data_range=1)
        )
        ssim_model.append(
            structural_similarity(y, result, data_range=1)
        )

        psnr_baseline.append(
            peak_signal_noise_ratio(y, baseline, data_range=1)
        )
        ssim_baseline.append(
            structural_similarity(y, baseline, data_range=1)
        )

print("MODEL PSNR:", np.mean(psnr_model))
print("MODEL SSIM:", np.mean(ssim_model))
print("BICUBIC PSNR:", np.mean(psnr_baseline))
print("BICUBIC SSIM:", np.mean(ssim_baseline))
