
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from model_v2 import SuperResolutionModel

inputs = []
targets = []

for i in range(204):
    inputs.append(np.load(f"dataset/patches_v2/input_{i}.npy"))
    targets.append(np.load(f"dataset/patches_v2/target_{i}.npy"))

X = torch.tensor(np.array(inputs), dtype=torch.float32) / 30000
Y = torch.tensor(np.array(targets), dtype=torch.float32) / 30000
Y = Y.unsqueeze(1)

dataset = TensorDataset(X, Y)

train_data, val_data = random_split(
    dataset, [183, 21],
    generator=torch.Generator().manual_seed(42)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SuperResolutionModel().to(device)
model.load_state_dict(
    torch.load("models/b8a_model_v2.pth", map_location=device)
)
model.eval()

model_scores = []
bicubic_scores = []

with torch.no_grad():
    for x, y in val_data:
        x = x.unsqueeze(0).to(device)
        y = y.squeeze(0).numpy()

        prediction = model(x).squeeze().cpu().numpy()
        bicubic = F.interpolate(
            x[:, 4:5],
            size=(64, 64),
            mode="bicubic",
            align_corners=False
        ).squeeze().cpu().numpy()

        prediction = np.clip(prediction, 0, 1)
        bicubic = np.clip(bicubic, 0, 1)

        model_scores.append((
            peak_signal_noise_ratio(y, prediction, data_range=1.0),
            structural_similarity(y, prediction, data_range=1.0)
        ))

        bicubic_scores.append((
            peak_signal_noise_ratio(y, bicubic, data_range=1.0),
            structural_similarity(y, bicubic, data_range=1.0)
        ))

print("MODEL PSNR:", np.mean([s[0] for s in model_scores]))
print("MODEL SSIM:", np.mean([s[1] for s in model_scores]))

print("BICUBIC PSNR:", np.mean([s[0] for s in bicubic_scores]))
print("BICUBIC SSIM:", np.mean([s[1] for s in bicubic_scores]))
