
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, random_split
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

_, val_data = random_split(
    dataset, [183, 21],
    generator=torch.Generator().manual_seed(42)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SuperResolutionModel().to(device)
model.load_state_dict(
    torch.load("models/b8a_model_v2.pth", map_location=device)
)
model.eval()

x, y = val_data[0]

with torch.no_grad():
    prediction = model(x.unsqueeze(0).to(device))
    bicubic = F.interpolate(
        x[4:5].unsqueeze(0).to(device),
        size=(64, 64),
        mode="bicubic",
        align_corners=False
    )

prediction = prediction.squeeze().cpu().numpy()
bicubic = bicubic.squeeze().cpu().numpy()
original = y.squeeze().numpy()

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original, cmap="gray")
plt.title("Original B8A")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(bicubic, cmap="gray")
plt.title("Bicubic")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(prediction, cmap="gray")
plt.title("Spectral Attention")
plt.axis("off")

plt.tight_layout()
plt.savefig("dataset/output/comparison_v2.png")
plt.show()
