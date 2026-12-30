
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from model import SuperResolutionModel

# Load validation data
inputs = []
targets = []

for i in range(204):
    inputs.append(np.load(f"dataset/patches/input_{i}.npy"))
    targets.append(np.load(f"dataset/patches/target_{i}.npy"))

inputs = torch.tensor(np.array(inputs), dtype=torch.float32) / 20000
targets = torch.tensor(np.array(targets), dtype=torch.float32) / 20000

inputs = F.interpolate(inputs, size=(32, 32), mode="area")

# Select one validation patch
x = inputs[183].unsqueeze(0)
reference = targets[183]

# Load trained model
model = SuperResolutionModel()
model.load_state_dict(
    torch.load("models/b8a_model.pth", map_location="cpu")
)
model.eval()

# Generate results
with torch.no_grad():
    prediction = model(x).squeeze().numpy()

bicubic = F.interpolate(
    x[:, 9:10],
    size=(64, 64),
    mode="bicubic",
    align_corners=False
).squeeze().numpy()

reference = reference.numpy()

# Display comparison
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(reference, cmap="gray")
plt.title("Original B8A")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(bicubic, cmap="gray")
plt.title("Bicubic")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(prediction, cmap="gray")
plt.title("Our Model")
plt.axis("off")

plt.tight_layout()
plt.savefig("dataset/output/comparison.png")
plt.show()

print("Comparison image saved!")
