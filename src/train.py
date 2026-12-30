
import torch
import torch.nn.functional as F
import numpy as np
import os

from model import SuperResolutionModel

torch.manual_seed(42)

# Load training patches
inputs = []
targets = []

for i in range(204):
    inputs.append(np.load(f"dataset/patches/input_{i}.npy"))
    targets.append(np.load(f"dataset/patches/target_{i}.npy"))

inputs = torch.tensor(np.array(inputs), dtype=torch.float32) / 20000
targets = torch.tensor(np.array(targets), dtype=torch.float32) / 20000

# Prepare input and target
inputs = F.interpolate(inputs, size=(32, 32), mode="area")
targets = targets.unsqueeze(1)

dataset = torch.utils.data.TensorDataset(inputs, targets)

# Split training and validation data
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

train_data, val_data = torch.utils.data.random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = torch.utils.data.DataLoader(
    train_data, batch_size=8, shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    val_data, batch_size=8
)

# Create model
model = SuperResolutionModel()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# Low-contrast-aware loss
def low_contrast_loss(prediction, target):
    difference = torch.abs(prediction - target)

    contrast = F.avg_pool2d(
        target, kernel_size=3, stride=1, padding=1
    )

    weights = 1 / (1 + torch.abs(target - contrast) * 10)

    return torch.mean(difference * weights)


# Training
for epoch in range(30):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        optimizer.zero_grad()

        output = model(x)
        loss = low_contrast_loss(output, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for x, y in val_loader:
            output = model(x)
            val_loss += low_contrast_loss(output, y).item()

    print(
        f"Epoch {epoch+1}/30 | "
        f"Train: {total_loss/len(train_loader):.5f} | "
        f"Validation: {val_loss/len(val_loader):.5f}"
    )

# Save trained model
os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/b8a_model.pth")

print("Training and validation completed!")
