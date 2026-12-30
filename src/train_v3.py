
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from model_v3 import SuperResolutionModelV3

# Load training patches
inputs = []
targets = []

for i in range(204):
    inputs.append(
        np.load(f"dataset/patches_v2/input_{i}.npy")
    )
    targets.append(
        np.load(f"dataset/patches_v2/target_{i}.npy")
    )

X = torch.tensor(
    np.array(inputs), dtype=torch.float32
) / 30000

Y = torch.tensor(
    np.array(targets), dtype=torch.float32
).unsqueeze(1) / 30000

dataset = TensorDataset(X, Y)

train_data, val_data = random_split(
    dataset,
    [183, 21],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_data, batch_size=8, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=8
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = SuperResolutionModelV3().to(device)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.0002
)

criterion = nn.L1Loss()

best_val_loss = float("inf")

os.makedirs("models", exist_ok=True)

for epoch in range(30):

    model.train()
    train_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        prediction = model(x)
        loss = criterion(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)

            prediction = model(x)
            val_loss += criterion(prediction, y).item()

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)

    print(
        f"Epoch {epoch+1}/30 | "
        f"Train: {train_loss:.6f} | "
        f"Validation: {val_loss:.6f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "models/b8a_model_v3.pth"
        )

print("V3 training completed!")
print("Best validation loss:", best_val_loss)
