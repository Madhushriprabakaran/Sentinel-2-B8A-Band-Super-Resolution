
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
from model_v2 import SuperResolutionModel
import os

inputs = []
targets = []

for i in range(204):
    inputs.append(np.load(f"dataset/patches_v2/input_{i}.npy"))
    targets.append(np.load(f"dataset/patches_v2/target_{i}.npy"))

X = torch.tensor(np.array(inputs), dtype=torch.float32) / 30000
Y = torch.tensor(np.array(targets), dtype=torch.float32) / 30000
Y = Y.unsqueeze(1)

X = F.interpolate(X, size=(32, 32), mode="area")

dataset = TensorDataset(X, Y)

train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

train_data, val_data = random_split(
    dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader = DataLoader(val_data, batch_size=8)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SuperResolutionModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(30):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        prediction = model(x)

        loss = torch.mean(torch.abs(prediction - y))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            prediction = model(x)
            val_loss += torch.mean(torch.abs(prediction - y)).item()

    print(
        f"Epoch {epoch+1}/30 | "
        f"Train: {total_loss/len(train_loader):.5f} | "
        f"Validation: {val_loss/len(val_loader):.5f}"
    )

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/b8a_model_v2.pth")

print("Training completed!")
print("Model saved successfully!")
