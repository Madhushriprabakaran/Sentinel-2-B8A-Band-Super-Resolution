
import rasterio
import numpy as np
import os

bands = ["B02", "B03", "B04", "B05", "B06",
         "B07", "B08", "B11", "B12", "B8A"]

images = []

for band in bands:
    with rasterio.open(f"dataset/aligned/{band}.tif") as src:
        images.append(src.read(1).astype(np.float32))

inputs = np.stack(images)

with rasterio.open("dataset/output/reference_B8A.tif") as src:
    target = src.read(1).astype(np.float32)

if inputs.shape[1:] != target.shape:
    raise ValueError("Input and target image sizes do not match")

os.makedirs("dataset/patches", exist_ok=True)

count = 0
height, width = target.shape
patch_size = 64

for y in range(0, height - patch_size + 1, patch_size):
    for x in range(0, width - patch_size + 1, patch_size):

        patch = inputs[:, y:y+patch_size, x:x+patch_size]
        label = target[y:y+patch_size, x:x+patch_size]

        np.save(f"dataset/patches/input_{count}.npy", patch)
        np.save(f"dataset/patches/target_{count}.npy", label)

        count += 1

print("Training patches created:", count)
print("Input shape:", patch.shape)
print("Target shape:", label.shape)
