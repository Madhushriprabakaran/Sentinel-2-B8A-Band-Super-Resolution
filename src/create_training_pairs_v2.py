
import rasterio
import numpy as np
import os
from affine import Affine
from rasterio.warp import reproject, Resampling

bands = ["B02", "B03", "B04", "B08", "B8A"]

os.makedirs("dataset/patches_v2", exist_ok=True)

files = {}

for band in bands:
    files[band] = next(
        f for f in os.listdir("dataset")
        if "20240115" in f and f.endswith(f"_{band}.tif")
    )

with rasterio.open(
    os.path.join("dataset", files["B8A"])
) as src:
    target = src.read(1).astype(np.float32)
    profile = src.profile.copy()

height = profile["height"] // 2
width = profile["width"] // 2

low_transform = profile["transform"] * Affine.scale(2, 2)

inputs = []

for band in bands:
    with rasterio.open(
        os.path.join("dataset", files[band])
    ) as src:

        low = np.zeros((height, width), dtype=np.float32)

        reproject(
            source=src.read(1),
            destination=low,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=low_transform,
            dst_crs=profile["crs"],
            resampling=Resampling.average
        )

        inputs.append(low)

inputs = np.stack(inputs)

target = target[:height * 2, :width * 2]

count = 0
patch_size = 32

for y in range(0, height - patch_size + 1, patch_size):
    for x in range(0, width - patch_size + 1, patch_size):

        input_patch = inputs[
            :, y:y+patch_size, x:x+patch_size
        ]

        target_patch = target[
            y*2:y*2+64, x*2:x*2+64
        ]

        np.save(
            f"dataset/patches_v2/input_{count}.npy",
            input_patch
        )

        np.save(
            f"dataset/patches_v2/target_{count}.npy",
            target_patch
        )

        count += 1

print("Training pairs created:", count)
print("Input shape:", input_patch.shape)
print("Target shape:", target_patch.shape)
