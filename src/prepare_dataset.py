
import rasterio
import numpy as np
from rasterio.enums import Resampling
from affine import Affine

input_path = "dataset/aligned/B8A.tif"

with rasterio.open(input_path) as src:
    image = src.read(1).astype(np.float32)
    profile = src.profile.copy()

    low = src.read(
        1,
        out_shape=(src.height // 2, src.width // 2),
        resampling=Resampling.average
    ).astype(np.float32)

# Update low-resolution profile
low_profile = profile.copy()
low_profile.update(
    height=low.shape[0],
    width=low.shape[1],
    transform=profile["transform"] * Affine.scale(2, 2)
)

# Save reference image
with rasterio.open(
    "dataset/output/reference_B8A.tif", "w", **profile
) as dst:
    dst.write(image, 1)

# Save low-resolution image
with rasterio.open(
    "dataset/output/low_B8A.tif", "w", **low_profile
) as dst:
    dst.write(low, 1)

print("Training images created!")
print("Reference:", image.shape)
print("Low resolution:", low.shape)
