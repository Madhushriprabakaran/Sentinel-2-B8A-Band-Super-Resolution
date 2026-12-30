
import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np
import os

folder = "dataset"
output_folder = "dataset/aligned_10m"

os.makedirs(output_folder, exist_ok=True)

bands = ["B02", "B03", "B04", "B05", "B06",
         "B07", "B08", "B8A", "B11", "B12"]

reference = next(
    f for f in os.listdir(folder)
    if "20240115" in f and f.endswith("_B02.tif")
)

with rasterio.open(os.path.join(folder, reference)) as ref:
    profile = ref.profile.copy()
    target_shape = (ref.height, ref.width)

for band in bands:
    filename = next(
        f for f in os.listdir(folder)
        if "20240115" in f and f.endswith(f"_{band}.tif")
    )

    with rasterio.open(os.path.join(folder, filename)) as src:
        image = np.zeros(target_shape, dtype=np.float32)

        reproject(
            source=src.read(1),
            destination=image,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=profile["transform"],
            dst_crs=profile["crs"],
            resampling=Resampling.bilinear
        )

    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1)

    with rasterio.open(
        os.path.join(output_folder, band + ".tif"),
        "w", **out_profile
    ) as dst:
        dst.write(image, 1)

    print(band, "aligned successfully")
