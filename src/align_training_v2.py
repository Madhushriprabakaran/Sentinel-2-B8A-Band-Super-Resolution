import rasterio
import numpy as np
import os
from rasterio.warp import reproject, Resampling

bands = ["B02", "B03", "B04", "B08", "B8A"]

os.makedirs("dataset/training_v2", exist_ok=True)

reference_name = next(
    f for f in os.listdir("dataset")
    if "20240115" in f and f.endswith("_B02.tif")
)

with rasterio.open(os.path.join("dataset", reference_name)) as ref:
    profile = ref.profile.copy()
    height, width = ref.height, ref.width

for band in bands:
    filename = next(
        f for f in os.listdir("dataset")
        if "20240115" in f and f.endswith(f"_{band}.tif")
    )

    with rasterio.open(os.path.join("dataset", filename)) as src:
        image = np.zeros((height, width), dtype=np.float32)

        reproject(
            source=src.read(1),
            destination=image,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=profile["transform"],
            dst_crs=profile["crs"],
            resampling=Resampling.bilinear
        )

    output_profile = profile.copy()
    output_profile.update(dtype="float32", count=1)

    with rasterio.open(
        f"dataset/training_v2/{band}.tif",
        "w",
        **output_profile
    ) as dst:
        dst.write(image, 1)

    print(band, "aligned successfully")

print("Training images aligned!")