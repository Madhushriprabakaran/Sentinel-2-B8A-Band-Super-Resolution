import rasterio
import os

bands = ["B02", "B03", "B04", "B08", "B8A"]

for band in bands:
    path = f"dataset/training_v2/{band}.tif"

    with rasterio.open(path) as src:
        print("\nBand:", band)
        print("Size:", src.width, "x", src.height)
        print("Pixel size:", src.res)
        print("CRS:", src.crs)