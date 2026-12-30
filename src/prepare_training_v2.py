import rasterio
import os

bands = ["B02", "B03", "B04", "B08", "B8A"]

for band in bands:
    filename = next(
        f for f in os.listdir("dataset")
        if "20240115" in f and f.endswith(f"_{band}.tif")
    )

    with rasterio.open(os.path.join("dataset", filename)) as src:
        print("\nBand:", band)
        print("CRS:", src.crs)
        print("Bounds:", src.bounds)
        print("Transform:", src.transform)