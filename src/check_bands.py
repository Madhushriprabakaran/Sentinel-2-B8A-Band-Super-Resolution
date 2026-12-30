
import rasterio
import os

folders = ["dataset/aligned", "dataset/aligned_10m"]

for folder in folders:
    print("\nFOLDER:", folder)

    for file in sorted(os.listdir(folder)):
        if file.endswith(".tif"):
            path = os.path.join(folder, file)

            with rasterio.open(path) as src:
                print(file)
                print("Size:", src.width, "x", src.height)
                print("Pixel size:", src.res)
                print("CRS:", src.crs)
                print("----------------")
