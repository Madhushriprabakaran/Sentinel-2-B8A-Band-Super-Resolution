import rasterio
import matplotlib.pyplot as plt

path = "dataset/input/S2B_MSIL2A_20240130T050039_R119_T44PMV_20240130T081630_B8A.tif"
with rasterio.open(path) as src:
    image = src.read(1)
    print("Image size:", image.shape)
    print("Resolution:", src.res)
    print("CRS:", src.crs)
    print("Minimum value:", image.min())
    print("Maximum value:", image.max())

plt.imshow(image, cmap="gray")
plt.title("Original B8A Satellite Image")
plt.colorbar()
plt.show()