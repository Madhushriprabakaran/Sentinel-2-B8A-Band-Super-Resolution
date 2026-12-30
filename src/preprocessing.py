
import rasterio
import numpy as np

def load_image(path):
    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)
        profile = src.profile
    return image, profile


def normalize_image(image):
    return image / image.max()


def save_image(image, profile, path):
    profile.update(dtype=rasterio.float32, count=1)

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(image.astype(np.float32), 1)


if __name__ == "__main__":
    input_path = "dataset/input/S2A_MSIL2A_20240115T050141_R119_T44PMV_20240115T081416_B8A.tif"
    output_path = "dataset/output/normalized_B8A.tif"

    image, profile = load_image(input_path)
    normalized = normalize_image(image)

    save_image(normalized, profile, output_path)

    print("Image loaded successfully!")
    print("Normalization completed!")
    print("Normalized image saved!")
