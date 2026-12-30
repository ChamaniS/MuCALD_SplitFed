import os
import cv2
import numpy as np
import pandas as pd
from glob import glob
from skimage.measure import regionprops, label
from skimage.filters import sobel
from scipy.stats import entropy
from math import atan2, degrees


def compute_fetus_features(image_path, mask_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    # Label mapping
    mask[mask == 0] = 0
    mask[mask == 127] = 1  # Pubic Symphysis
    mask[mask == 255] = 2  # Fetal Head

    labeled_mask = label(mask)
    props = regionprops(labeled_mask, intensity_image=image)

    head_props = next((p for p in props if np.any(mask[p.coords[:, 0], p.coords[:, 1]] == 2)), None)
    symphysis_props = next((p for p in props if np.any(mask[p.coords[:, 0], p.coords[:, 1]] == 1)), None)

    features = {"Image": os.path.basename(image_path)}

    image_area = image.shape[0] * image.shape[1]

    if head_props:
        features.update({
            "Head_Area": head_props.area,
            "Head_Perimeter": head_props.perimeter,
            "Head_Major_Axis": head_props.major_axis_length,
            "Head_Minor_Axis": head_props.minor_axis_length,
            "Head_Aspect_Ratio": head_props.major_axis_length / (head_props.minor_axis_length + 1e-5),
            "Head_Circularity": 4 * np.pi * head_props.area / (head_props.perimeter ** 2 + 1e-5),
            "Head_Solidity": head_props.solidity,
            "Head_Intensity_Mean": head_props.mean_intensity,
            "Head_Intensity_Std": np.std(image[mask == 2]),
            "Head_Intensity_Entropy": entropy(np.histogram(image[mask == 2], bins=256, range=(0, 256))[0] + 1e-5),
            "Head_BBox_Height": head_props.bbox[2] - head_props.bbox[0],
            "Head_BBox_Width": head_props.bbox[3] - head_props.bbox[1],
            "Head_to_Image_Area_Ratio": head_props.area / image_area
        })
    else:
        for k in ["Head_Area", "Head_Perimeter", "Head_Major_Axis", "Head_Minor_Axis", "Head_Aspect_Ratio",
                  "Head_Circularity", "Head_Solidity", "Head_Intensity_Mean", "Head_Intensity_Std",
                  "Head_Intensity_Entropy", "Head_BBox_Height", "Head_BBox_Width", "Head_to_Image_Area_Ratio"]:
            features[k] = 0.0

    if symphysis_props:
        features.update({
            "Symphysis_Area": symphysis_props.area,
            "Symphysis_Perimeter": symphysis_props.perimeter,
            "Symphysis_Solidity": symphysis_props.solidity,
            "Symphysis_Circularity": 4 * np.pi * symphysis_props.area / (symphysis_props.perimeter ** 2 + 1e-5),
            "Symphysis_Intensity_Mean": symphysis_props.mean_intensity,
            "Symphysis_Intensity_Std": np.std(image[mask == 1]),
            "Symphysis_BBox_Height": symphysis_props.bbox[2] - symphysis_props.bbox[0],
            "Symphysis_BBox_Width": symphysis_props.bbox[3] - symphysis_props.bbox[1],
        })
    else:
        for k in ["Symphysis_Area", "Symphysis_Perimeter", "Symphysis_Solidity", "Symphysis_Circularity",
                  "Symphysis_Intensity_Mean", "Symphysis_Intensity_Std", "Symphysis_BBox_Height",
                  "Symphysis_BBox_Width"]:
            features[k] = 0.0

    if head_props and symphysis_props:
        # Distance and alignment
        head_centroid = np.array(head_props.centroid)
        symph_centroid = np.array(symphysis_props.centroid)
        delta = symph_centroid - head_centroid
        distance = np.linalg.norm(delta)
        angle = abs(degrees(atan2(delta[1], delta[0])) - 90)  # deviation from vertical

        features.update({
            "Head_Symphysis_Distance": distance,
            "Vertical_Alignment_Angle": angle,
            "Head_to_Symphysis_Area_Ratio": head_props.area / (symphysis_props.area + 1e-5),
        })


    else:
        features.update({
            "Head_Symphysis_Distance": 0.0,
            "Vertical_Alignment_Angle": 0.0,
            "Head_to_Symphysis_Area_Ratio": 0.0,

        })

    return features


def process_split(split_name, base_path):
    img_dir = os.path.join(base_path, f"{split_name}_imgs")
    mask_dir = os.path.join(base_path, f"{split_name}_masks")

    img_paths = sorted(glob(os.path.join(img_dir, "*.png")))
    mask_paths = sorted(glob(os.path.join(mask_dir, "*.png")))

    results = []
    for img_path, mask_path in zip(img_paths, mask_paths):
        result = compute_fetus_features(img_path, mask_path)
        results.append(result)

    df = pd.DataFrame(results)
    df.to_csv(f"fetus_proxy_tags_{split_name}.csv", index=False)
    print(f"Saved: fetus_proxy_tags_{split_name}.csv")


base_path = "C:/Users/csj5/Projects/Data/data_fhpsaop_512/centralized"

# Run for all splits
for split in ["train", "val", "test"]:
    process_split(split, base_path)
