import os
import cv2
import numpy as np
import pandas as pd
from glob import glob
from skimage.measure import regionprops, label
from skimage.filters import sobel
from scipy.ndimage import center_of_mass

def compute_blastocyst_features(image, mask):
    features = {}

    # Remap mask to standardized labels
    mask = mask.copy()
    mask[mask == 255] = 4  # Blastocoel
    mask[np.isin(mask, [192, 242, 226])] = 3  # ICM
    mask[mask == 128] = 2  # TE
    mask[np.isin(mask, [64, 105])] = 1  # ZP
    mask[np.isin(mask, [0, 10])] = 0  # Background

    # Preprocessing
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    labeled_mask = label(mask)
    props_all = regionprops(labeled_mask, intensity_image=image_gray)

    # Get regions by label
    props_by_label = {prop.label: prop for prop in props_all}
    ZP = next((p for p in props_all if np.any(mask[p.coords[:, 0], p.coords[:, 1]] == 1)), None)
    Blastocoel = next((p for p in props_all if np.any(mask[p.coords[:, 0], p.coords[:, 1]] == 4)), None)
    ICM = next((p for p in props_all if np.any(mask[p.coords[:, 0], p.coords[:, 1]] == 3)), None)
    TE = next((p for p in props_all if np.any(mask[p.coords[:, 0], p.coords[:, 1]] == 2)), None)

    # --- Geometry Features ---
    if ZP:
        dist_transform = cv2.distanceTransform((mask == 1).astype(np.uint8), cv2.DIST_L2, 3)
        features["Zona_Pellucida_Thickness"] = np.mean(dist_transform[mask == 1])
        features["ZP_Thickness_Variation"] = np.std(dist_transform[mask == 1])
        features["ZP_Area"] = ZP.area

    if Blastocoel:
        features["Blastocoel_Area"] = Blastocoel.area
        features["Blastocyst_Diameter"] = np.sqrt(4 * Blastocoel.area / np.pi)
        features["Blastocoel_Symmetry"] = np.abs(center_of_mass(mask == 4)[0] - image.shape[0] // 2) / image.shape[0]

    if ICM:
        features["ICM_Area"] = ICM.area
        features["ICM_Solidity"] = ICM.solidity
        features["ICM_Compactness"] = (ICM.perimeter ** 2) / (4 * np.pi * ICM.area + 1e-5)
        pixel_vals = image_gray[mask == 3]
        hist, _ = np.histogram(pixel_vals, bins=256, range=(0, 256), density=True)
        features["ICM_Entropy"] = -np.sum(hist * np.log2(hist + 1e-9))
        features["ICM_Brightness"] = pixel_vals.mean()

    if TE:
        features["TE_Area"] = TE.area
        te_vals = image_gray[mask == 2]
        features["TE_Brightness"] = te_vals.mean()
        features["TE_Brightness_Std"] = te_vals.std()
        features["TE_Cell_Granularity"] = len(regionprops(label(mask == 2)))

    embryo_area = sum([r.area for r in props_all])
    features["Embryo_Expansion_Grade"] = Blastocoel.area / embryo_area if Blastocoel else 0

    # --- Bubbles ---
    if Blastocoel:
        bo_mask = (mask == 4).astype(np.uint8)
        bo_region = image_gray * bo_mask
        thresh_val = np.percentile(bo_region[bo_region > 0], 20)
        bubble_mask = ((bo_region > 0) & (bo_region < thresh_val)).astype(np.uint8)
        num_bubbles = label(bubble_mask > 0).max()
        features["Bubble_Count"] = num_bubbles
        features["Bubble_Area"] = np.sum(bubble_mask)

    # --- Texture ---
    if ZP:
        edges = sobel(image_gray)
        features["ZP_Sharpness"] = np.mean(edges[mask == 1])

    # --- Ratios ---
    features["ICM_to_Blastocyst_Area"] = ICM.area / embryo_area if ICM else 0
    features["TE_to_Blastocyst_Area"] = TE.area / embryo_area if TE else 0
    features["Blastocoel_to_Embryo_Area"] = Blastocoel.area / embryo_area if Blastocoel else 0
    features["ZP_to_Embryo_Area"] = ZP.area / embryo_area if ZP else 0

    return features


def process_split(split_name, base_path):
    img_dir = os.path.join(base_path, f"{split_name}_imgs")
    mask_dir = os.path.join(base_path, f"{split_name}_masks")

    image_paths = sorted(glob(os.path.join(img_dir, "*.bmp")))
    mask_paths = sorted(glob(os.path.join(mask_dir, "*.bmp")))

    records = []

    print(f"\n📂 Processing split: {split_name} | {len(image_paths)} samples")

    for img_path, mask_path in zip(image_paths, mask_paths):
        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"⚠️ Skipping missing file: {img_path} or {mask_path}")
            continue

        features = compute_blastocyst_features(image, mask)

        if not features:
            print(f"⚠️ No features extracted from: {os.path.basename(img_path)}")
            continue

        features["Image"] = os.path.basename(img_path)
        records.append(features)

    if records:
        df = pd.DataFrame(records)
        out_path = f"blastocysts_causal_tags_{split_name}.csv"
        df.to_csv(out_path, index=False)
        print(f"✅ Saved: {out_path} with {len(df)} rows\n")
    else:
        print(f"❌ No valid records found for split: {split_name}")

    df = pd.DataFrame(records)
    df.to_csv(f"blastocysts_causal_tags_{split_name}.csv", index=False)


base_path = "C:/Users/csj5/Projects/Data/BlastocystDATA/datafed/data/shuffled/centralized/set3"

for split in ["train", "val", "test"]:
    process_split(split, base_path)
