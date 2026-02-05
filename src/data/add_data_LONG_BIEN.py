import os
import json
import cv2
import numpy as np
from tqdm import tqdm
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.crop_image import crop_image_512

LONG_BIEN_ROOT = "data/LongBien"

TARGET_CLASSES = [
    "09_Wrong Low Anomaly",
    "10_Falling Material",
    "11_Other",
]

# Tên thư mục LongBiên
LB_FOLDERS = [
    "2025_11_13_07_22_IMG_0973",
    "2025_11_13_07_41_IMG_0974",
    "2025_11_13_08_06_IMG_0975",
    "2025_11_13_08_48_IMG_0976",
    "2025_11_13_09_25_IMG_0977",
    "2025_11_13_10_35_IMG_0978",
    "2025_11_13_11_18_IMG_0979",
    "2025_11_13_11_42_IMG_0980",
]

# Tạo map để tìm thư mục đúng từ mã ví dụ: 0974 →_IMG_0974
folder_map = {}  # "0974" -> FULL PATH folder

for folder in LB_FOLDERS:
    # folder dạng: 2025_11_13_07_41_IMG_0974
    code = folder.split("_")[-1]  # lấy "0974"
    folder_map[code] = os.path.join(LONG_BIEN_ROOT, folder)

def process_single_object_file(obj_filename, OUT_DIR, OUT_MASK, OUT_TINY):

    # obj_filename = object_0974_0040.jpg
    name = os.path.splitext(obj_filename)[0]   # object_0974_0040
    parts = name.split("_")

    if len(parts) < 3:
        print("Tên file không đúng định dạng:", obj_filename)
        return

    folder_code = parts[1]   # 0974
    img_code = parts[2]      # 0040

    if folder_code not in folder_map:
        print("Không tìm thấy thư mục cho:", obj_filename)
        return

    lb_dir = folder_map[folder_code]

    # Đường dẫn ảnh gốc
    source_img_dir = os.path.join(lb_dir, "source_image")
    source_img_path = os.path.join(source_img_dir, f"source_{img_code}.jpg")

    if not os.path.exists(source_img_path):
        print("Không tìm thấy ảnh nguồn:", source_img_path)
        return

    # Load ảnh
    image = cv2.imread(source_img_path)
    if image is None:
        print("Không load được ảnh:", source_img_path)
        return

    # ======================
    # Load JSON nhãn
    # ======================
    json_path = os.path.join(lb_dir, "output_data.json")
    if not os.path.exists(json_path):
        print("Không thấy json:", json_path)
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    metadata = data.get("metadata", [])

    # Tìm entry có source_image đúng source_0040.jpg
    target_name = f"source_{img_code}.jpg"

    polygon = None

    for item in metadata:
        src = os.path.basename(item.get("source_image", ""))

        if src == target_name:
            polygon = item.get("segment", None)
            break

    if polygon is None:
        print("Không tìm thấy polygon cho:", obj_filename)
        return

    h, w = image.shape[:2]

    polygon_xy = []
    for p in polygon:
        x_norm = float(p[0]) / w
        y_norm = float(p[1]) / h
        polygon_xy.append((x_norm, y_norm))

    crop_512_full, adjusted_points = crop_image_512(image, polygon_xy, crop_type="full")
    crop_512_bbox, adjusted_points = crop_image_512(image, polygon_xy, crop_type="bbox")

    base_name = os.path.splitext(obj_filename)[0]

    out_img_path = os.path.join(OUT_DIR, base_name + ".jpg")
    cv2.imwrite(out_img_path, crop_512_full)

    # Create mask
    mask = np.zeros((512, 512), dtype=np.uint8)
    poly_np = np.array([adjusted_points], dtype=np.int32)
    cv2.fillPoly(mask, poly_np, 255)

    out_msk_path = os.path.join(OUT_MASK, base_name + ".png")
    cv2.imwrite(out_msk_path, mask)

    out_tiny_path = os.path.join(OUT_TINY, base_name + ".jpg")
    cv2.imwrite(out_tiny_path, crop_512_bbox)

def main():
    for cls in TARGET_CLASSES:
        print(f"\n=== Processing class: {cls} ===")

        SRC_EXTRA_DIR = f"data/data_sorted/LONGBIEN_filtered/{cls}"
        OUT_IMG_DIR = f"data/interim/data_classification_12_4_image/{cls}"
        OUT_MASK_DIR = f"data/interim/data_classification_12_4_mask/{cls}"
        OUT_TINY_DIR = f"data/interim/data_classification/{cls}"

        if not os.path.exists(SRC_EXTRA_DIR):
            print("Không tồn tại:", SRC_EXTRA_DIR)
            continue

        extra_files = [
            f for f in os.listdir(SRC_EXTRA_DIR)
            if f.startswith("object_") and f.endswith(".jpg")
        ]

        for f in tqdm(extra_files):
            process_single_object_file(
                f,
                OUT_IMG_DIR,
                OUT_MASK_DIR,
                OUT_TINY_DIR
            )

if __name__ == "__main__":
    main()