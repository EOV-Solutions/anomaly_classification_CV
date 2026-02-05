import os
import cv2
import numpy as np
from tqdm import tqdm
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.crop_image import crop_image_512

ROOT = "data/raw/object_data_11_25"
IMAGE_DIR = f"{ROOT}/images"
LABEL_ROOT = f"{ROOT}/labels_class"

OUT_DIR = "data/interim/data_classification_12_4_image"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_MASK = "data/interim/data_classification_12_4_mask"
os.makedirs(OUT_MASK, exist_ok=True)
OUT_TINY = "data/interim/data_classification"
os.makedirs(OUT_TINY, exist_ok=True)

FIXED_CLASSES = [
    "00_Potholes",
    "01_Transverse Cracking",
    "02_Alligator Cracking",
    "03_Raveling",
    "04_Rutting",
    "05_Longitudinal Cracking",
    "06_Water Ponding",
    "07_Delamination",
    "08_Manhole"
]

for class_id in range(9):
    class_name = FIXED_CLASSES[class_id]
    label_folder = os.path.join(LABEL_ROOT, str(class_id))

    out_class_dir = os.path.join(OUT_DIR, class_name)
    os.makedirs(out_class_dir, exist_ok=True)

    out_mask_class_dir = os.path.join(OUT_MASK, class_name)
    os.makedirs(out_mask_class_dir, exist_ok=True)

    out_tiny = os.path.join(OUT_TINY, class_name)
    os.makedirs(out_tiny, exist_ok=True)

    print(f"\nProcessing class {class_id}: {class_name}")

    for label_file in tqdm(os.listdir(label_folder)):
        if not label_file.endswith(".txt"):
            continue

        label_path = os.path.join(label_folder, label_file)
        base = os.path.splitext(label_file)[0]

        # Load image
        img_path_jpg = os.path.join(IMAGE_DIR, base + ".jpg")
        img_path_png = os.path.join(IMAGE_DIR, base + ".png")

        image_path = img_path_jpg if os.path.exists(img_path_jpg) else img_path_png
        if not os.path.exists(image_path):
            print("Không tìm thấy ảnh", base)
            continue

        image = cv2.imread(image_path)
        img_h, img_w = image.shape[:2]

        # Parse labels
        with open(label_path, "r") as f:
            lines = f.readlines()

        inst_id = 0
        for ln in lines:
            parts = ln.strip().split()
            if len(parts) < 3:
                continue

            cls = int(parts[0])
            if cls != class_id:
                continue

            numbers = list(map(float, parts[1:]))
            polygon = [(numbers[i], numbers[i + 1]) for i in range(0, len(numbers), 2)]

            # ⬇ GỌI HÀM CROP CỦA BẠN
            crop_512_full, adjusted_points = crop_image_512(image, polygon, crop_type="full")
            crop_512_bbox, adjusted_points = crop_image_512(image, polygon, crop_type="bbox")

            out_name = f"{base}_{inst_id}.jpg"
            out_path = os.path.join(out_class_dir, out_name)
            cv2.imwrite(out_path, crop_512_full)

            # Tạo mask 512x512
            mask = np.zeros((512, 512), dtype=np.uint8)

            # Convert polygon sang dạng cv2.fillPoly
            poly_np = np.array([adjusted_points], dtype=np.int32)
            cv2.fillPoly(mask, poly_np, 255)

            # Lưu mask .png
            mask_name = f"{base}_{inst_id}.png"
            mask_out_path = os.path.join(out_mask_class_dir, mask_name)
            cv2.imwrite(mask_out_path, mask)

            # Lưu ảnh tiny 512x512 crop bbox
            tiny_name = f"{base}_{inst_id}.jpg"
            tiny_out_path = os.path.join(out_tiny, tiny_name)
            cv2.imwrite(tiny_out_path, crop_512_bbox)

            inst_id += 1