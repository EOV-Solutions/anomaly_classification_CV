import os
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.crop_image import crop_image_512

# ====== CONFIG ======

SOURCE_SORTED = "data/data_sorted"
SOURCE_ORIGINAL1 = "data/c_high_confidence"
SOURCE_ORIGINAL2 = "data/train_high_confidence"

OUT_IMG = "data/interim/data_classification_12_4_image"
OUT_MASK = "data/interim/data_classification_12_4_mask"
OUT_TINY = "data/interim/data_classification"

NO_ANO_CLASSES = [
    "09_Wrong Low Anomaly",
    "10_Falling Material",
    "11_Other"
]

YOLO_MODEL_NO_SUFFIX = "yolo_04_30_11n_rmMapillary_e170.pt"
YOLO_MODEL_SUFFIX = "yolo_02_22_11n_epoch250.pt"

def ensure_dirs():
    for out_class in NO_ANO_CLASSES:
        os.makedirs(os.path.join(OUT_IMG, out_class), exist_ok=True)
        os.makedirs(os.path.join(OUT_MASK, out_class), exist_ok=True)
        os.makedirs(os.path.join(OUT_TINY, out_class), exist_ok=True)


def run_yolo_segmentation(model, img_path, obj_index=None):
    results = model(img_path, verbose=False)
    r = results[0]

    if not hasattr(r, 'masks') or r.masks is None:
        return None

    polys = r.masks.xy

    if obj_index is None:
        if len(polys) == 0:
            return None
        poly_xy = polys[0]
    else:
        if obj_index >= len(polys):
            return None
        poly_xy = polys[obj_index]

    img = cv2.imread(img_path)
    H, W = img.shape[:2]

    poly_norm = []
    for x, y in poly_xy:
        poly_norm.append(x / W)
        poly_norm.append(y / H)

    return poly_norm


def find_original_image(base_name):
    if "_" in base_name:
        prefix, idx_str = base_name.rsplit("_", 1)
        if idx_str.isdigit():
            obj_index = int(idx_str)

            path = os.path.join(SOURCE_ORIGINAL2, prefix + ".jpg")
            if os.path.exists(path):
                return path, obj_index

    path = os.path.join(SOURCE_ORIGINAL1, base_name + ".jpg")
    if os.path.exists(path):
        return path, None

    path = os.path.join(SOURCE_ORIGINAL2, base_name + ".jpg")
    if os.path.exists(path):
        return path, None

    return None, None

def process_no_anomaly(crop_func):
    # Load YOLO model
    model_no_suffix = YOLO(YOLO_MODEL_NO_SUFFIX)
    model_suffix = YOLO(YOLO_MODEL_SUFFIX)

    ensure_dirs()

    for class_name in NO_ANO_CLASSES:
        sorted_dir = os.path.join(SOURCE_SORTED, class_name)
        files = [f for f in os.listdir(sorted_dir) if f.lower().endswith((".jpg", ".png"))]

        print(f"\n=== Xử lý lớp: {class_name} | Tổng ảnh: {len(files)}")

        out_img_dir = os.path.join(OUT_IMG, class_name)
        out_mask_dir = os.path.join(OUT_MASK, class_name)
        out_tiny = os.path.join(OUT_TINY, class_name)

        for fname in tqdm(files, desc=f"{class_name}"):

            base = os.path.splitext(fname)[0]

            # ---- tìm ảnh gốc ----
            orig_path, obj_index = find_original_image(base)
            if orig_path is None:
                print("⚠ Không tìm thấy ảnh gốc:", base)
                continue

            img = cv2.imread(orig_path)
            if img is None:
                print("Lỗi đọc ảnh:", orig_path)
                continue

            # ---- chọn YOLO model phù hợp ----
            model = model_suffix if obj_index is not None else model_no_suffix

            # ---- segmentation → polygon normalized ----
            polygon = run_yolo_segmentation(model, orig_path, obj_index=obj_index)

            # Nếu không có polygon → bỏ qua
            if polygon is None:
                continue

            # ---- tạo polygon dạng list[(x,y)] ----
            poly_pairs = [(polygon[i], polygon[i + 1]) for i in range(0, len(polygon), 2)]

            # ---- CROP 512 + scaled polygon ----
            crop_512_full, adjusted_points = crop_func(img, poly_pairs, crop_type="full")
            crop_512_bbox, adjusted_points = crop_func(img, poly_pairs, crop_type="bbox")

            # ---- Lưu ảnh crop ----
            cv2.imwrite(os.path.join(out_img_dir, base + ".jpg"), crop_512_full)

            # ---- Lưu mask segment từ adjusted_points ----
            mask = np.zeros((512, 512), dtype=np.uint8)
            poly_np = np.array([adjusted_points], dtype=np.int32)
            cv2.fillPoly(mask, poly_np, 255)
            cv2.imwrite(os.path.join(out_mask_dir, base + ".png"), mask)

            # ---- Lưu ảnh tiny 512x512 crop bbox ----
            cv2.imwrite(os.path.join(out_tiny, base + ".jpg"), crop_512_bbox)

process_no_anomaly(crop_image_512)