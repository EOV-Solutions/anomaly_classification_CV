import os
import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image

ROOT_IMG = "data_classification"              
ROOT_POLY = "data_classification_mask"       
ROOT_OUT_MASK = "data_classification_mask_png"  
LOG_FILE = "invalid_masks.txt"

def polygon_to_mask(poly_normalized, h, w):
    """ Convert YOLO polygon normalized → binary mask (h, w). """
    if len(poly_normalized) < 6 or len(poly_normalized) % 2 != 0:
        return None

    pts = np.array(poly_normalized, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    pts = pts.astype(np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask

def process_all():
    invalid = []

    os.makedirs(ROOT_OUT_MASK, exist_ok=True)

    # duyệt 3 tập train/val/test
    for subset in ["train", "val", "test"]:
        subset_img = os.path.join(ROOT_IMG, subset)
        subset_poly = os.path.join(ROOT_POLY, subset)
        subset_mask_out = os.path.join(ROOT_OUT_MASK, subset)
        os.makedirs(subset_mask_out, exist_ok=True)

        print(f"\n=== Processing subset: {subset} ===")
        for cls in os.listdir(subset_img):
            cls_img_dir = os.path.join(subset_img, cls)
            if not os.path.isdir(cls_img_dir):
                continue

            cls_poly_dir = os.path.join(subset_poly, cls)
            cls_mask_out_dir = os.path.join(subset_mask_out, cls)
            os.makedirs(cls_mask_out_dir, exist_ok=True)

            if not os.path.isdir(cls_poly_dir):
                print(f"[WARN] Missing mask folder: {cls_poly_dir}")
                continue

            for fname in tqdm(os.listdir(cls_img_dir), desc=f"{subset}/{cls}"):
                if not fname.lower().endswith(".jpg"):
                    continue

                img_path = os.path.join(cls_img_dir, fname)
                poly_path = os.path.join(cls_poly_dir, fname.replace(".jpg", ".txt"))
                mask_png_path = os.path.join(cls_mask_out_dir, fname.replace(".jpg", ".png"))

                # Không có polygon → lỗi
                if not os.path.exists(poly_path):
                    invalid.append(img_path)
                    os.remove(img_path)
                    continue

                # đọc ảnh
                img = cv2.imread(img_path)
                if img is None:
                    invalid.append(img_path)
                    os.remove(img_path)
                    os.remove(poly_path)
                    continue

                h, w = img.shape[:2]

                # đọc polygon
                try:
                    with open(poly_path, "r") as f:
                        line = f.readline().strip().split()
                        poly = list(map(float, line[1:]))  # bỏ class id
                except:
                    invalid.append(img_path)
                    os.remove(img_path)
                    os.remove(poly_path)
                    continue

                mask = polygon_to_mask(poly, h, w)
                if mask is None:
                    invalid.append(img_path)
                    os.remove(img_path)
                    os.remove(poly_path)
                    continue

                # lưu mask PNG 1 channel
                mask_img = Image.fromarray(mask * 255)  # convert 0/1 → 0/255
                mask_img.save(mask_png_path)


    # write invalid list
    with open(LOG_FILE, "w") as f:
        for p in invalid:
            f.write(p + "\n")

    print(f"\nDONE. {len(invalid)} invalid items saved to {LOG_FILE}")

if __name__ == "__main__":
    process_all()