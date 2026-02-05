import os
import shutil

DIR_ERROR_IMG = "error_0_data_12_4_image"
DIR_MASK_SRC  = "data_classification_12_4_mask/00_Potholes"
DIR_MASK_DST  = "error_0_data_12_4_mask"

os.makedirs(DIR_MASK_DST, exist_ok=True)

error_files = [f for f in os.listdir(DIR_ERROR_IMG)
               if f.lower().endswith((".jpg", ".jpeg", ".png"))]

count = 0

for img_name in error_files:
    base = os.path.splitext(img_name)[0]
    mask_name = base + ".png"
    mask_path = os.path.join(DIR_MASK_SRC, mask_name)

    if os.path.exists(mask_path):
        dst_path = os.path.join(DIR_MASK_DST, mask_name)

        # --- Di chuyển mask lỗi ---
        shutil.move(mask_path, dst_path)

        count += 1
        print(f"Moved: {mask_name}")
    else:
        print(f"[WARN] Mask not found: {mask_name}")

print(f"\nDone! Moved {count} mask files.")