import os
import shutil
import random

IMAGE_DIR = "data/interim/data_classification_12_4_image"
MASK_DIR  = "data/interim/data_classification_12_4_mask"

OUT_IMAGE_DIR = "data/processed/data_split_12_4_Swin_Transformer_image"
OUT_MASK_DIR  = "data/processed/data_split_12_4_Swin_Transformer_mask"

splits = ["train", "val", "test"]
split_ratio = [0.7, 0.2, 0.1]

# Tạo cấu trúc thư mục output
for split in splits:
    os.makedirs(os.path.join(OUT_IMAGE_DIR, split), exist_ok=True)
    os.makedirs(os.path.join(OUT_MASK_DIR, split), exist_ok=True)

# Lấy danh sách lớp
classes = sorted(os.listdir(IMAGE_DIR))

for cls in classes:
    img_cls_dir = os.path.join(IMAGE_DIR, cls)
    mask_cls_dir = os.path.join(MASK_DIR, cls)

    if not os.path.isdir(img_cls_dir):
        continue

    print(f"Processing class: {cls}")

    images = sorted([
        f for f in os.listdir(img_cls_dir)
        if f.lower().endswith(('.jpg', '.png', '.jpeg'))
    ])

    random.shuffle(images)

    total = len(images)
    n_train = int(total * split_ratio[0])
    n_val   = int(total * split_ratio[1])

    split_map = {
        "train": images[:n_train],
        "val":   images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:]
    }

    for split, file_list in split_map.items():
        out_img_cls = os.path.join(OUT_IMAGE_DIR, split, cls)
        out_mask_cls = os.path.join(OUT_MASK_DIR, split, cls)

        os.makedirs(out_img_cls, exist_ok=True)
        os.makedirs(out_mask_cls, exist_ok=True)

        for filename in file_list:
            # copy image
            src_img = os.path.join(img_cls_dir, filename)
            dst_img = os.path.join(out_img_cls, filename)
            shutil.copy2(src_img, dst_img)

            # copy mask
            base = os.path.splitext(filename)[0]
            mask_name = base + ".png"
            src_mask = os.path.join(mask_cls_dir, mask_name)
            dst_mask = os.path.join(out_mask_cls, mask_name)

            if os.path.exists(src_mask):
                shutil.copy2(src_mask, dst_mask)
            else:
                print(f"WARNING: Missing mask for {cls}/{filename}")