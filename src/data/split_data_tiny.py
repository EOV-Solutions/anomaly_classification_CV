import os
import random
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T

FIXED_CLASSES = [
    "00_Potholes",
    "01_Transverse Cracking",
    "02_Alligator Cracking",
    "03_Raveling",
    "04_Rutting",
    "05_Longitudinal Cracking",
    "06_Water Ponding",
    "07_Delamination",
    "08_Manhole",
    "09_Wrong Low Anomaly",
    "10_Falling Material",
    "11_Other",
]

SRC_ROOT = "data/interim/data_classification"
OUT_ROOT = "data/processed/data_split"

TRAIN_RATIO = 0.7
VAL_RATIO   = 0.2
TEST_RATIO  = 0.1

os.makedirs(OUT_ROOT, exist_ok=True)

aug_transform = T.Compose([
    T.RandomApply([T.RandomRotation(15)], p=0.8),
    T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3)], p=0.8),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.3),
    T.RandomApply([T.RandomAffine(degrees=0, translate=(0.1, 0.1))], p=0.7)
])

for split in ["train", "val", "test"]:
    for cls_name in FIXED_CLASSES:
        os.makedirs(os.path.join(OUT_ROOT, split, cls_name), exist_ok=True)


def save_image(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)

for cls_name in FIXED_CLASSES:
    src_dir = os.path.join(SRC_ROOT, cls_name)
    images = [f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".png"))]

    print(f"\nProcessing class: {cls_name} ({len(images)} imgs)")

    random.shuffle(images)

    n = len(images)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    splits = {
        "train": images[:n_train],
        "val":   images[n_train:n_train+n_val],
        "test":  images[n_train+n_val:]
    }

    for split_name, img_list in splits.items():
        print(f"{split_name}: {len(img_list)} images")

        for img_file in tqdm(img_list):
            img_path = os.path.join(src_dir, img_file)
            img = Image.open(img_path).convert("RGB")

            base_name = os.path.splitext(img_file)[0]
            if cls_name == "10_Falling Material":
                if split_name == "train":
                    save_image(img, os.path.join(
                        OUT_ROOT, split_name, cls_name, f"orig_{base_name}.jpg"
                    ))

                    for k in range(5):
                        aug_img = aug_transform(img)
                        save_image(aug_img, os.path.join(
                            OUT_ROOT, split_name, cls_name, f"aug{k+1}_{base_name}.jpg"
                        ))
                else:
                    save_image(img, os.path.join(
                        OUT_ROOT, split_name, cls_name, img_file
                    ))
            else:
                save_image(img, os.path.join(
                    OUT_ROOT, split_name, cls_name, img_file
                ))

print("\nDONE")