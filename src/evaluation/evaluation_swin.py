import os
from PIL import Image
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import time
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from models.swin_transformer_v2 import SwinTransformerV2
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms
import random

# ================= CONFIG =================
PRETRAINED_SIZE = (512, 512)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
BATCH_SIZE = 8
NUM_CLASSES = 12
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints_swinv2/swinv2_best.pth"  # trained model
IMG_ROOT = "data_split_12_4_Swin_Transformer_image/test"
MASK_ROOT = "data_split_12_4_Swin_Transformer_mask/test"

# ================= CUSTOM DATASET =================
class ImageMaskDataset(Dataset):
    """
    Dataset đọc ảnh RGB + mask PNG 1 kênh.
    """
    def __init__(self, img_dir, mask_dir, transform=None):
        self.transform = transform
        self.img_paths = []
        self.mask_paths = []
        missing_masks = []

        for cls in os.listdir(img_dir):
            cls_img_dir = os.path.join(img_dir, cls)
            cls_mask_dir = os.path.join(mask_dir, cls)
            if not os.path.isdir(cls_img_dir) or not os.path.isdir(cls_mask_dir):
                continue

            for fname in os.listdir(cls_img_dir):
                if not fname.lower().endswith((".jpg",".jpeg",".png")):
                    continue
                img_path = os.path.join(cls_img_dir, fname)
                mask_path = os.path.join(cls_mask_dir, os.path.splitext(fname)[0]+".png")
                if os.path.exists(mask_path):
                    self.img_paths.append(img_path)
                    self.mask_paths.append(mask_path)
                else:
                    missing_masks.append(img_path)

        if missing_masks:
            out_file = f"missing_masks_{os.path.basename(img_dir)}.txt"
            with open(out_file, "w") as f:
                f.write("\n".join(missing_masks))
            print(f"[WARN] {len(missing_masks)} images missing masks → saved to {out_file}")

        if len(self.img_paths) == 0:
            raise ValueError(f"No valid images in {img_dir}")

        print(f"Loaded {len(self.img_paths)} samples from {img_dir}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]

        # ==== READ IMAGE ====
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 1 channel mask

        if self.transform:
            img, mask = self.transform(img, mask)

        # Mask -> 0-1 float
        mask = mask.float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        # 4-channel input: RGB + mask
        x = torch.cat([img, mask], dim=0)

        # Label từ tên folder (giữ như trước)
        folder = os.path.basename(os.path.dirname(img_path))
        label = int(folder.split("_")[0])

        return x, label

class JointTransformWrapper:
    """
    Wrapper để đồng bộ transform giữa image và mask
    """
    def __init__(self, tfm_img, tfm_mask):
        self.tfm_img = tfm_img
        self.tfm_mask = tfm_mask

    def __call__(self, img, mask):
        seed = np.random.randint(0, 999999)
        random.seed(seed)
        torch.manual_seed(seed)
        img = self.tfm_img(img)
        random.seed(seed)
        torch.manual_seed(seed)
        mask = self.tfm_mask(mask)
        return img, mask

# ================= TRANSFORMS =================
def get_transforms():
    test_img_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    test_mask_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),
        transforms.ToTensor()
    ])

    test_jtfm   = JointTransformWrapper(test_img_tfms, test_mask_tfms)

    return test_jtfm

# ================= DATALOADER =================
test_dataset = ImageMaskDataset(IMG_ROOT, MASK_ROOT, transform=get_transforms())
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Loaded {len(test_dataset)} test images.")

class_names = [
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

# ================= MODEL =================
model = SwinTransformerV2(
    img_size=PRETRAINED_SIZE,
    patch_size=4,
    in_chans=4,
    num_classes=NUM_CLASSES,
    embed_dim=96,
    depths=[2,2,6,2],
    num_heads=[3,6,12,24],
    window_size=8,
    drop_path_rate=0.3,
).to(DEVICE)

# Load pretrained/finetuned checkpoint
state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.eval()

# ================== INFERENCE ==================
all_labels = []
all_preds  = []

total_time = 0.0
num_batches = 0

with torch.no_grad():
    for inputs, labels in tqdm(test_loader, desc="Inference"):
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        start_time = time.time()
        logits = model(inputs)
        end_time = time.time()

        total_time += (end_time - start_time)
        num_batches += 1

        preds = torch.argmax(logits, dim=1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

# ================== METRICS ==================
accuracy = accuracy_score(all_labels, all_preds)
report = classification_report(all_labels, all_preds, digits=4)
cm = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

print(f"\nTest Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:\n", report)

# ================== CONFUSION MATRIX PLOT ==================
# setup folder
os.makedirs("results", exist_ok=True)

# create annotation labels: count (percent)
annot_labels = np.empty_like(cm).astype(str)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        count = cm[i, j]
        percent = cm_norm[i, j] * 100
        annot_labels[i, j] = f"{count}\n({percent:.1f}%)"

plt.figure(figsize=(12,10))
sns.heatmap(cm_norm, annot=annot_labels, fmt="", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Proportion'})

plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.title("Confusion Matrix", fontsize=14)
plt.tight_layout()
plt.savefig("results/confusion_matrix_detailed.png", dpi=300)
plt.show()

# ================== TIME METRICS ==================
avg_time_per_image = total_time / len(all_labels)
fps = len(all_labels) / total_time

print(f"\nTotal inference time: {total_time:.2f}s")
print(f"Average per image: {avg_time_per_image*1000:.2f} ms")
print(f"FPS (images/sec): {fps:.2f}")
print("Results saved in: ./results/")