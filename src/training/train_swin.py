import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import time, copy, os
from models.swin_transformer_v2 import SwinTransformerV2
import os
import random
from torchvision import transforms
from PIL import Image

# ================= CONFIG =================
PRETRAINED_SIZE = (512, 512)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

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
    train_img_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),   
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.RandomCrop(PRETRAINED_SIZE, padding=10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    train_mask_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.RandomCrop(PRETRAINED_SIZE, padding=10),
        transforms.ToTensor()
    ])
    val_img_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    val_mask_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),
        transforms.ToTensor()
    ])

    train_jtfm = JointTransformWrapper(train_img_tfms, train_mask_tfms)
    val_jtfm   = JointTransformWrapper(val_img_tfms, val_mask_tfms)

    return train_jtfm, val_jtfm, val_jtfm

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

# ================= DATALOADER =================
def get_dataloaders(img_root="data/processed/data_split_12_4_Swin_Transformer_image",
                    mask_root="data/processed/data_split_12_4_Swin_Transformer_mask",
                    batch_size=16,
                    num_workers=4):
    train_tfm, val_tfm, test_tfm = get_transforms()

    train_ds = ImageMaskDataset(os.path.join(img_root,"train"),
                                os.path.join(mask_root,"train"),
                                transform=train_tfm)
    val_ds   = ImageMaskDataset(os.path.join(img_root,"val"),
                                os.path.join(mask_root,"val"),
                                transform=val_tfm)
    test_ds  = ImageMaskDataset(os.path.join(img_root,"test"),
                                os.path.join(mask_root,"test"),
                                transform=test_tfm)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True),
    }

    print(f"\nLoaded dataset:")
    print(f"  Train: {len(train_ds)}")
    print(f"  Val:   {len(val_ds)}")
    print(f"  Test:  {len(test_ds)}")


    class_root = os.path.join(img_root, "train")
    class_names = sorted([d for d in os.listdir(class_root) 
                          if os.path.isdir(os.path.join(class_root, d))])

    print("\nClasses:")
    for idx, cls in enumerate(class_names):
        print(f"  {idx}: {cls}")

    return loaders

# Create dataloaders
dataloaders = get_dataloaders(batch_size=8)

# ================= CONFIG =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPOCHS = 200
LR = 1e-4
WARMUP_EPOCHS = 3
CHECKPOINT_DIR = "checkpoints_swinv2"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
writer = SummaryWriter(log_dir="runs/swinv2_training")

RESUME_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")

NUM_CLASSES = 12  # số lớp
IMG_SIZE = 512
IN_CHANS = 4      # RGB + mask
EMBED_DIM = 96

# ================= MODEL =================
model = SwinTransformerV2(
    img_size=IMG_SIZE,
    patch_size=4,
    in_chans=IN_CHANS,
    num_classes=NUM_CLASSES,
    embed_dim=EMBED_DIM,
    depths=[2,2,6,2],
    num_heads=[3,6,12,24],
    window_size=8,
    drop_path_rate=0.3,
).to(DEVICE)

# Load pretrain nếu không resume
if not os.path.exists(RESUME_PATH):
    # Nếu muốn load pretrained SwinV2 Tiny 3->4 channels
    checkpoint = torch.load('swinv2_tiny_patch4_window8_256.pth', map_location='cpu', weights_only=True)
    state_dict = checkpoint['model']
    # adapt patch_embed 3->4 channels
    old_weight = state_dict['patch_embed.proj.weight']
    new_weight = torch.cat([old_weight, old_weight.mean(dim=1, keepdim=True)], dim=1)
    state_dict['patch_embed.proj.weight'] = new_weight
    # remove head
    state_dict.pop('head.weight', None)
    state_dict.pop('head.bias', None)
    # remove attn_mask to avoid size mismatch
    for k in list(state_dict.keys()):
        if "attn_mask" in k:
            state_dict.pop(k)
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)

# ================= LOSS =================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            at = self.alpha[targets] if isinstance(self.alpha, torch.Tensor) else self.alpha
            loss = at * loss
        return loss.mean() if self.reduction=='mean' else loss.sum()

# Focal loss alpha
ALPHA = 0.3

# ---------------- LOSS FUNCTIONS ----------------
criterion_ce = nn.CrossEntropyLoss()
criterion_focal = FocalLoss(gamma=2.0)

# ================= OPTIMIZER & SCHEDULER =================

optimizer = optim.AdamW(model.parameters(),lr=LR, weight_decay=1e-4)

warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=WARMUP_EPOCHS)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS)
scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS])

# ================= RESUME FUNCTION =================
def load_last_checkpoint(model, optimizer, scheduler, path, device):
    if not os.path.exists(path):
        print("No checkpoint found → Training from scratch.")
        return 0, 0.0, 0

    print(f"Loading checkpoint: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=True)

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])

    start_epoch = ckpt["epoch"]
    best_f1 = ckpt.get("best_f1", 0.0)
    counter = ckpt.get("counter", 0)

    print(f"Resumed from epoch {start_epoch} | best_f1={best_f1:.4f} | counter={counter}")
    return start_epoch, best_f1, counter

# ================= TRAIN LOOP =================
if os.path.exists(RESUME_PATH):
    start_epoch, best_f1, counter = load_last_checkpoint(
        model, optimizer, scheduler, RESUME_PATH, DEVICE
    )
else:
    start_epoch = 0
    best_f1 = 0.0
    counter = 0
patience = 30

best_model_wts = copy.deepcopy(model.state_dict())

def train_model(model, dataloaders, num_epochs=NUM_EPOCHS, start_epoch=0):
    global best_f1, counter, best_model_wts
    since = time.time()
    model.to(DEVICE)

    # Đảm bảo thư mục checkpoint tồn tại
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-"*50)

        for phase in ["train","val"]:
            if phase=="train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            preds_all, labels_all = [], []

            for inputs, labels in tqdm(dataloaders[phase], desc=f"{phase.capitalize()} Epoch {epoch+1}"):
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase=="train"):
                    logits = model(inputs)
                    loss_ce = criterion_ce(logits, labels)
                    loss_focal = criterion_focal(logits, labels)
                    loss = (1 - ALPHA) * loss_ce + ALPHA * loss_focal
                    _, preds = torch.max(logits,1)

                    if phase=="train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                preds_all.extend(preds.cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            acc = accuracy_score(labels_all, preds_all)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels_all, preds_all, average="weighted", zero_division=0
            )

            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {acc:.4f} | "
                  f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

            # tensorboard
            writer.add_scalar(f"{phase}/loss", epoch_loss, epoch)
            writer.add_scalar(f"{phase}/accuracy", acc, epoch)
            writer.add_scalar(f"{phase}/f1_score", f1, epoch)
            writer.add_scalar(f"{phase}/precision", precision, epoch)
            writer.add_scalar(f"{phase}/recall", recall, epoch)

            if phase=="val":
                scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                writer.add_scalar("lr", current_lr, epoch)

                # Save best model
                if f1 > best_f1:
                    best_f1 = f1
                    counter = 0
                    best_model_wts = copy.deepcopy(model.state_dict())

                    best_path = os.path.join(CHECKPOINT_DIR, f"best_model_epoch_{epoch+1}.pth")
                    torch.save(best_model_wts, best_path)
                    print(f"Saved best model: {best_path}")

                else:
                    counter += 1
                    if counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        model.load_state_dict(best_model_wts)
                        return model
        
        # Save last checkpoint
        current_lr = optimizer.param_groups[0]['lr']
        
        checkpoint = {
            "epoch": epoch + 1,                # lưu epoch tiếp theo để resume
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_f1": best_f1,
            "counter": counter,
            "current_lr": current_lr
        }

        ckpt_path = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")
        torch.save(checkpoint, ckpt_path)
        print(f"Saved last checkpoint: {ckpt_path}")

    model.load_state_dict(best_model_wts)
    return model

# ================= RUN =================
torch.cuda.empty_cache()
trained_model = train_model(model, dataloaders, num_epochs=NUM_EPOCHS, start_epoch=start_epoch)
torch.save(trained_model.state_dict(), os.path.join(CHECKPOINT_DIR, "swinv2_best.pth"))
writer.close()
print("Training finished. Best model saved to:", CHECKPOINT_DIR)