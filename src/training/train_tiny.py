from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from torch.utils.tensorboard import SummaryWriter
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os
import time
import copy

PRETRAINED_SIZE = 512
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Transform
def get_transforms():
    train_tfms = transforms.Compose([       
        transforms.Resize((PRETRAINED_SIZE, PRETRAINED_SIZE)),   
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.RandomCrop(PRETRAINED_SIZE, padding = 10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((PRETRAINED_SIZE, PRETRAINED_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    test_tfms = val_tfms
    return train_tfms, val_tfms, test_tfms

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

FIXED_CLASS_TO_IDX = {cls: i for i, cls in enumerate(FIXED_CLASSES)}

def imagefolder_with_fixed_classes(root, transform, fixed_class_to_idx):
    dataset = datasets.ImageFolder(root, transform=transform)
    dataset.class_to_idx = fixed_class_to_idx
    dataset.classes = list(fixed_class_to_idx.keys())

    # Rebuild samples theo class_to_idx mới
    new_samples = []
    for class_name, class_idx in fixed_class_to_idx.items():
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            print(f"[WARNING] Missing class folder: {class_dir}")
            continue
        
        for fname in os.listdir(class_dir):
            path = os.path.join(class_dir, fname)
            if os.path.isfile(path) and fname.lower().endswith(("jpg", "jpeg", "png")):
                new_samples.append((path, class_idx))

    dataset.samples = new_samples
    dataset.imgs = new_samples  

    return dataset

# DataLoader
def get_dataloaders(data_dir, batch_size=32, num_workers=4):
    train_tfms, val_tfms, test_tfms = get_transforms()

    datasets_dict = {
        "train": imagefolder_with_fixed_classes(
            f"{data_dir}/train", train_tfms, FIXED_CLASS_TO_IDX
        ),
        "val": imagefolder_with_fixed_classes(
            f"{data_dir}/val", val_tfms, FIXED_CLASS_TO_IDX
        ),
        "test": imagefolder_with_fixed_classes(
            f"{data_dir}/test", test_tfms, FIXED_CLASS_TO_IDX
        )
    }

    dataloaders = {
        x: DataLoader(
            datasets_dict[x],
            batch_size=batch_size,
            shuffle=True if x == "train" else False,
            num_workers=num_workers,
            pin_memory=True
        )
        for x in ["train", "val", "test"]
    }

    print(f"Loaded dataset: {len(datasets_dict['train'])} train, {len(datasets_dict['val'])} val, {len(datasets_dict['test'])} test samples.")
    print(f"Classes: {datasets_dict['train'].classes}")
    return dataloaders, datasets_dict

# Create dataloaders for train, val, and test sets
dataloaders, datasets_dict = get_dataloaders(data_dir="data/processed/data_split", batch_size=16)

# Separate dataloaders for clarity
train_loader = dataloaders["train"]
val_loader = dataloaders["val"]
test_loader = dataloaders["test"]

for _ in tqdm(dataloaders["train"], desc="Loading train batches", total=len(dataloaders["train"])):
    pass
for _ in tqdm(dataloaders["val"], desc="Loading val batches", total=len(dataloaders["val"])):
    pass
for _ in tqdm(dataloaders["test"], desc="Loading test batches", total=len(dataloaders["test"])):
    pass

images, labels = next(iter(dataloaders["train"]))
print(f"Batch shape: {images.shape}, Labels: {labels}")

class ConvNeXtWithFeatures(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base_model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        in_features = base_model.classifier[2].in_features
        self.features = base_model.features
        self.avgpool = base_model.avgpool
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        feats = self.features(x)
        feats = self.avgpool(feats)
        feats = torch.flatten(feats, 1)
        out = self.classifier(feats)
        return out, feats

OUTPUT_DIM = len(datasets_dict["train"].classes)
model = ConvNeXtWithFeatures(num_classes=OUTPUT_DIM)
def count_parameters(model):
    """Count total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"The model has {count_parameters(model):,} trainable parameters")

# --- Focal Loss ---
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
        return loss.mean() if self.reduction == 'mean' else loss.sum()

# --- Center Loss ---
class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim, device='cpu'):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim).to(device))

    def forward(self, features, labels):
        batch_size = features.size(0)
        centers_batch = self.centers[labels]
        loss = ((features - centers_batch).pow(2).sum(dim=1)).sum() / (2.0 * batch_size)
        return loss

# ========================= CONFIG =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPOCHS = 200
LR = 1e-4
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
writer = SummaryWriter(log_dir="runs/convnext_tiny_training")
model.to(DEVICE)

# ---------------- LOSS FUNCTIONS ----------------
criterion_ce = nn.CrossEntropyLoss()
criterion_focal = FocalLoss(gamma=2.0)
criterion_center = CenterLoss(num_classes=12, feat_dim=768, device=DEVICE)

ALPHA = 0.3            # CE/Focal mix
LAMBDA_CENTER = 0.001  # regularization weight
WARMUP_EPOCHS = 3

# ---------------- OPTIMIZERS ---------------- 
optimizer_model = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=0.05
)
optimizer_center = optim.SGD(
    criterion_center.parameters(),  
    lr=0.5
)

# Warmup + Cosine Scheduler
warmup_scheduler = LinearLR(optimizer_model, start_factor=0.1, total_iters=WARMUP_EPOCHS)
cosine_scheduler = CosineAnnealingLR(optimizer_model, T_max=NUM_EPOCHS - WARMUP_EPOCHS)
scheduler = SequentialLR(
    optimizer_model,
    schedulers=[warmup_scheduler, cosine_scheduler],
    milestones=[WARMUP_EPOCHS]
)

# Early stopping setup
best_f1 = 0.0
patience = 50
counter = 0
best_model_wts = copy.deepcopy(model.state_dict())

def _move_optimizer_state_to_device(optimizer, device):
    for state in optimizer.state.values():
        for k, v in list(state.items()):
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)

# ========================= TRAIN FUNCTION =========================
def train_model(model, dataloaders, num_epochs=NUM_EPOCHS, start_epoch=0):
    global best_f1, counter, best_model_wts
    since = time.time()
    # model is already on DEVICE (moved before optimizer creation / checkpoint load)

    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()

            running_loss = 0.0
            preds_all, labels_all = [], []

            for inputs, labels in tqdm(dataloaders[phase], desc=f"{phase.capitalize()} Epoch {epoch+1}"):
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

                optimizer_model.zero_grad()
                optimizer_center.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)

                    # Handle (logits, features)
                    if isinstance(outputs, tuple):
                        logits, features = outputs
                    else:
                        features = model.forward_features(inputs)
                        logits = model.head(features)

                    # ---- Losses ----
                    loss_ce = criterion_ce(logits, labels)
                    loss_focal = criterion_focal(logits, labels)
                    loss_center = criterion_center(features, labels)
                    loss = (1 - ALPHA) * loss_ce + ALPHA * loss_focal + LAMBDA_CENTER * loss_center

                    _, preds = torch.max(logits, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer_model.step()
                        optimizer_center.step()

                running_loss += loss.item() * inputs.size(0)
                preds_all.extend(preds.cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

            # ---- Epoch metrics ----
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            acc = accuracy_score(labels_all, preds_all)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels_all, preds_all, average="weighted", zero_division=0
            )

            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {acc:.4f} | "
                  f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

            # ---- TensorBoard ----
            writer.add_scalar(f"{phase}/loss", epoch_loss, epoch)
            writer.add_scalar(f"{phase}/accuracy", acc, epoch)
            writer.add_scalar(f"{phase}/precision", precision, epoch)
            writer.add_scalar(f"{phase}/recall", recall, epoch)
            writer.add_scalar(f"{phase}/f1_score", f1, epoch)

            # ---- Scheduler + checkpoint ----
            if phase == "val":
                scheduler.step()

                # Log learning rate
                current_lr = optimizer_model.param_groups[0]["lr"]
                writer.add_scalar("lr", current_lr, epoch)

                # ---- Save best model ----
                if f1 > best_f1:
                    best_f1 = f1
                    counter = 0
                    best_model_wts = copy.deepcopy(model.state_dict())

                    save_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": best_model_wts,
                        "optimizer_model": optimizer_model.state_dict(),
                        "optimizer_center": optimizer_center.state_dict(),
                        "best_f1": best_f1,
                    }, save_path)

                    print(f"Best model updated at epoch {epoch+1} (F1={best_f1:.4f})")
                else:
                    counter += 1
                    if counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        model.load_state_dict(best_model_wts)
                        total_time = time.time() - since
                        print(f"Training complete in {total_time//60:.0f}m {total_time%60:.0f}s")
                        return model

                # ---- Save checkpoint every 5 epochs ----
                if (epoch + 1) % 5 == 0:
                    ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch+1}.pth")
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_model": optimizer_model.state_dict(),
                        "optimizer_center": optimizer_center.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "counter": counter,
                        "current_lr": current_lr,
                        "best_f1": best_f1,
                    }, ckpt_path)
                    print(f"Checkpoint saved at epoch {epoch+1}")

                # ---- Save last checkpoint ----
                last_ckpt_path = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_model": optimizer_model.state_dict(),
                    "optimizer_center": optimizer_center.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "counter": counter,
                    "current_lr": current_lr,
                    "best_f1": best_f1,
                }, last_ckpt_path)

    total_time = time.time() - since
    print(f"Training complete in {total_time//60:.0f}m {total_time%60:.0f}s")

    model.load_state_dict(best_model_wts)
    return model

# ========================= RESUME TRAINING =========================
RESUME_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pth")
START_EPOCH = 0

if os.path.exists(RESUME_PATH):
    print(f"==> Loading checkpoint from {RESUME_PATH}")
    checkpoint = torch.load(RESUME_PATH, map_location=DEVICE, weights_only=True)

    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])

    # Load optimizers
    optimizer_model.load_state_dict(checkpoint["optimizer_model"])
    optimizer_center.load_state_dict(checkpoint["optimizer_center"])

    _move_optimizer_state_to_device(optimizer_model, DEVICE)
    _move_optimizer_state_to_device(optimizer_center, DEVICE)

    # Load scheduler
    scheduler.load_state_dict(checkpoint["scheduler_state"])

    # Load training state
    best_f1 = checkpoint.get("best_f1", 0.0)
    counter = checkpoint.get("counter", 0)
    START_EPOCH = checkpoint.get("epoch", 1)

    print(f"Resume from epoch {START_EPOCH}, best_f1={best_f1:.4f}, counter={counter}")
else:
    print("No checkpoint found. Training from scratch.")

torch.cuda.empty_cache()
trained_model = train_model(model, dataloaders, num_epochs=NUM_EPOCHS, start_epoch=START_EPOCH)

torch.save(trained_model.state_dict(), os.path.join(CHECKPOINT_DIR, "convnext_tiny_best.pth"))
writer.close()
print("Training finished. Best model saved to:", CHECKPOINT_DIR)