import matplotlib.pyplot as plt
import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import random
from torchvision import transforms
from PIL import Image

# ================= CONFIG =================
PRETRAINED_SIZE = (256, 256)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ================= JOINT TRANSFORM =================
from torchvision import transforms
from PIL import Image
import torch

class PadToSize:
    def __init__(self, target_size):
        """
        target_size: tuple (H, W)
        """
        self.target_size = target_size

    def __call__(self, img):
        if isinstance(img, Image.Image):
            w, h = img.size  # PIL Image: size = (width, height)
        else:
            # Tensor or NumPy array: shape = (C, H, W) hoặc (H, W, C)
            if isinstance(img, torch.Tensor):
                if img.ndim == 3:
                    h, w = img.shape[1], img.shape[2]  # (C,H,W)
                else:
                    raise ValueError(f"Unexpected tensor shape: {img.shape}")
            else:
                # NumPy array
                if img.ndim == 3:
                    h, w = img.shape[:2]  # (H,W,C)
                elif img.ndim == 2:
                    h, w = img.shape
                else:
                    raise ValueError(f"Unexpected array shape: {img.shape}")

        pad_w = max(self.target_size[1] - w, 0)
        pad_h = max(self.target_size[0] - h, 0)

        if isinstance(img, Image.Image):
            # (left, top, right, bottom)
            img = transforms.functional.pad(img, (0, 0, pad_w, pad_h))
        else:  # Tensor
            # (left, right, top, bottom)
            img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h))
        return img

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
        transforms.RandomCrop((240,240)),
        PadToSize(PRETRAINED_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    train_mask_tfms = transforms.Compose([
        transforms.Resize(PRETRAINED_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.RandomCrop((240,240)),
        PadToSize(PRETRAINED_SIZE),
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
def get_dataloaders(img_root="data_classification",
                    mask_root="data_classification_mask_png",
                    batch_size=32,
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

    return loaders

# Create dataloaders
dataloaders = get_dataloaders(batch_size=32)

def visualize_batch(dataloader, num_samples=4):
    """
    Hiển thị ảnh + mask từ dataloader.
    
    Args:
        dataloader: PyTorch DataLoader
        num_samples: số lượng ảnh muốn hiển thị
    """
    # Lấy 1 batch
    for x, y in dataloader:
        # x: (B,4,H,W)
        batch_size = x.size(0)
        num_show = min(num_samples, batch_size)
        
        for i in range(num_show):
            img_tensor = x[i, :3]  # RGB
            mask_tensor = x[i, 3]  # Mask
            
            # Chuyển về numpy
            img_np = img_tensor.permute(1,2,0).cpu().numpy()
            mask_np = mask_tensor.cpu().numpy()
            
            # Undo normalize (nếu muốn)
            img_np = img_np * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
            img_np = np.clip(img_np, 0, 1)
            
            # Vẽ
            fig, axs = plt.subplots(1,2, figsize=(8,4))
            axs[0].imshow(img_np)
            axs[0].set_title("Image")
            axs[0].axis("off")
            
            axs[1].imshow(mask_np, cmap="gray")
            axs[1].set_title("Mask")
            axs[1].axis("off")
            
            plt.show()
        break  # chỉ lấy 1 batch

# Ví dụ sử dụng:
visualize_batch(dataloaders["train"], num_samples=10)
