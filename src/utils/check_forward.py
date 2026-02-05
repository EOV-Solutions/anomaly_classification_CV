import torch
from models.swin_transformer_v2 import SwinTransformerV2
import cv2
import numpy as np

def polygon_to_mask(h, w, polygon_normalized):
    """
    polygon_normalized: list of floats [x1,y1,x2,y2,...] normalized in [0,1]
    returns uint8 mask HxW with 0/1
    """
    pts = np.array(polygon_normalized, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    pts = pts.astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask

# create model with in_chans=4
model = SwinTransformerV2(
    img_size=512,
    patch_size=4,
    in_chans=4,
    num_classes=11,
    embed_dim=96,
    depths=[2,2,6,2],
    num_heads=[3,6,12,24],
    window_size=8,
    drop_path_rate=0.2,
)

# Load pretrained
checkpoint = torch.load('swinv2_tiny_patch4_window8_256.pth', map_location='cpu', weights_only=True)
state_dict = checkpoint['model']

# ========== 1️⃣ Adapt patch embed 3 → 4 channels ==========
old_weight = state_dict['patch_embed.proj.weight']   # (96, 3, 4, 4)
new_weight = torch.cat([
    old_weight,
    old_weight.mean(dim=1, keepdim=True)
], dim=1)  # → (96, 4, 4, 4)

state_dict['patch_embed.proj.weight'] = new_weight

# ========== 2️⃣ Remove head.weight / head.bias ==========
state_dict.pop("head.weight", None)
state_dict.pop("head.bias", None)
for k in list(state_dict.keys()):
    if "attn_mask" in k:
        state_dict.pop(k)

# Load
msg = model.load_state_dict(state_dict, strict=False)
print(msg)     # expect: missing keys ['head.weight', 'head.bias']

# Đọc ảnh
img_path = "527_job_20241207_094154_EF_frame_3060_id0_obj0.jpg"
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (512,512))  # resize cho model

img_t = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float() / 255.0  # (1,3,512,512)

# Đọc polygon YOLO
txt_path = "527_job_20241207_094154_EF_frame_3060_id0_obj0.txt"
poly_normalized = []
with open(txt_path, "r") as f:
    for line in f:
        line = line.strip().split()[1:]  # bỏ class ID
        poly_normalized = [float(x) for x in line]

# Lấy kích thước ảnh gốc hoặc resize theo feature map
H, W = 512, 512  # ví dụ
mask_np = polygon_to_mask(H, W, poly_normalized)  # mask 0/1

mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)

# Tạo input 4 kênh
inp = torch.cat([img_t, mask_t], dim=1)  

logits = model(inp)
print("logits", logits.shape)