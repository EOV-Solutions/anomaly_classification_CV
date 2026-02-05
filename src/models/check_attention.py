import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from swin_transformer_v2 import SwinTransformerV2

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

# Đọc ảnh
img_path = "597_job_IMG_0745_frame_041380.jpg"
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (256,256))  # resize cho model

img_t = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float() / 255.0  # (1,3,256,256)

# Đọc polygon YOLO
txt_path = "597_job_IMG_0745_frame_041380.txt"
poly_normalized = []
with open(txt_path, "r") as f:
    for line in f:
        line = line.strip().split()[1:]  # bỏ class ID
        poly_normalized = [float(x) for x in line]

# Lấy kích thước ảnh gốc hoặc resize theo feature map
H, W = 256, 256   # ví dụ
mask_np = polygon_to_mask(H, W, poly_normalized)  # mask 0/1

mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)

# Tạo input 4 kênh
inp = torch.cat([img_t, mask_t], dim=1)  # (1,4,256,256)

# Load model
model = SwinTransformerV2(
    img_size=256,
    patch_size=4,
    in_chans=4,
    num_classes=11,
    embed_dim=96,
    depths=[2,2,6,2],
    num_heads=[3,6,12,24],
    window_size=8,
    drop_path_rate=0.2,
)

# load pretrained (ignore head)
checkpoint = torch.load('swinv2_tiny_patch4_window8_256.pth', map_location='cpu', weights_only=True)

state_dict = checkpoint['model']

# Loại bỏ head
state_dict.pop('head.weight', None)
state_dict.pop('head.bias', None)

# Nếu patch embedding cần 4 kênh, chỉnh lại
old_weight = state_dict['patch_embed.proj.weight']  # shape [C_out, 3, 4, 4]
new_weight = torch.cat([old_weight, old_weight.mean(dim=1, keepdim=True)], dim=1)
state_dict['patch_embed.proj.weight'] = new_weight

# Load
model.load_state_dict(state_dict, strict=False)

model.eval()

x = model.patch_embed(inp)  # (B,L,C)
block = model.layers[0].blocks[0]
x_out, attn_map = block(x, mask=mask_t)

def visualize_attention_with_image(attn_windows, mask, img, window_size=8):
    """
    attn_windows: (nW*B, num_heads, N, N)
    mask: (1,1,H,W)
    img: (1,3,H,W) hoặc (H,W,3) numpy, giá trị 0-1
    """
    if isinstance(img, torch.Tensor):
        img_np = img[0].permute(1,2,0).cpu().numpy()
    else:
        img_np = img

    B, C, H, W = mask.shape[0], 1, mask.shape[2], mask.shape[3]
    N = attn_windows.shape[2]

    # mean across heads
    attn_mean = attn_windows.mean(1).detach().cpu().numpy()  # nW*B, N, N
    attn_token = attn_mean.sum(-1)  # nW*B, N

    # reshape windows back to image
    H_ws = W_ws = int(np.sqrt(N))
    attn_windows_img = attn_token.reshape(-1, H_ws, W_ws)
    attn_image = np.zeros((H,W))
    for i in range(attn_windows_img.shape[0]):
        attn_image += cv2.resize(attn_windows_img[i], (W,H))
    attn_image /= attn_windows_img.shape[0]

    mask_np = mask[0,0].cpu().numpy()

    plt.figure(figsize=(12,6))

    # Heatmap attention
    plt.subplot(1,2,1)
    plt.imshow(attn_image, cmap='hot')
    plt.imshow(mask_np, cmap='jet', alpha=0.3)
    plt.title("Attention Heatmap")
    plt.axis('off')

    # Image + mask overlay
    plt.subplot(1,2,2)
    plt.imshow(img_np)
    plt.imshow(mask_np, cmap='jet', alpha=0.3)
    plt.title("Resized Image + Mask")
    plt.axis('off')

    plt.show()

visualize_attention_with_image(attn_map, mask_t, img_t)