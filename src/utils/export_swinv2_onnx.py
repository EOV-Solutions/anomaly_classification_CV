import torch
import torch.onnx

from models.swin_transformer_v2 import SwinTransformerV2  

CHECKPOINT_PATH = "checkpoints_swinv2/swinv2_best.pth"
ONNX_OUTPUT = "swinv2_best.onnx"
NUM_CLASSES = 12
DEVICE = "cpu"
IMG_SIZE = 512     

# ================= BUILD MODEL =================
model = SwinTransformerV2(
    img_size=IMG_SIZE,        
    patch_size=4,
    in_chans=4,
    num_classes=NUM_CLASSES,
    embed_dim=96,
    depths=[2,2,6,2],
    num_heads=[3,6,12,24],
    window_size=8,
    drop_path_rate=0.3,
)

# ================= LOAD CHECKPOINT =================
state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# ================= DUMMY INPUT =================
dummy_input = torch.zeros(1, 4, IMG_SIZE, IMG_SIZE, device=DEVICE)

# ================= EXPORT TO ONNX =================
torch.onnx.export(
    model,
    dummy_input,
    ONNX_OUTPUT,
    export_params=True,
    opset_version=14,                 
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes=None                
)

print("Export done:", ONNX_OUTPUT)