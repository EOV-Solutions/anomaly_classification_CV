import torch
import torch.onnx
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

# Config
MODEL_PATH = "checkpoints/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ONNX_PATH = "convnext_tiny.onnx"
BATCH = 16
IMG_SIZE = 512
NUM_CLASSES = 12

# Model Definition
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

# Load Model
model = ConvNeXtWithFeatures(num_classes=NUM_CLASSES)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict['model_state_dict'])
model = model.to(DEVICE)
model.eval()

# Dummy Input
dummy_input = torch.randn(BATCH, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)

# Export to ONNX
torch.onnx.export(
    model,                      # mô hình PyTorch
    dummy_input,                # input mẫu
    "convnext_tiny.onnx",       # tên file ONNX sẽ lưu
    export_params=True,          # lưu cả trọng số
    opset_version=17,            # opset mới để tương thích ONNX Runtime
    do_constant_folding=True,    # tối ưu hằng số
    input_names=['input'],       
    output_names=['output'],     
    dynamic_axes={
        'input': {0: 'batch_size'},   # hỗ trợ batch size động
        'output': {0: 'batch_size'}
    }
)

print(f"Model has been converted to ONNX and saved at {ONNX_PATH}")