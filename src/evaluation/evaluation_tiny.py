import os
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "data_split_11_25/test"
MODEL_PATH = "ssh_train_11_29/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
IMG_SIZE = 512
NUM_CLASSES = 12
RESULT_DIR = "results"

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

def build_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def load_dataset(data_dir, batch_size):
    tfms = build_transforms()
    dataset = datasets.ImageFolder(data_dir, transform=tfms)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return dataset, loader

def load_model(model_path, num_classes, device):
    model = ConvNeXtWithFeatures(num_classes)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model

def run_inference(model, loader, device):
    all_preds, all_labels = [], []
    start = time.time()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits, _ = model(images)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    total_time = time.time() - start
    return np.array(all_labels), np.array(all_preds), total_time

def save_report(all_labels, all_preds, class_names, total_time, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    accuracy = np.mean(all_labels == all_preds)
    report = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4
    )

    with open(f"{out_dir}/classification_report_val.txt", "w") as f:
        f.write(report)
        f.write("\n\n--- Inference Speed ---\n")
        f.write(f"Total images: {len(all_labels)}\n")
        f.write(f"Total inference time: {total_time:.2f} s\n")
        f.write(f"Average per image: {total_time/len(all_labels)*1000:.2f} ms\n")
        f.write(f"FPS: {len(all_labels)/total_time:.2f}\n")

    print("\nClassification Report:\n", report)
    print(f"Saved to {out_dir}/classification_report_val.txt")

    return accuracy

def plot_confusion_matrix(all_labels, all_preds, class_names, out_dir):
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    plt.figure(figsize=(15, 11))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Proportion'}
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f"{out_dir}/confusion_matrix_detailed_val.png", dpi=300)
    plt.close()

    print(f"Confusion matrix saved to {out_dir}/confusion_matrix_detailed_val.png")

def save_misclassified_images(dataset, all_labels, all_preds, class_names, out_dir="misclassified/misclassified_val"):
    os.makedirs(out_dir, exist_ok=True)

    # Tạo sẵn thư mục cho từng lớp
    for cls in class_names:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)

    # Duyệt qua từng ảnh
    for idx, (gt, pred) in enumerate(zip(all_labels, all_preds)):
        if gt == pred:
            continue  # đúng thì bỏ qua

        img_path, _ = dataset.samples[idx]
        cls_name = class_names[gt]
        pred_name = class_names[pred]

        # Load ảnh
        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Ghi text
        text_gt = f"GT: {cls_name}"
        text_pred = f"Pred: {pred_name}"

        cv2.putText(img, text_gt, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(img, text_pred, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Lưu vào folder theo lớp thật
        save_path = os.path.join(out_dir, cls_name, os.path.basename(img_path))
        cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    print(f"[OK] Saved misclassified images into: {out_dir}")


def main():
    # Load dataset
    dataset, loader = load_dataset(DATA_DIR, BATCH_SIZE)
    class_names = dataset.classes

    # Load model
    model = load_model(MODEL_PATH, NUM_CLASSES, DEVICE)

    # Inference
    labels, preds, total_time = run_inference(model, loader, DEVICE)

    # Save report
    accuracy = save_report(labels, preds, class_names, total_time, RESULT_DIR)

    # Confusion matrix
    plot_confusion_matrix(labels, preds, class_names, RESULT_DIR)

    # Save misclassified images
    # save_misclassified_images(dataset, labels, preds, class_names, out_dir="misclassified/misclassified_test")

    # Summary
    print(f"\nOverall Accuracy: {accuracy*100:.2f}%")
    print(f"Total inference time: {total_time:.2f}s")
    print(f"Average per image: {total_time/len(labels)*1000:.2f} ms")
    print(f"FPS: {len(labels)/total_time:.2f}")
    print("Results saved in:", RESULT_DIR)


if __name__ == "__main__":
    main()