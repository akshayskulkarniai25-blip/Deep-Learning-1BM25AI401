"""
PROGRAM 3: RESIDUAL CNN AND TRANSFER LEARNING ON CIFAR-10
========================================================
Tasks:
1. Compare a plain CNN and a residual CNN.
2. Use data augmentation and batch normalization.
3. Compare frozen feature extraction and partial fine-tuning
   using pretrained MobileNetV3-Small.
4. Save feature-map and Grad-CAM visualizations.

Install:
    pip install torch torchvision numpy matplotlib pandas pillow

Run:
    python program3.py

This script uses a small CIFAR-10 subset so it is more practical on a CPU.
The pretrained MobileNetV3-Small weights are downloaded by torchvision
on the first run, so an internet connection is needed once.
"""

import os
import copy
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

# ------------------------- SETTINGS -------------------------
SEED = 42
DATA_DIR = "./data"
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# CPU-friendly subset. Increase these values if your computer is fast.
TRAIN_SAMPLES = 3000
TEST_SAMPLES = 1000
BATCH_SIZE = 64
EPOCHS_CNN = 4
EPOCHS_TRANSFER = 3
IMAGE_SIZE = 96
NUM_CLASSES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)
print("Preparing CIFAR-10 dataset...")

# ------------------------- DATASET --------------------------
# CIFAR-10 images are 32x32. Resize to 96x96 for MobileNetV3.
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomCrop(IMAGE_SIZE, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

train_full = datasets.CIFAR10(DATA_DIR, train=True, download=True,
                              transform=train_transform)
test_full = datasets.CIFAR10(DATA_DIR, train=False, download=True,
                             transform=test_transform)

train_indices = list(range(min(TRAIN_SAMPLES, len(train_full))))
test_indices = list(range(min(TEST_SAMPLES, len(test_full))))
train_set = Subset(train_full, train_indices)
test_set = Subset(test_full, test_indices)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0)
test_loader = DataLoader(Subset(test_full, test_indices),
                         batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

class_names = train_full.classes

# ------------------------- CNN MODELS -----------------------
class PlainCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(torch.flatten(x, 1))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = ResidualBlock(32, 32)
        self.layer2 = ResidualBlock(32, 64, stride=2)
        self.layer3 = ResidualBlock(64, 128, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        return self.fc(torch.flatten(x, 1))


# ------------------------- TRAIN / EVALUATE -----------------
def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


def train_model(model, train_loader, test_loader, epochs, learning_rate,
                name, optimizer_kind="adam"):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    if optimizer_kind == "sgd":
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=learning_rate, momentum=0.9)
    else:
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                               lr=learning_rate)
    history = []
    best_accuracy = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        start = time.time()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = 100.0 * correct / max(total, 1)
        val_loss, val_acc = evaluate(model, test_loader)
        history.append({
            "model": name, "epoch": epoch + 1,
            "train_loss": train_loss, "train_accuracy": train_acc,
            "test_loss": val_loss, "test_accuracy": val_acc
        })
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(f"{name} | Epoch {epoch+1}/{epochs} | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {val_acc:.2f}% "
              f"| {time.time()-start:.1f}s")

    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_best.pth")
    return model, history, best_accuracy


# ------------------------- PLAIN VS RESIDUAL ----------------
all_history = []
comparison = []

plain_model, plain_hist, plain_acc = train_model(
    PlainCNN(), train_loader, test_loader, EPOCHS_CNN, 0.001, "Plain CNN")
all_history.extend(plain_hist)
comparison.append({"model": "Plain CNN", "best_test_accuracy": plain_acc})

residual_model, residual_hist, residual_acc = train_model(
    ResidualCNN(), train_loader, test_loader, EPOCHS_CNN, 0.001, "Residual CNN")
all_history.extend(residual_hist)
comparison.append({"model": "Residual CNN", "best_test_accuracy": residual_acc})

# ------------------------- TRANSFER LEARNING ----------------
print("\nLoading pretrained MobileNetV3-Small...")
weights = models.MobileNet_V3_Small_Weights.DEFAULT
base_model = models.mobilenet_v3_small(weights=weights)

# Replace the final classifier layer for 10 CIFAR-10 classes.
in_features = base_model.classifier[-1].in_features
base_model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)

# Frozen feature extraction: train only the classifier.
for parameter in base_model.features.parameters():
    parameter.requires_grad = False

frozen_model, frozen_hist, frozen_acc = train_model(
    base_model, train_loader, test_loader, EPOCHS_TRANSFER,
    0.001, "Frozen Feature Extraction")
all_history.extend(frozen_hist)
comparison.append({"model": "Frozen Feature Extraction",
                   "best_test_accuracy": frozen_acc})

# Partial fine-tuning: unfreeze the last feature blocks and classifier.
fine_model = models.mobilenet_v3_small(weights=weights)
fine_model.classifier[-1] = nn.Linear(
    fine_model.classifier[-1].in_features, NUM_CLASSES)

for parameter in fine_model.features.parameters():
    parameter.requires_grad = False
for parameter in fine_model.features[-2:].parameters():
    parameter.requires_grad = True

fine_model, fine_hist, fine_acc = train_model(
    fine_model, train_loader, test_loader, EPOCHS_TRANSFER,
    0.0001, "Partial Fine Tuning")
all_history.extend(fine_hist)
comparison.append({"model": "Partial Fine Tuning",
                   "best_test_accuracy": fine_acc})

# ------------------------- SAVE TABLES ----------------------
history_df = pd.DataFrame(all_history)
comparison_df = pd.DataFrame(comparison)
history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)
comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

# ------------------------- PLOT RESULTS ---------------------
plt.figure(figsize=(9, 5))
plt.bar(comparison_df["model"], comparison_df["best_test_accuracy"])
plt.ylabel("Best test accuracy (%)")
plt.title("Plain CNN, Residual CNN and Transfer Learning Comparison")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=200)
plt.close()

for metric, filename, title in [
    ("train_accuracy", "training_accuracy.png", "Training Accuracy"),
    ("train_loss", "training_loss.png", "Training Loss")
]:
    plt.figure(figsize=(8, 5))
    for model_name, group in history_df.groupby("model"):
        plt.plot(group["epoch"], group[metric], marker="o", label=model_name)
    plt.xlabel("Epoch")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close()

# ------------------------- FEATURE MAP VISUALIZATION --------
def denormalize(tensor):
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1)


sample_images, sample_labels = next(iter(test_loader))
sample = sample_images[0:1].to(DEVICE)
feature_maps = None

def feature_hook(module, inputs, output):
    global feature_maps
    feature_maps = output.detach().cpu()

hook = residual_model.layer3.register_forward_hook(feature_hook)
residual_model.eval()
with torch.no_grad():
    _ = residual_model(sample)
hook.remove()

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
axes = axes.ravel()
axes[0].imshow(denormalize(sample[0]).permute(1, 2, 0))
axes[0].set_title("Input image")
for i in range(1, 8):
    axes[i].imshow(feature_maps[0, i - 1], cmap="viridis")
    axes[i].set_title(f"Feature map {i}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_maps.png", dpi=200)
plt.close()

# ------------------------- GRAD-CAM -------------------------
# Grad-CAM is generated for the final convolutional residual block.
activations = None
gradients = None

def forward_hook(module, inputs, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

target_layer = residual_model.layer3.conv2
h1 = target_layer.register_forward_hook(forward_hook)
h2 = target_layer.register_full_backward_hook(backward_hook)

residual_model.eval()
residual_model.zero_grad()
output = residual_model(sample)
predicted_class = output.argmax(dim=1).item()
output[0, predicted_class].backward()

weights_cam = gradients.mean(dim=(2, 3), keepdim=True)
cam = (weights_cam * activations).sum(dim=1, keepdim=True)
cam = torch.relu(cam)
cam = torch.nn.functional.interpolate(
    cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
    align_corners=False
)
cam = cam[0, 0].detach().cpu().numpy()
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

h1.remove()
h2.remove()

image_np = denormalize(sample[0]).permute(1, 2, 0).numpy()
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].imshow(image_np)
axes[0].set_title("Original image")
axes[1].imshow(image_np)
axes[1].imshow(cam, cmap="jet", alpha=0.45)
axes[1].set_title(f"Grad-CAM: {class_names[predicted_class]}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "gradcam.png", dpi=200)
plt.close()

# ------------------------- SUMMARY --------------------------
best_row = comparison_df.loc[comparison_df["best_test_accuracy"].idxmax()]
summary = f"""PROGRAM 3: RESIDUAL CNN AND TRANSFER LEARNING
================================================
Dataset: CIFAR-10
Training subset size: {len(train_set)}
Test subset size: {len(test_set)}
Image size used: {IMAGE_SIZE} x {IMAGE_SIZE}
Device: {DEVICE}

Best test accuracy by model:
{comparison_df.to_string(index=False)}

Best result in this run:
{best_row['model']} - {best_row['best_test_accuracy']:.2f}%

Experiments:
- Plain CNN compared with Residual CNN
- Data augmentation and batch normalization
- Pretrained MobileNetV3-Small frozen feature extraction
- Partial fine-tuning of the last feature blocks
- Feature map visualization
- Grad-CAM visualization

Output files:
- model_comparison.png
- training_accuracy.png
- training_loss.png
- feature_maps.png
- gradcam.png
- model_comparison.csv
- training_history.csv
- Plain_CNN_best.pth
- Residual_CNN_best.pth
- Frozen_Feature_Extraction_best.pth
- Partial_Fine_Tuning_best.pth

Note: Results depend on the random subset, hardware and training run.
This program uses a subset for practical CPU training.
"""
(OUTPUT_DIR / "experiment_summary.txt").write_text(summary, encoding="utf-8")

print("\nPROGRAM 3 COMPLETED!")
print("Results saved in:", OUTPUT_DIR.resolve())
print(summary)
