# SELF LEARNING - LAB PROGRAM 2
# Deep Learning Continuous Evaluation
# CIFAR-10 CNN with improved accuracy
# USN: 1BM25AI401

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# -------------------- 1. SETTINGS --------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed_all(SEED)
else:
    device = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# Use 50,000 train and 10,000 test images for the full experiment.
# If your computer is slow, change FULL_DATASET to False.
FULL_DATASET = True
EPOCHS = 25
BATCH_SIZE = 128
LEARNING_RATE = 0.001

print("=" * 60)
print("DEEP LEARNING LAB - PROGRAM 2 (IMPROVED CNN)")
print("=" * 60)
print("Device:", device)
print("Epochs:", EPOCHS)
print("Full CIFAR-10 dataset:", FULL_DATASET)

# -------------------- 2. HUGGING FACE HUB AND MODEL CARD --------------------

print("\nHUGGING FACE HUB")
print("Hugging Face Hub shares machine-learning models and datasets.")
print("Website: https://huggingface.co")
print("Dataset used in this experiment: CIFAR-10")

model_card = """# CIFAR-10 Improved CNN Model Card

## Model
Improved Convolutional Neural Network for CIFAR-10.

## Dataset
CIFAR-10: 10 classes of 32x32 colour images.

## Preprocessing
Random crop and horizontal flip during training.
Channel normalization for training and testing images.

## Architecture
Convolution, Batch Normalization, ReLU and Max Pooling blocks,
followed by adaptive average pooling and a fully connected classifier.

## Optimizer
AdamW with a cosine learning-rate schedule.

## Evaluation
Training and test accuracy and loss.

## Limitations
Results depend on hardware, random seed, training duration and settings.
The reported test accuracy must be measured by running the program.
"""
(BASE_DIR / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")

# -------------------- 3. NUMPY CONVOLUTION --------------------

def convolution2d(image, kernel, stride=1, padding=0):
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)

    if padding:
        image = np.pad(
            image,
            ((padding, padding), (padding, padding)),
            mode="constant"
        )

    h, w = image.shape
    kh, kw = kernel.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1

    if out_h <= 0 or out_w <= 0:
        raise ValueError("Kernel is larger than the padded input.")

    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = image[
                i * stride:i * stride + kh,
                j * stride:j * stride + kw
            ]
            output[i, j] = np.sum(patch * kernel)
    return output


def max_pooling(image, pool_size=2, stride=2):
    image = np.asarray(image, dtype=float)
    h, w = image.shape
    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1
    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            patch = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]
            output[i, j] = np.max(patch)
    return output


sample = np.arange(1, 26).reshape(5, 5)
kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
conv_output = convolution2d(sample, kernel, stride=1, padding=0)
pool_output = max_pooling(sample, pool_size=2, stride=2)

print("\nNUMPY CONVOLUTION OUTPUT:\n", conv_output)
print("\nNUMPY MAX-POOLING OUTPUT:\n", pool_output)

# Explore kernel size, stride and padding
experiment_rows = []
for ksize in [3, 5]:
    test_kernel = np.ones((ksize, ksize))
    for stride in [1, 2]:
        for padding in [0, 1, 2]:
            try:
                result = convolution2d(
                    sample, test_kernel, stride=stride, padding=padding
                )
                experiment_rows.append({
                    "Kernel Size": f"{ksize}x{ksize}",
                    "Stride": stride,
                    "Padding": padding,
                    "Output Shape": str(result.shape)
                })
            except ValueError:
                pass

pd.DataFrame(experiment_rows).to_csv(
    RESULTS_DIR / "convolution_experiments.csv", index=False
)

plt.figure(figsize=(12, 4))
for index, (image, title) in enumerate([
    (sample, "Input Image"),
    (conv_output, "Convolution Output"),
    (pool_output, "Max Pooling Output")
], start=1):
    plt.subplot(1, 3, index)
    plt.imshow(image, cmap="gray")
    plt.title(title)
    plt.colorbar()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "numpy_operations.png", dpi=150)
plt.close()

# -------------------- 4. CIFAR-10 DATASET --------------------

# CIFAR-10 channel mean and standard deviation
mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

print("\nDownloading/loading CIFAR-10...")
train_data = datasets.CIFAR10(
    root=str(DATA_DIR), train=True, download=True,
    transform=train_transform
)
test_data = datasets.CIFAR10(
    root=str(DATA_DIR), train=False, download=True,
    transform=test_transform
)

if FULL_DATASET:
    train_set = train_data
    test_set = test_data
else:
    # Smaller option for computers with limited memory/time
    train_set = Subset(train_data, range(10000))
    test_set = Subset(test_data, range(2000))

num_workers = 0  # reliable setting on Windows
train_loader = DataLoader(
    train_set, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=num_workers, pin_memory=torch.cuda.is_available()
)
test_loader = DataLoader(
    test_set, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=num_workers, pin_memory=torch.cuda.is_available()
)

class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

print("Training images:", len(train_set))
print("Testing images:", len(test_set))

# Save a sample image grid
images, labels = next(iter(train_loader))
plt.figure(figsize=(10, 5))
for i in range(10):
    img = images[i].cpu().permute(1, 2, 0).numpy()
    img = img * np.array(std) + np.array(mean)
    img = np.clip(img, 0, 1)
    plt.subplot(2, 5, i + 1)
    plt.imshow(img)
    plt.title(class_names[labels[i].item()])
    plt.axis("off")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "cifar10_samples.png", dpi=150)
plt.close()

# -------------------- 5. IMPROVED CNN MODEL --------------------

class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = ImprovedCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=0.0005
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)

print("\nIMPROVED CNN ARCHITECTURE")
print(model)

# -------------------- 6. TRAINING AND EVALUATION --------------------

def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)

    return total_loss / total, 100.0 * correct / total


train_losses, test_losses = [], []
train_accuracies, test_accuracies = [], []

start_time = time.time()
best_test_accuracy = 0.0
best_model_path = RESULTS_DIR / "best_cifar10_cnn.pth"

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * y.size(0)
        correct += (outputs.argmax(1) == y).sum().item()
        total += y.size(0)

    train_loss = running_loss / total
    train_accuracy = 100.0 * correct / total

    test_loss, test_accuracy = evaluate(model, test_loader)
    scheduler.step()

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accuracies.append(train_accuracy)
    test_accuracies.append(test_accuracy)

    if test_accuracy > best_test_accuracy:
        best_test_accuracy = test_accuracy
        torch.save(model.state_dict(), best_model_path)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Test Loss: {test_loss:.4f} | "
        f"Test Accuracy: {test_accuracy:.2f}% | "
        f"LR: {optimizer.param_groups[0]['lr']:.6f}"
    )

training_time = time.time() - start_time

# Load the best checkpoint before final evaluation
model.load_state_dict(torch.load(best_model_path, map_location=device))
final_test_loss, final_test_accuracy = evaluate(model, test_loader)

print("\nFINAL RESULTS")
print(f"Best test accuracy: {best_test_accuracy:.2f}%")
print(f"Best checkpoint test accuracy: {final_test_accuracy:.2f}%")
print(f"Training time: {training_time:.2f} seconds")
print("Device:", device)

torch.save(model.state_dict(), RESULTS_DIR / "cifar10_cnn.pth")

# -------------------- 7. SAVE RESULTS --------------------

results_df = pd.DataFrame({
    "Epoch": range(1, EPOCHS + 1),
    "Training Loss": train_losses,
    "Testing Loss": test_losses,
    "Training Accuracy": train_accuracies,
    "Testing Accuracy": test_accuracies
})
results_df.to_csv(
    RESULTS_DIR / "cnn_training_results.csv", index=False
)

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, marker="o",
         label="Training Loss")
plt.plot(range(1, EPOCHS + 1), test_losses, marker="o",
         label="Testing Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Improved CNN - Training and Testing Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "cnn_loss.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_accuracies, marker="o",
         label="Training Accuracy")
plt.plot(range(1, EPOCHS + 1), test_accuracies, marker="o",
         label="Testing Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Improved CNN - Training and Testing Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "cnn_accuracy.png", dpi=150)
plt.close()

summary = f"""DEEP LEARNING LAB - PROGRAM 2 (IMPROVED CNN)

Dataset: CIFAR-10
Training images: {len(train_set)}
Testing images: {len(test_set)}
Epochs: {EPOCHS}
Batch size: {BATCH_SIZE}
Optimizer: AdamW
Learning rate schedule: CosineAnnealingLR
Data augmentation: RandomCrop and RandomHorizontalFlip
Normalization: CIFAR-10 channel mean and standard deviation

Best test accuracy: {best_test_accuracy:.2f}%
Final best-checkpoint test accuracy: {final_test_accuracy:.2f}%
Training time: {training_time:.2f} seconds
Device: {device}
"""
(RESULTS_DIR / "experiment_summary.txt").write_text(
    summary, encoding="utf-8"
)

print("\nPROGRAM 2 COMPLETED SUCCESSFULLY!")
print("Results saved in:", RESULTS_DIR)
