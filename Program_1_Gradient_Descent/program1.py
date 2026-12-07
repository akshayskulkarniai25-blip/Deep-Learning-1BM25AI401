
# SELF LEARNING - LAB PROGRAM 1
# Deep Learning Continuous Evaluation
# USN: 1BM25AI401

import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms

# --------------------------------
# 1. Set random seed
# --------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("results", exist_ok=True)

print("Deep Learning Lab - Program 1")
print("Device:", device)


# --------------------------------
# 2. Demonstrate Gradient Descent
# --------------------------------

print("\nGradient Descent Demonstration")

X = torch.tensor([[1.0], [2.0], [3.0],
                  [4.0], [5.0]])

Y = 2 * X

def gradient_descent(method, epochs=100, batch_size=2):

    weight = torch.tensor(0.0, requires_grad=True)
    learning_rate = 0.01

    dataset = TensorDataset(X, Y)

    for epoch in range(epochs):

        if method == "Batch":
            loader = DataLoader(dataset, batch_size=len(dataset))

        elif method == "Stochastic":
            loader = DataLoader(dataset, batch_size=1,
                                shuffle=True)

        else:
            loader = DataLoader(dataset, batch_size=batch_size,
                                shuffle=True)

        for xb, yb in loader:

            prediction = weight * xb
            loss = torch.mean((prediction - yb) ** 2)

            loss.backward()

            with torch.no_grad():
                weight -= learning_rate * weight.grad

            weight.grad.zero_()

    print(method, "Final Weight:", round(weight.item(), 4))


gradient_descent("Batch")
gradient_descent("Stochastic")
gradient_descent("Mini-Batch")


# --------------------------------
# 3. Load Fashion-MNIST Dataset
# --------------------------------

normal_transform = transforms.ToTensor()

augmentation_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=normal_transform
)

augmented_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=augmentation_transform
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=normal_transform
)

# Select a small subset
train_indices = list(range(6000))
test_indices = list(range(1000))

train_dataset = Subset(train_data, train_indices)
augmented_dataset = Subset(augmented_data, train_indices)
test_dataset = Subset(test_data, test_indices)

# Split training data into training and validation
train_size = 5000
val_size = 1000

train_subset, val_subset = torch.utils.data.random_split(
    train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_subset, batch_size=128, shuffle=True
)

val_loader = DataLoader(
    val_subset, batch_size=128
)

test_loader = DataLoader(
    test_dataset, batch_size=128
)

augmented_train, _ = torch.utils.data.random_split(
    augmented_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

augmented_loader = DataLoader(
    augmented_train, batch_size=128, shuffle=True
)

print("\nFashion-MNIST loaded successfully")
print("Training images:", train_size)
print("Validation images:", val_size)
print("Testing images:", len(test_dataset))


# --------------------------------
# 4. Define Plain MLP
# --------------------------------

class PlainMLP(nn.Module):

    def __init__(self, dropout=0.0):

        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------
# 5. Define Residual MLP
# --------------------------------

class ResidualMLP(nn.Module):

    def __init__(self, dropout=0.0):

        super().__init__()

        self.flatten = nn.Flatten()

        self.input_layer = nn.Linear(784, 256)

        self.block1 = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256)
        )

        self.output_layer = nn.Linear(256, 10)

    def forward(self, x):

        x = self.flatten(x)
        x = torch.relu(self.input_layer(x))

        residual = x
        x = self.block1(x)

        x = torch.relu(x + residual)

        return self.output_layer(x)


# --------------------------------
# 6. Training Function
# --------------------------------

def train_model(model, optimizer_name="Adam",
                lr=0.001, scheduled=False,
                weight_decay=0.0, dropout=0.0,
                use_augmentation=False):

    model = model.to(device)

    if optimizer_name == "SGD":
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay
        )

    elif optimizer_name == "RMSprop":
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    scheduler = None

    if scheduled:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=3, gamma=0.5
        )

    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience = 3
    wait = 0

    current_loader = (
        augmented_loader if use_augmentation else train_loader
    )

    for epoch in range(15):

        model.train()
        total_loss = 0

        for images, labels in current_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(current_loader)

        model.eval()

        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        accuracy = 100 * correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(accuracy)

        if scheduler:
            scheduler.step()

        print(
            f"Epoch {epoch+1:02d}/15 | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Accuracy: {accuracy:.2f}%"
        )

        # Early stopping
        if val_loss < best_loss:

            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0

        else:
            wait += 1

        if wait >= patience:
            print("Early stopping activated.")
            break

    model.load_state_dict(best_weights)

    return model, history


# --------------------------------
# 7. Evaluate Test Accuracy
# --------------------------------

def evaluate_model(model):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


# --------------------------------
# 8. Compare Optimizers and Learning Rates
# --------------------------------

experiments = [
    ("SGD", 0.01, False),
    ("SGD", 0.01, True),
    ("Adam", 0.001, False),
    ("Adam", 0.001, True),
    ("RMSprop", 0.001, False),
    ("RMSprop", 0.001, True)
]

results = []

for name, lr, scheduled in experiments:

    print("\nOptimizer:", name,
          "| Scheduled Learning Rate:", scheduled)

    model = PlainMLP()

    model, history = train_model(
        model,
        optimizer_name=name,
        lr=lr,
        scheduled=scheduled
    )

    accuracy = evaluate_model(model)

    results.append({
        "Experiment": name,
        "Scheduled LR": scheduled,
        "Test Accuracy": accuracy
    })

    print("Test Accuracy:", round(accuracy, 2), "%")


# --------------------------------
# 9. Compare Regularization Methods
# --------------------------------

regularization_experiments = [
    ("Without Regularization", 0.0, 0.0, False),
    ("Dropout", 0.4, 0.0, False),
    ("L2 Regularization", 0.0, 0.0001, False),
    ("Data Augmentation", 0.0, 0.0, True)
]

regularization_results = []

for name, dropout, decay, augmentation in regularization_experiments:

    print("\nRegularization:", name)

    model = PlainMLP(dropout=dropout)

    model, history = train_model(
        model,
        optimizer_name="Adam",
        lr=0.001,
        weight_decay=decay,
        use_augmentation=augmentation
    )

    accuracy = evaluate_model(model)

    regularization_results.append({
        "Method": name,
        "Test Accuracy": accuracy
    })


# --------------------------------
# 10. Compare Plain and Residual MLP
# --------------------------------

architecture_results = []

for name, model in [
    ("Plain MLP", PlainMLP()),
    ("Residual MLP", ResidualMLP())
]:

    print("\nArchitecture:", name)

    model, history = train_model(
        model,
        optimizer_name="Adam",
        lr=0.001
    )

    accuracy = evaluate_model(model)

    architecture_results.append({
        "Architecture": name,
        "Test Accuracy": accuracy
    })


# --------------------------------
# 11. Save Results
# --------------------------------

optimizer_df = pd.DataFrame(results)
regularization_df = pd.DataFrame(regularization_results)
architecture_df = pd.DataFrame(architecture_results)

optimizer_df.to_csv(
    "results/optimizer_results.csv", index=False
)

regularization_df.to_csv(
    "results/regularization_results.csv", index=False
)

architecture_df.to_csv(
    "results/architecture_results.csv", index=False
)

print("\nOPTIMIZER COMPARISON")
print(optimizer_df)

print("\nREGULARIZATION COMPARISON")
print(regularization_df)

print("\nARCHITECTURE COMPARISON")
print(architecture_df)


# 12. Plot Results

# Optimizer Comparison
plt.figure(figsize=(9, 5))
plt.bar(
    optimizer_df["Experiment"] +
    optimizer_df["Scheduled LR"].astype(str),
    optimizer_df["Test Accuracy"]
)
plt.title("Optimizer Comparison")
plt.xlabel("Optimizer")
plt.ylabel("Test Accuracy (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("results/optimizer_comparison.png")
plt.close()

# Regularization Comparison
plt.figure(figsize=(8, 5))
plt.bar(
    regularization_df["Method"],
    regularization_df["Test Accuracy"]
)
plt.title("Regularization Comparison")
plt.ylabel("Test Accuracy (%)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("results/regularization_comparison.png")
plt.close()

# Architecture Comparison
plt.figure(figsize=(7, 5))
plt.bar(
    architecture_df["Architecture"],
    architecture_df["Test Accuracy"]
)
plt.title("Plain MLP vs Residual MLP")
plt.ylabel("Test Accuracy (%)")
plt.tight_layout()
plt.savefig("results/architecture_comparison.png")
plt.close()

print("\nPROGRAM 1 COMPLETED SUCCESSFULLY!")
print("Check the results folder for CSV files and graphs.")