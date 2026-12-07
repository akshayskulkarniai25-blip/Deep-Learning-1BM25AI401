
import os
import re
import csv
import random
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

TRAIN_SAMPLES = 8000
VAL_SAMPLES = 1000
TEST_SAMPLES = 2000

MAX_VOCAB = 20000
MAX_LENGTH = 64
EMBEDDING_DIM = 64
CHANNELS = 64

EPOCHS = 4
BATCH_SIZE = 64
LEARNING_RATE = 0.001

OUTPUT_DIR = "lab4_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", DEVICE)
print("Loading AG News dataset...")


# ==========================================
# 1. LOAD AG NEWS DATASET
# ==========================================

dataset = load_dataset("fancyzhx/ag_news")

train_data = dataset["train"]
test_data = dataset["test"]

# Select a manageable subset
train_texts = [
    train_data[i]["text"]
    for i in range(TRAIN_SAMPLES + VAL_SAMPLES)
]

train_labels = [
    train_data[i]["label"]
    for i in range(TRAIN_SAMPLES + VAL_SAMPLES)
]

test_texts = [
    test_data[i]["text"]
    for i in range(TEST_SAMPLES)
]

test_labels = [
    test_data[i]["label"]
    for i in range(TEST_SAMPLES)
]

# Separate training and validation data
x_train = train_texts[:TRAIN_SAMPLES]
y_train = train_labels[:TRAIN_SAMPLES]

x_val = train_texts[TRAIN_SAMPLES:]
y_val = train_labels[TRAIN_SAMPLES:]

print("Training samples:", len(x_train))
print("Validation samples:", len(x_val))
print("Testing samples:", len(test_texts))


# ==========================================
# 2. TEXT PREPROCESSING
# ==========================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


print("\nBuilding vocabulary...")

word_counts = Counter()

for text in x_train:
    word_counts.update(tokenize(text))

# 0 = padding, 1 = unknown word
vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, count in word_counts.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))


def encode_text(text):

    tokens = tokenize(text)

    token_ids = [
        vocab.get(word, vocab["<UNK>"])
        for word in tokens
    ]

    token_ids = token_ids[:MAX_LENGTH]

    # Padding
    token_ids += [0] * (MAX_LENGTH - len(token_ids))

    return token_ids


# ==========================================
# 3. CREATE PYTORCH DATASET
# ==========================================

class NewsDataset(Dataset):

    def __init__(self, texts, labels):

        self.inputs = torch.tensor(
            [encode_text(text) for text in texts],
            dtype=torch.long
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]


train_dataset = NewsDataset(x_train, y_train)
val_dataset = NewsDataset(x_val, y_val)
test_dataset = NewsDataset(test_texts, test_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 4. MEAN-POOLED EMBEDDING BASELINE
# ==========================================

class MeanPoolingModel(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM,
            padding_idx=0
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            EMBEDDING_DIM,
            4
        )

    def forward(self, x):

        embedded = self.embedding(x)

        # Ignore padding tokens during averaging
        mask = (x != 0).unsqueeze(-1).float()

        summed = (embedded * mask).sum(dim=1)

        lengths = mask.sum(dim=1).clamp(min=1)

        pooled = summed / lengths

        pooled = self.dropout(pooled)

        return self.classifier(pooled)


# ==========================================
# 5. MULTI-KERNEL 1D CNN
# ==========================================

class MultiKernelCNN(nn.Module):

    def __init__(self, vocab_size, gated=False):

        super().__init__()

        self.gated = gated

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM,
            padding_idx=0
        )

        self.dropout = nn.Dropout(0.3)

        kernel_sizes = [3, 4, 5]

        self.convolutions = nn.ModuleList([
            nn.Conv1d(
                EMBEDDING_DIM,
                CHANNELS,
                kernel_size=k,
                padding=k // 2
            )
            for k in kernel_sizes
        ])

        # Additional convolution branches for gates
        if gated:

            self.gates = nn.ModuleList([
                nn.Conv1d(
                    EMBEDDING_DIM,
                    CHANNELS,
                    kernel_size=k,
                    padding=k // 2
                )
                for k in kernel_sizes
            ])

        self.classifier = nn.Linear(
            CHANNELS * len(kernel_sizes),
            4
        )

    def forward(self, x):

        # Embedding: [batch, sequence, embedding]
        embedded = self.embedding(x)

        # Conv1d expects [batch, channels, sequence]
        embedded = embedded.transpose(1, 2)

        pooled_features = []

        for i, conv in enumerate(self.convolutions):

            features = conv(embedded)

            if self.gated:

                gate = torch.sigmoid(
                    self.gates[i](embedded)
                )

                # Student-designed gated convolution
                features = torch.tanh(features) * gate

            else:

                features = torch.relu(features)

            # Global max pooling over sequence positions
            pooled = torch.max(features, dim=2).values

            pooled_features.append(pooled)

        combined = torch.cat(pooled_features, dim=1)

        combined = self.dropout(combined)

        return self.classifier(combined)


# ==========================================
# 6. TRAINING FUNCTION
# ==========================================

def train_model(model, name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "loss": [],
        "val_accuracy": []
    }

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        val_accuracy = evaluate(model, val_loader)

        history["loss"].append(average_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"{name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.2f}%"
        )

    return model, history


# ==========================================
# 7. EVALUATION FUNCTION
# ==========================================

def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    return 100 * correct / total


# ==========================================
# 8. EXPERIMENT 1: MEAN POOLING
# ==========================================

print("\n========== MEAN-POOLED BASELINE ==========")

baseline_model, baseline_history = train_model(
    MeanPoolingModel(len(vocab)),
    "Mean Pooling"
)


# ==========================================
# 9. EXPERIMENT 2: MULTI-KERNEL CNN
# ==========================================

print("\n========== MULTI-KERNEL CNN ==========")

cnn_model, cnn_history = train_model(
    MultiKernelCNN(len(vocab), gated=False),
    "Multi-Kernel CNN"
)


# ==========================================
# 10. EXPERIMENT 3: GATED CNN EXTENSION
# ==========================================

print("\n========== GATED MULTI-KERNEL CNN ==========")

gated_model, gated_history = train_model(
    MultiKernelCNN(len(vocab), gated=True),
    "Gated Multi-Kernel CNN"
)


# ==========================================
# 11. FINAL TEST EVALUATION
# ==========================================

print("\n========== FINAL TEST RESULTS ==========")

baseline_accuracy = evaluate(
    baseline_model,
    test_loader
)

cnn_accuracy = evaluate(
    cnn_model,
    test_loader
)

gated_accuracy = evaluate(
    gated_model,
    test_loader
)

model_names = [
    "Mean Pooling",
    "Multi-Kernel CNN",
    "Gated Multi-Kernel CNN"
]

accuracies = [
    baseline_accuracy,
    cnn_accuracy,
    gated_accuracy
]

for name, accuracy in zip(model_names, accuracies):

    print(f"{name}: {accuracy:.2f}%")


# ==========================================
# 12. ABLATION STUDY
# ==========================================

print("\n========== ABLATION STUDY ==========")

print("Base Multi-Kernel CNN:", f"{cnn_accuracy:.2f}%")
print("With Gated Extension:", f"{gated_accuracy:.2f}%")

difference = gated_accuracy - cnn_accuracy

print("Accuracy difference:", f"{difference:+.2f} percentage points")

if difference > 0:
    print("Gated extension improved test accuracy.")
elif difference < 0:
    print("Gated extension reduced test accuracy.")
else:
    print("Both models achieved the same test accuracy.")


# ==========================================
# 13. ACCURACY COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

bars = plt.bar(model_names, accuracies)

plt.ylabel("Test Accuracy (%)")
plt.title("AG News Classification Model Comparison")
plt.ylim(0, 100)
plt.xticks(rotation=10)

for bar, accuracy in zip(bars, accuracies):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png")
)

plt.close()


# ==========================================
# 14. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    baseline_history["loss"],
    marker="o",
    label="Mean Pooling"
)

plt.plot(
    cnn_history["loss"],
    marker="o",
    label="Multi-Kernel CNN"
)

plt.plot(
    gated_history["loss"],
    marker="o",
    label="Gated CNN"
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "training_loss.png")
)

plt.close()


# ==========================================
# 15. SAVE RESULTS
# ==========================================

with open(
    os.path.join(OUTPUT_DIR, "results.csv"),
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Model",
        "Test Accuracy (%)"
    ])

    for name, accuracy in zip(model_names, accuracies):

        writer.writerow([
            name,
            f"{accuracy:.2f}"
        ])


torch.save(
    baseline_model.state_dict(),
    os.path.join(OUTPUT_DIR, "mean_pooling.pth")
)

torch.save(
    cnn_model.state_dict(),
    os.path.join(OUTPUT_DIR, "multikernel_cnn.pth")
)

torch.save(
    gated_model.state_dict(),
    os.path.join(OUTPUT_DIR, "gated_cnn.pth")
)


print("\n====================================")
print("PROGRAM 4 COMPLETED SUCCESSFULLY")
print("====================================")

print("Results saved in:", OUTPUT_DIR)
print("1. accuracy_comparison.png")
print("2. training_loss.png")
print("3. results.csv")
print("4. Three trained model weight files")
