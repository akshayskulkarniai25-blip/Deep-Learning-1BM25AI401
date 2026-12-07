
import os
import re
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from datasets import load_dataset


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
DEVICE = torch.device("cpu")

BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 0.001

TRAIN_SAMPLES = 6000
VALIDATION_SAMPLES = 1000
TEST_SAMPLES = 1500

MAX_VOCAB_SIZE = 12000
MAX_REVIEW_LENGTH = 200

EMBEDDING_DIM = 64
HIDDEN_DIM = 64

OUTPUT_DIR = "lab6_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("PyTorch:", torch.__version__)
print("Device:", DEVICE)


# ============================================================
# EXPERIMENT A: SYNTHETIC MEMORY TASK
# ============================================================

class MemoryDataset(Dataset):

    def __init__(self, samples=3000, sequence_length=30):
        self.x = []
        self.y = []

        for _ in range(samples):

            sequence = np.zeros((sequence_length, 4), dtype=np.float32)

            # Store a binary value at the first time step.
            label = random.randint(0, 1)

            if label == 0:
                sequence[0, 0] = 1
            else:
                sequence[0, 1] = 1

            # Add distracting information in the middle.
            sequence[1:-1, 2] = np.random.uniform(
                -1, 1, sequence_length - 2
            )

            # Query marker at the final time step.
            sequence[-1, 3] = 1

            self.x.append(sequence)
            self.y.append(label)

        self.x = torch.tensor(np.array(self.x))
        self.y = torch.tensor(self.y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class MemoryModel(nn.Module):

    def __init__(self, model_type, hidden_size=64):
        super().__init__()

        self.model_type = model_type

        if model_type == "SimpleRNN":
            self.rnn = nn.RNN(
                input_size=4,
                hidden_size=hidden_size,
                batch_first=True
            )

        elif model_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=4,
                hidden_size=hidden_size,
                batch_first=True
            )

        elif model_type == "GRU":
            self.rnn = nn.GRU(
                input_size=4,
                hidden_size=hidden_size,
                batch_first=True
            )

        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):

        output, hidden = self.rnn(x)

        if self.model_type == "LSTM":
            hidden = hidden[0]

        final_hidden = hidden[-1]

        return self.fc(final_hidden)


def train_memory_model(model_type, clipping=True):

    dataset = MemoryDataset()
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True
    )

    model = MemoryModel(model_type).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003
    )

    criterion = nn.CrossEntropyLoss()

    gradient_norms = []
    losses = []

    start_time = time.time()

    for epoch in range(6):

        model.train()
        total_loss = 0

        for x, y in loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(x)
            loss = criterion(predictions, y)

            loss.backward()

            # Record the gradient norm before clipping.
            total_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float("inf")
            )

            gradient_norms.append(float(total_norm))

            if clipping:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)
        losses.append(average_loss)

        print(
            f"{model_type} | Epoch {epoch + 1}/6 "
            f"| Loss: {average_loss:.4f}"
        )

    elapsed = time.time() - start_time

    return model, {
        "Model": model_type,
        "Gradient Clipping": clipping,
        "Final Loss": losses[-1],
        "Average Gradient Norm": np.mean(gradient_norms),
        "Maximum Gradient Norm": np.max(gradient_norms),
        "Training Time": elapsed
    }, losses


def inspect_memory_gradients(model):

    model.eval()

    dataset = MemoryDataset(samples=1)
    x, y = dataset[0]

    x = x.unsqueeze(0).requires_grad_(True)

    prediction = model(x)
    loss = nn.CrossEntropyLoss()(prediction, y.unsqueeze(0))

    model.zero_grad()
    loss.backward()

    # Gradient magnitude at each input time step.
    gradient_by_time = x.grad.abs().mean(dim=2).squeeze(0)

    return gradient_by_time.detach().numpy()


def run_memory_experiment():

    print("\n========== EXPERIMENT A ==========")
    print("Synthetic delayed-memory task")

    results = []
    gradient_data = {}

    for model_type in ["SimpleRNN", "LSTM", "GRU"]:

        model, result, losses = train_memory_model(
            model_type,
            clipping=True
        )

        results.append(result)

        gradient_data[model_type] = inspect_memory_gradients(model)

        plt.plot(losses, label=model_type)

    # Compare clipping versus no clipping on SimpleRNN.
    _, unclipped_result, _ = train_memory_model(
        "SimpleRNN",
        clipping=False
    )

    _, clipped_result, _ = train_memory_model(
        "SimpleRNN",
        clipping=True
    )

    results.append(unclipped_result)
    results.append(clipped_result)

    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/memory_results.csv",
        index=False
    )

    plt.title("Synthetic Memory Task - Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/memory_training_loss.png")
    plt.close()

    plt.figure()

    for name, gradients in gradient_data.items():
        plt.plot(gradients, label=name)

    plt.title("Gradient Magnitude Across Time Steps")
    plt.xlabel("Input Time Step")
    plt.ylabel("Mean Absolute Input Gradient")
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/gradient_flow.png")
    plt.close()

    print("\nMemory experiment completed.")
    print(pd.DataFrame(results).to_string(index=False))


# ============================================================
# EXPERIMENT B: IMDB SENTIMENT CLASSIFICATION
# ============================================================

def tokenize(text):
    return re.findall(r"[a-z]+|[0-9]+", text.lower())


def build_vocabulary(texts):

    frequency = {}

    for text in texts:
        for word in tokenize(text):
            frequency[word] = frequency.get(word, 0) + 1

    sorted_words = sorted(
        frequency.items(),
        key=lambda item: item[1],
        reverse=True
    )

    vocabulary = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word, count in sorted_words[:MAX_VOCAB_SIZE - 2]:
        vocabulary[word] = len(vocabulary)

    return vocabulary


class IMDBDataset(Dataset):

    def __init__(self, records, vocabulary):

        self.records = records
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        words = tokenize(record["text"])

        words = words[:MAX_REVIEW_LENGTH]

        token_ids = [
            self.vocabulary.get(word, 1)
            for word in words
        ]

        # Avoid empty sequences.
        if len(token_ids) == 0:
            token_ids = [1]

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(record["label"], dtype=torch.long)
        )


def collate_reviews(batch):

    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long
    )

    padded_sequences = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0
    )

    labels = torch.stack(labels)

    return padded_sequences, lengths, labels


# ------------------------------------------------------------
# Recurrent sentiment model
# ------------------------------------------------------------

class SentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        model_type="RNN",
        bidirectional=False
    ):

        super().__init__()

        self.model_type = model_type
        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM,
            padding_idx=0
        )

        if model_type == "RNN":

            self.recurrent = nn.RNN(
                input_size=EMBEDDING_DIM,
                hidden_size=HIDDEN_DIM,
                batch_first=True
            )

        elif model_type == "BiLSTM":

            self.recurrent = nn.LSTM(
                input_size=EMBEDDING_DIM,
                hidden_size=HIDDEN_DIM,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.2
            )

        output_size = HIDDEN_DIM

        if bidirectional:
            output_size *= 2

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            output_size,
            2
        )

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        # Pack sequences so padded tokens are not treated as
        # actual input by the recurrent layer.
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        output, hidden = self.recurrent(packed)

        if self.model_type == "BiLSTM":

            # hidden is (h_n, c_n) for LSTM.
            hidden = hidden[0]

        if self.bidirectional:

            # Last layer's forward and backward hidden states.
            forward_hidden = hidden[-2]
            backward_hidden = hidden[-1]

            final_hidden = torch.cat(
                (forward_hidden, backward_hidden),
                dim=1
            )

        else:
            final_hidden = hidden[-1]

        final_hidden = self.dropout(final_hidden)

        return self.classifier(final_hidden)


def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def train_sentiment_model(
    model,
    train_loader,
    validation_loader,
    model_name
):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for x, lengths, labels in train_loader:

            x = x.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(x, lengths)

            loss = criterion(predictions, labels)

            loss.backward()

            # Prevent excessively large gradients.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

            predicted_labels = predictions.argmax(dim=1)

            correct += (
                predicted_labels == labels
            ).sum().item()

            total += labels.size(0)

        train_accuracy = correct / total

        # Validation
        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for x, lengths, labels in validation_loader:

                x = x.to(DEVICE)
                labels = labels.to(DEVICE)

                predictions = model(x, lengths)

                predicted_labels = predictions.argmax(dim=1)

                val_correct += (
                    predicted_labels == labels
                ).sum().item()

                val_total += labels.size(0)

        val_accuracy = val_correct / val_total

        history.append({
            "Model": model_name,
            "Epoch": epoch + 1,
            "Training Loss": total_loss / len(train_loader),
            "Training Accuracy": train_accuracy,
            "Validation Accuracy": val_accuracy
        })

        print(
            f"{model_name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Train Accuracy: {train_accuracy:.4f} "
            f"| Validation Accuracy: {val_accuracy:.4f}"
        )

    elapsed = time.time() - start_time

    return history, elapsed


def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x, lengths, labels in test_loader:

            x = x.to(DEVICE)
            labels = labels.to(DEVICE)

            predictions = model(x, lengths)

            predicted_labels = predictions.argmax(dim=1)

            correct += (
                predicted_labels == labels
            ).sum().item()

            total += labels.size(0)

    return correct / total


def run_sentiment_experiment():

    print("\n========== EXPERIMENT B ==========")
    print("Loading IMDb dataset...")

    dataset = load_dataset("stanfordnlp/imdb")

    # Use a reproducible subset.
    train_records = list(
        dataset["train"].shuffle(seed=SEED).select(
            range(TRAIN_SAMPLES + VALIDATION_SAMPLES)
        )
    )

    test_records = list(
        dataset["test"].shuffle(seed=SEED).select(
            range(TEST_SAMPLES)
        )
    )

    train_records = train_records[:TRAIN_SAMPLES]
    validation_records = list(
        dataset["train"].shuffle(seed=SEED).select(
            range(TRAIN_SAMPLES, TRAIN_SAMPLES + VALIDATION_SAMPLES)
        )
    )

    print("Training reviews:", len(train_records))
    print("Validation reviews:", len(validation_records))
    print("Testing reviews:", len(test_records))

    vocabulary = build_vocabulary(
        [record["text"] for record in train_records]
    )

    print("Vocabulary size:", len(vocabulary))

    train_dataset = IMDBDataset(train_records, vocabulary)
    validation_dataset = IMDBDataset(validation_records, vocabulary)
    test_dataset = IMDBDataset(test_records, vocabulary)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_reviews
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_reviews
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_reviews
    )

    results = []
    all_history = []

    # Baseline: one-layer SimpleRNN.
    models = [
        (
            "SimpleRNN",
            SentimentModel(
                len(vocabulary),
                model_type="RNN",
                bidirectional=False
            )
        ),

        # Extension: stacked, bidirectional LSTM.
        (
            "Stacked_BiLSTM",
            SentimentModel(
                len(vocabulary),
                model_type="BiLSTM",
                bidirectional=True
            )
        )
    ]

    for model_name, model in models:

        print(f"\nTraining {model_name}...")

        model = model.to(DEVICE)

        parameters = count_parameters(model)

        history, training_time = train_sentiment_model(
            model,
            train_loader,
            validation_loader,
            model_name
        )

        test_accuracy = evaluate_model(
            model,
            test_loader
        )

        all_history.extend(history)

        results.append({
            "Model": model_name,
            "Parameters": parameters,
            "Test Accuracy": test_accuracy,
            "Training Time (seconds)": training_time
        })

        torch.save(
            model.state_dict(),
            f"{OUTPUT_DIR}/{model_name}.pth"
        )

        print(
            f"{model_name} Test Accuracy: "
            f"{test_accuracy:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        f"{OUTPUT_DIR}/sentiment_results.csv",
        index=False
    )

    pd.DataFrame(all_history).to_csv(
        f"{OUTPUT_DIR}/sentiment_training_history.csv",
        index=False
    )

    # Accuracy comparison.
    plt.figure()

    plt.bar(
        results_df["Model"],
        results_df["Test Accuracy"]
    )

    plt.title("IMDb Sentiment Classification Accuracy")
    plt.ylabel("Test Accuracy")
    plt.savefig(f"{OUTPUT_DIR}/sentiment_accuracy.png")
    plt.close()

    # Parameter comparison.
    plt.figure()

    plt.bar(
        results_df["Model"],
        results_df["Parameters"]
    )

    plt.title("Trainable Parameter Comparison")
    plt.ylabel("Number of Parameters")
    plt.savefig(f"{OUTPUT_DIR}/parameter_comparison.png")
    plt.close()

    print("\nSentiment experiment completed.")
    print(results_df.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\nPROGRAM 6: RECURRENT NEURAL NETWORK COMPARISON")

    run_memory_experiment()

    run_sentiment_experiment()

    print("\nAll experiments completed.")
    print("Results saved in:", OUTPUT_DIR)
