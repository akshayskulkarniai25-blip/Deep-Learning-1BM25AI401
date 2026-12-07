
import os
import glob
import zipfile
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
import librosa

from collections import defaultdict


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = "fsdd_dataset"
OUTPUT_DIR = "lab5_results"

EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.01

INPUT_SIZE = 13
HIDDEN_SIZE = 32
OUTPUT_SIZE = 10

TIME_STEPS = 80
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device: CPU (NumPy)")
print("Program 5: RNN and BPTT")


# ==========================================
# 1. DOWNLOAD FSDD DATASET
# ==========================================

def download_dataset():

    if os.path.exists(DATA_DIR):
        wav_files = glob.glob(
            os.path.join(DATA_DIR, "**", "*.wav"),
            recursive=True
        )

        if wav_files:
            print("Dataset already exists.")
            return

    os.makedirs(DATA_DIR, exist_ok=True)

    url = (
        "https://github.com/Jakobovski/"
        "free-spoken-digit-dataset/"
        "archive/refs/heads/master.zip"
    )

    zip_path = os.path.join(DATA_DIR, "fsdd.zip")

    print("\nDownloading FSDD dataset...")

    urllib.request.urlretrieve(url, zip_path)

    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

    os.remove(zip_path)

    print("Dataset downloaded successfully.")


download_dataset()


# ==========================================
# 2. EXTRACT MFCC FEATURES
# ==========================================

def extract_mfcc(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=8000
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=INPUT_SIZE,
        n_fft=256,
        hop_length=80
    )

    # Convert from (features, time) to (time, features)
    mfcc = mfcc.T

    # Resample each coefficient sequence to a fixed
    # number of time steps.
    old_positions = np.linspace(
        0,
        1,
        mfcc.shape[0]
    )

    new_positions = np.linspace(
        0,
        1,
        TIME_STEPS
    )

    resized = np.zeros(
        (TIME_STEPS, INPUT_SIZE),
        dtype=np.float32
    )

    for feature in range(INPUT_SIZE):

        resized[:, feature] = np.interp(
            new_positions,
            old_positions,
            mfcc[:, feature]
        )

    return resized


# ==========================================
# 3. LOAD DATASET AND CREATE SPLIT
# ==========================================

print("\nExtracting MFCC features...")

wav_files = glob.glob(
    os.path.join(DATA_DIR, "**", "*.wav"),
    recursive=True
)

if not wav_files:
    raise RuntimeError("No WAV recordings found in dataset.")

train_data = []
validation_data = []
test_data = []

for file_path in wav_files:

    filename = os.path.basename(file_path)

    parts = filename.replace(".wav", "").split("_")

    if len(parts) != 3:
        continue

    digit = int(parts[0])
    recording_index = int(parts[2])

    try:
        mfcc = extract_mfcc(file_path)
    except Exception as error:
        print("Skipping:", filename, error)
        continue

    sample = (mfcc, digit)

    # Official FSDD split:
    # indices 0-4 = test
    # indices 5-49 = training
    # We reserve 45-49 for validation.
    if recording_index <= 4:

        test_data.append(sample)

    elif recording_index <= 44:

        train_data.append(sample)

    else:

        validation_data.append(sample)


if not train_data or not validation_data or not test_data:
    raise RuntimeError(
        "Dataset split is incomplete. Check downloaded recordings."
    )

print("Training samples:", len(train_data))
print("Validation samples:", len(validation_data))
print("Testing samples:", len(test_data))


# ==========================================
# 4. NORMALIZE MFCC FEATURES
# ==========================================

all_training_features = np.concatenate(
    [sample[0] for sample in train_data],
    axis=0
)

feature_mean = all_training_features.mean(axis=0)
feature_std = all_training_features.std(axis=0) + 1e-8


def normalize_dataset(data):

    features = []
    labels = []

    for mfcc, label in data:

        normalized = (
            mfcc - feature_mean
        ) / feature_std

        features.append(normalized.astype(np.float32))
        labels.append(label)

    return (
        np.array(features, dtype=np.float32),
        np.array(labels, dtype=np.int64)
    )


X_train, y_train = normalize_dataset(train_data)
X_val, y_val = normalize_dataset(validation_data)
X_test, y_test = normalize_dataset(test_data)

print("\nMFCC input shape:", X_train.shape)


# ==========================================
# 5. BASIC RNN IMPLEMENTATION
# ==========================================

class BasicRNN:

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size
    ):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Xavier-style initialization
        self.Wxh = np.random.randn(
            input_size,
            hidden_size
        ) * np.sqrt(1 / input_size)

        self.Whh = np.random.randn(
            hidden_size,
            hidden_size
        ) * np.sqrt(1 / hidden_size)

        self.Why = np.random.randn(
            hidden_size,
            output_size
        ) * np.sqrt(1 / hidden_size)

        self.bh = np.zeros((1, hidden_size))
        self.by = np.zeros((1, output_size))

    # --------------------------------------
    # Forward propagation
    # --------------------------------------

    def forward(self, X):

        batch_size, time_steps, _ = X.shape

        h = np.zeros(
            (batch_size, self.hidden_size)
        )

        hidden_states = [h]

        for t in range(time_steps):

            x_t = X[:, t, :]

            h = np.tanh(
                x_t @ self.Wxh
                + h @ self.Whh
                + self.bh
            )

            hidden_states.append(h)

        logits = h @ self.Why + self.by

        # Numerically stable softmax
        logits = logits - np.max(
            logits,
            axis=1,
            keepdims=True
        )

        exp_values = np.exp(logits)

        probabilities = exp_values / (
            np.sum(
                exp_values,
                axis=1,
                keepdims=True
            )
        )

        cache = {
            "X": X,
            "hidden_states": hidden_states,
            "probabilities": probabilities
        }

        return probabilities, cache

    # --------------------------------------
    # Cross entropy loss
    # --------------------------------------

    def loss(self, probabilities, labels):

        batch_size = len(labels)

        correct_probabilities = probabilities[
            np.arange(batch_size),
            labels
        ]

        return -np.mean(
            np.log(correct_probabilities + 1e-12)
        )

    # --------------------------------------
    # Backpropagation Through Time
    # --------------------------------------

    def backward(self, labels, cache):

        X = cache["X"]

        hidden_states = cache["hidden_states"]

        probabilities = cache["probabilities"]

        batch_size, time_steps, _ = X.shape

        # Gradient of output softmax + cross entropy
        dlogits = probabilities.copy()

        dlogits[
            np.arange(batch_size),
            labels
        ] -= 1

        dlogits /= batch_size

        gradients = {
            "Wxh": np.zeros_like(self.Wxh),
            "Whh": np.zeros_like(self.Whh),
            "Why": np.zeros_like(self.Why),
            "bh": np.zeros_like(self.bh),
            "by": np.zeros_like(self.by)
        }

        # Output layer gradients
        final_hidden = hidden_states[-1]

        gradients["Why"] = (
            final_hidden.T @ dlogits
        )

        gradients["by"] = np.sum(
            dlogits,
            axis=0,
            keepdims=True
        )

        dh_next = dlogits @ self.Why.T

        # Backpropagate through time
        for t in reversed(range(time_steps)):

            h = hidden_states[t + 1]
            h_previous = hidden_states[t]

            # Derivative of tanh
            dtanh = dh_next * (1 - h ** 2)

            gradients["bh"] += np.sum(
                dtanh,
                axis=0,
                keepdims=True
            )

            gradients["Wxh"] += (
                X[:, t, :].T @ dtanh
            )

            gradients["Whh"] += (
                h_previous.T @ dtanh
            )

            dh_next = dtanh @ self.Whh.T

        return gradients

    # --------------------------------------
    # Parameter update
    # --------------------------------------

    def update(self, gradients, learning_rate):

        # Gradient clipping helps limit exploding gradients
        for key in gradients:
            np.clip(
                gradients[key],
                -5,
                5,
                out=gradients[key]
            )

        self.Wxh -= learning_rate * gradients["Wxh"]
        self.Whh -= learning_rate * gradients["Whh"]
        self.Why -= learning_rate * gradients["Why"]

        self.bh -= learning_rate * gradients["bh"]
        self.by -= learning_rate * gradients["by"]

    # --------------------------------------
    # Prediction
    # --------------------------------------

    def predict(self, X):

        probabilities, _ = self.forward(X)

        return np.argmax(
            probabilities,
            axis=1
        )


# ==========================================
# 6. NUMERICAL GRADIENT VERIFICATION
# ==========================================

def numerical_gradient_check(model, X, labels):

    print("\n========== GRADIENT CHECK ==========")

    _, cache = model.forward(X)

    analytical = model.backward(labels, cache)

    epsilon = 1e-5

    parameters = {
        "Wxh": model.Wxh,
        "Whh": model.Whh,
        "Why": model.Why,
        "bh": model.bh,
        "by": model.by
    }

    for name, parameter in parameters.items():

        index = (0, 0)

        original_value = parameter[index]

        parameter[index] = original_value + epsilon

        positive_probabilities, _ = model.forward(X)

        positive_loss = model.loss(
            positive_probabilities,
            labels
        )

        parameter[index] = original_value - epsilon

        negative_probabilities, _ = model.forward(X)

        negative_loss = model.loss(
            negative_probabilities,
            labels
        )

        parameter[index] = original_value

        numerical = (
            positive_loss - negative_loss
        ) / (2 * epsilon)

        analytical_value = analytical[name][index]

        relative_error = abs(
            numerical - analytical_value
        ) / max(
            1e-8,
            abs(numerical) + abs(analytical_value)
        )

        print(
            f"{name}: "
            f"Numerical={numerical:.8f}, "
            f"Analytical={analytical_value:.8f}, "
            f"Relative Error={relative_error:.8e}"
        )


# ==========================================
# 7. INITIALIZE RNN AND VERIFY GRADIENTS
# ==========================================

model = BasicRNN(
    INPUT_SIZE,
    HIDDEN_SIZE,
    OUTPUT_SIZE
)

# Small batch for numerical verification
numerical_gradient_check(
    model,
    X_train[:2],
    y_train[:2]
)


# ==========================================
# 8. TRAINING FUNCTION
# ==========================================

def train_model(model):

    training_losses = []
    validation_accuracies = []

    sample_count = len(X_train)

    for epoch in range(EPOCHS):

        indices = np.random.permutation(
            sample_count
        )

        epoch_loss = 0

        for start in range(
            0,
            sample_count,
            BATCH_SIZE
        ):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            batch_X = X_train[batch_indices]
            batch_y = y_train[batch_indices]

            probabilities, cache = model.forward(
                batch_X
            )

            loss = model.loss(
                probabilities,
                batch_y
            )

            gradients = model.backward(
                batch_y,
                cache
            )

            model.update(
                gradients,
                LEARNING_RATE
            )

            epoch_loss += loss

        average_loss = epoch_loss / (
            int(np.ceil(sample_count / BATCH_SIZE))
        )

        val_predictions = model.predict(X_val)

        val_accuracy = np.mean(
            val_predictions == y_val
        ) * 100

        training_losses.append(average_loss)

        validation_accuracies.append(
            val_accuracy
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.2f}%"
        )

    return training_losses, validation_accuracies


# ==========================================
# 9. TRAIN RNN
# ==========================================

print("\n========== RNN TRAINING ==========")

training_losses, validation_accuracies = train_model(
    model
)


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

print("\n========== FINAL TEST RESULTS ==========")

test_predictions = model.predict(X_test)

test_accuracy = np.mean(
    test_predictions == y_test
) * 100

print(f"Test Accuracy: {test_accuracy:.2f}%")


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

confusion_matrix = np.zeros(
    (OUTPUT_SIZE, OUTPUT_SIZE),
    dtype=int
)

for actual, predicted in zip(
    y_test,
    test_predictions
):

    confusion_matrix[
        actual,
        predicted
    ] += 1

plt.figure(figsize=(8, 7))

plt.imshow(
    confusion_matrix,
    cmap="Blues"
)

plt.title("Spoken Digit Confusion Matrix")

plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.xticks(range(10))
plt.yticks(range(10))

plt.colorbar()

for i in range(10):
    for j in range(10):

        plt.text(
            j,
            i,
            confusion_matrix[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

plt.close()


# ==========================================
# 12. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    training_losses,
    marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")

plt.title("RNN Training Loss")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "training_loss.png"
    )
)

plt.close()


# ==========================================
# 13. VALIDATION ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    validation_accuracies,
    marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy (%)")

plt.title("RNN Validation Accuracy")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "validation_accuracy.png"
    )
)

plt.close()


# ==========================================
# 14. HIDDEN STATE EVOLUTION
# ==========================================

sample = X_test[0:1]

_, cache = model.forward(sample)

hidden_states = cache["hidden_states"]

hidden_matrix = np.array([
    state[0]
    for state in hidden_states
])

plt.figure(figsize=(12, 6))

plt.imshow(
    hidden_matrix.T,
    aspect="auto",
    cmap="viridis",
    origin="lower"
)

plt.xlabel("Time Step")
plt.ylabel("Hidden Neuron")

plt.title("RNN Hidden State Evolution")

plt.colorbar(
    label="Hidden Activation"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "hidden_state_evolution.png"
    )
)

plt.close()


# ==========================================
# 15. SAVE MODEL PARAMETERS
# ==========================================

np.savez(
    os.path.join(
        OUTPUT_DIR,
        "rnn_weights.npz"
    ),
    Wxh=model.Wxh,
    Whh=model.Whh,
    Why=model.Why,
    bh=model.bh,
    by=model.by,
    feature_mean=feature_mean,
    feature_std=feature_std
)


# ==========================================
# 16. FINAL OUTPUT
# ==========================================

print("\n====================================")
print("PROGRAM 5 COMPLETED")
print("====================================")

print("Final Test Accuracy:", f"{test_accuracy:.2f}%")

print("\nSaved files:")

print("1. training_loss.png")
print("2. validation_accuracy.png")
print("3. confusion_matrix.png")
print("4. hidden_state_evolution.png")
print("5. rnn_weights.npz")

print("\nResults folder:", OUTPUT_DIR)
